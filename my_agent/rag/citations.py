from __future__ import annotations

import re
from typing import Iterable

from .bm25 import tokenize_bm25
from .financial_numbers import scan_financial_quantities
from .filters import chunk_matches_filter
from .metrics_verify import (
    extract_financial_claims,
    infer_query_metric,
    is_quantitative_query,
    select_primary_claim,
)
from .models import Chunk, Citation, QueryFilter

_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9$(\"'])")
_STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "were", "was", "are", "is",
    "what", "how", "did", "does", "compare", "between", "during", "ended", "three",
    "months", "fiscal", "quarter", "year", "cua", "của", "trong", "và", "là", "bao",
    "nhiêu", "như", "thế", "nào", "giữa", "so", "sánh", "cho", "biết", "tại", "kỳ",
}


def _sentence_quant_bonus(
    sent: str,
    *,
    chunk: Chunk,
    target_metric: str | None,
    target_unit: str | None,
    is_quant: bool,
) -> float:
    if not is_quant:
        return 0.0
    claims = extract_financial_claims(sent, meta=chunk)
    if not claims:
        return 0.0

    bonus = 1.5
    if target_metric and any(c.metric_id == target_metric for c in claims):
        bonus += 4.5
    if target_unit == "CURRENCY" and any(c.unit == "USD" and c.denominator != "per_share" for c in claims):
        bonus += 3.0
    elif target_unit == "CURRENCY_PER_SHARE" and any(c.unit == "USD" and c.denominator == "per_share" for c in claims):
        bonus += 3.5
    elif target_unit == "PERCENT_LEVEL" and any(c.unit == "PERCENT" and c.percent_kind == "level" for c in claims):
        bonus += 3.5
    elif target_unit == "PERCENT_CHANGE" and any(c.unit == "PERCENT" and c.percent_kind == "change" for c in claims):
        bonus += 3.5
    return bonus


def _slice_around_target(text: str, start_pos: int, end_pos: int, max_chars: int, *, focus_pos: int | None = None) -> tuple[int, int]:
    quote = text[start_pos:end_pos]
    if len(quote) <= max_chars:
        return start_pos, end_pos

    # If a specific numeric claim exists inside an oversized sentence, keep it inside the verbatim window.
    if focus_pos is not None and start_pos <= focus_pos < end_pos:
        half = max_chars // 2
        win_start = max(start_pos, focus_pos - half)
        win_end = min(end_pos, win_start + max_chars)
        win_start = max(start_pos, win_end - max_chars)
        if win_start > start_pos:
            next_space = text.find(" ", win_start, focus_pos)
            if next_space != -1:
                win_start = next_space + 1
        if win_end < end_pos:
            prev_space = text.rfind(" ", focus_pos, win_end)
            if prev_space > win_start:
                win_end = prev_space
        if win_start < win_end:
            return win_start, win_end

    cut = text.rfind(" ", start_pos, start_pos + max_chars)
    return start_pos, cut if cut > start_pos else start_pos + max_chars


def _quote_window(chunk: Chunk, query: str, max_chars: int) -> tuple[int, int]:
    text = chunk.text
    if len(text) <= max_chars:
        return 0, len(text)

    q_terms = {t for t in tokenize_bm25(query) if len(t) > 1 and t not in _STOPWORDS}
    sentences = []
    cursor = 0
    for part in _SENTENCE_RE.split(text):
        if part.strip():
            start = text.index(part.strip(), cursor, cursor + len(part))
            sentences.append((start, start + len(part.strip())))
        cursor += len(part)
        separator = _SENTENCE_RE.match(text, cursor)
        if separator:
            cursor = separator.end()
    if not sentences:
        return 0, len(text[:max_chars].rstrip())

    target_metric, _target_segment, target_unit = infer_query_metric(query)
    is_quant = is_quantitative_query(query)

    best_idx = 0
    best_score = -1.0
    for idx, (start, end) in enumerate(sentences):
        sent = text[start:end]
        s_terms = set(tokenize_bm25(sent))
        overlap = len(q_terms & s_terms)
        quant_bonus = _sentence_quant_bonus(
            sent,
            chunk=chunk,
            target_metric=target_metric,
            target_unit=target_unit,
            is_quant=is_quant,
        )
        score = float(overlap) + quant_bonus
        if score > best_score:
            best_score = score
            best_idx = idx

    # Build a verbatim slice directly from chunk.text anchored on best sentence.
    start_pos, end_pos = sentences[best_idx]
    anchor_sent = text[start_pos:end_pos]

    # Expand to include an adjacent sentence (next, then previous) if it fits cleanly within max_chars.
    if best_idx + 1 < len(sentences):
        next_end = sentences[best_idx + 1][1]
        if next_end - start_pos <= max_chars:
            end_pos = next_end
    if best_idx - 1 >= 0:
        prev_start = sentences[best_idx - 1][0]
        if end_pos - prev_start <= max_chars:
            start_pos = prev_start
    if end_pos - start_pos <= max_chars:
        return start_pos, end_pos

    # On an oversized anchor the scanned spans refer to the intact sentence, not the slice.
    quantities, malformed = scan_financial_quantities(anchor_sent)
    spans = [(start_pos + item.start, start_pos + item.end) for item in (*quantities, *malformed)]
    primary, _ = select_primary_claim(anchor_sent, query=query, meta=chunk) if is_quant else (None, None)
    focus = (start_pos + primary.start, start_pos + primary.end) if primary else (
        (start_pos + quantities[0].start, start_pos + quantities[0].end) if is_quant and quantities else None
    )
    left, right = _slice_around_target(text, start_pos, end_pos, max_chars, focus_pos=focus[0] if focus else None)

    def complete(left: int, right: int) -> bool:
        return not any(a < left < b or a < right < b for a, b in spans)

    if complete(left, right) and (focus is None or left <= focus[0] < focus[1] <= right):
        return left, right

    if focus is None or focus[1] - focus[0] > max_chars:
        return start_pos, start_pos
    # Try word boundaries, reserving space to include the nearby date/unit where possible.
    first_start = max(start_pos, min(end_pos, focus[1] + 60) - max_chars)
    earliest = max(start_pos, focus[1] - max_chars)
    starts = [start_pos] + [start_pos + space.end() for space in re.finditer(r"\s+", anchor_sent)]
    starts = [a for a in starts if earliest <= a <= focus[0]]
    for left in sorted(starts, key=lambda a: (a < first_start, abs(a - first_start))):
        right = min(end_pos, left + max_chars)
        while right < end_pos and right > focus[1] and not text[right].isspace():
            right -= 1
        if focus[1] <= right and (right == end_pos or text[right].isspace()) and complete(left, right):
            return left, right
    return start_pos, start_pos


def quote_span(chunk: Chunk, query: str, *, max_chars: int = 420) -> tuple[int, int]:
    """Return the absolute source offsets of the selected verbatim quote."""
    start, end = _quote_window(chunk, query, max_chars)
    if len(chunk.text) > max_chars:
        window = chunk.text[start:end]
        start += len(window) - len(window.lstrip())
        end = start + len(window.strip())
    return start, end


def extract_verbatim_quote(chunk: Chunk, query: str, *, max_chars: int = 420) -> str:
    """Extract the selected verbatim source window."""
    start, end = quote_span(chunk, query, max_chars=max_chars)
    return chunk.text[start:end]


def build_citation(chunk: Chunk, query: str, *, max_chars: int = 420) -> Citation:
    quote = extract_verbatim_quote(chunk, query, max_chars=max_chars)
    return Citation(
        chunk_id=chunk.chunk_id,
        ticker=chunk.ticker,
        form=chunk.form,
        fiscal_period=chunk.fiscal_period,
        period_end=chunk.period_end,
        filing_date=chunk.filing_date,
        source_url=chunk.source_url,
        citation_url=chunk.citation_url,
        section=chunk.section,
        subheading=chunk.subheading,
        anchor=chunk.anchor,
        page=chunk.page,
        quote=quote,
    )


def validate_citations(
    citations: Iterable[Citation],
    chunk_by_id: dict[str, Chunk],
    query_filter: QueryFilter | None = None,
    *,
    allowed_chunk_ids: set[str] | None = None,
) -> list[str]:
    """Validate every citation against the frozen snapshot, hard filters, and verbatim quote."""
    errors: list[str] = []
    qf = (query_filter or QueryFilter()).normalized()
    for idx, cit in enumerate(citations):
        prefix = f"citation[{idx}]({cit.chunk_id})"
        chunk = chunk_by_id.get(cit.chunk_id)
        if chunk is None:
            errors.append(f"{prefix}: chunk_id not found in snapshot")
            continue
        if allowed_chunk_ids is not None and cit.chunk_id not in allowed_chunk_ids:
            errors.append(f"{prefix}: chunk_id outside retrieved evidence set")
        if not chunk_matches_filter(chunk, qf):
            errors.append(f"{prefix}: chunk violates hard metadata/as_of filters")
        if not cit.quote or not cit.quote.strip():
            errors.append(f"{prefix}: empty quote")
        elif cit.quote not in chunk.text:
            errors.append(f"{prefix}: quote is not an exact substring of chunk text")
        if cit.ticker != chunk.ticker:
            errors.append(f"{prefix}: ticker mismatch ({cit.ticker} != {chunk.ticker})")
        if cit.form != chunk.form:
            errors.append(f"{prefix}: form mismatch ({cit.form} != {chunk.form})")
        if cit.fiscal_period != chunk.fiscal_period or cit.period_end != chunk.period_end:
            errors.append(f"{prefix}: period mismatch")
        if cit.filing_date != chunk.filing_date:
            errors.append(f"{prefix}: filing_date mismatch")
        if cit.source_url != chunk.source_url or cit.citation_url != chunk.citation_url:
            errors.append(f"{prefix}: source/citation URL mismatch")
        if cit.section != chunk.section or cit.anchor != chunk.anchor:
            errors.append(f"{prefix}: section/anchor mismatch")
        if cit.page != chunk.page:
            errors.append(f"{prefix}: page mismatch (fabricated or altered page number)")
    return errors


def format_citation_line(citation: Citation) -> str:
    page_part = f", page {citation.page}" if citation.page is not None else ""
    anchor_part = f"#{citation.anchor}" if citation.anchor else ""
    return (
        f"[{citation.chunk_id}] {citation.ticker} {citation.form} "
        f"{citation.fiscal_period} (period_end={citation.period_end}, filed={citation.filing_date}) | "
        f"{citation.section} > {citation.subheading}{page_part} | "
        f"{citation.source_url}{anchor_part}"
    )
