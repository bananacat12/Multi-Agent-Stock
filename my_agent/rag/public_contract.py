"""Translate verified BM25 answers to the small filings-v1 public contract."""
from dataclasses import replace
from decimal import Context, Decimal, DecimalException, localcontext
import re

from ..orchestration.filings_request import FilingsError
from .answer_contract import ANSWER_SCHEMA_VERSION, EvidenceRef, StructuredAnswer, StructuredClaim
from .answer_renderer import render_structured_answer
from .citations import quote_span, validate_citations
from .filters import is_comparison_query, resolve_query_scope
from .financial_claims import extract_financial_claims, is_quantitative_query
from .financial_comparison import select_primary_claim, verify_claims_compatible
from .financial_numbers import format_exact_decimal, round_decimal_financial
from .index import RagIndex
from .models import Chunk, Citation, QAResponse, QueryFilter
from .public_evidence import source_claim

MAX_QUOTE_CHARS = 420
# Allow alignment of both operands and enough quotient digits to distinguish
# an exact rounding midpoint from its nearest possible neighbors.
COMPARISON_CONTEXT = Context(prec=4 * MAX_QUOTE_CHARS + 32)
EXACT_DECIMAL = re.compile(r"[+-]?[0-9]+(?:\.[0-9]+)?")

RELATIVE_COMPARISON = re.compile(
    r"\b(?:year[\s-]+over[\s-]+year|yoy|"
    r"(?:relative\s+to|compared\s+(?:to|with)|against)\s+(?:the\s+)?"
    r"(?:previous|prior|last)\s+(?:fiscal\s+)?(?:year|quarter|period)|"
    r"so\s+(?:với\s+)?cùng\s+kỳ(?:\s+(?:trước|năm\s+trước))?)\b", re.I,
)

FILTER_FIELDS = ("ticker", "form", "period", "periods", "as_of", "as_of_operator")
SEC_URL = re.compile(
    r"https://(?:www\.)?sec\.gov/Archives/edgar/data/([0-9]+)/([0-9]{18})/"
    r"[A-Za-z0-9_.-]+\.(?:htm|html)(?:#[A-Za-z0-9_.:%-]+)?",
    re.ASCII,
)
CLARIFY_REASONS = {
    "ambiguous_as_of", "ambiguous_comparison_periods", "ambiguous_date_format",
    "ambiguous_date_role", "ambiguous_multiple_tickers", "ambiguous_period",
    "ambiguous_temporal_constraint", "ambiguous_ticker",
    "unsupported_multi_period_comparison",
}
REFUSAL_REASONS = {
    "after_as_of", "conflicting_filter", "incompatible_comparison_metrics",
    "insufficient_comparison_evidence", "insufficient_evidence", "invalid_comparison_periods", "invalid_filter",
    "missing_comparison_side", "no_matching_documents",
}
REASON_MESSAGES = {
    "after_as_of": "Chưa có báo cáo đủ điều kiện tại ngày giới hạn đã chọn.",
    "no_matching_documents": "Snapshot không có báo cáo khớp phạm vi câu hỏi.",
    "conflicting_filter": "Câu hỏi và bộ lọc chỉ định phạm vi khác nhau.",
    "missing_comparison_side": "Snapshot thiếu báo cáo cho ít nhất một kỳ cần so sánh.",
    "incompatible_comparison_metrics": "Không thể xác minh hai số liệu có cùng phạm vi và đơn vị.",
    "ambiguous_date_role": "Hãy cho biết ngày này là ngày kết thúc kỳ hay ngày giới hạn công bố.",
    "unsupported_multi_period_comparison": "Hãy chọn đúng hai kỳ để so sánh.",
}
INSUFFICIENT_EVIDENCE = "Không đủ bằng chứng trong báo cáo để trả lời."


def require_verified(condition: bool) -> None:
    if not condition:
        raise FilingsError("filings_validation_failed")


def _explicit_verified(raw: object) -> bool:
    return isinstance(raw, dict) and type(raw.get("verification_state")) is str and raw["verification_state"] == "verified"


def _exact_decimal(raw: object) -> Decimal:
    # Plain decimals bound the work of formatting untrusted exact strings.
    # Ratios can span the combined integral and fractional widths of two quotes.
    require_verified(isinstance(raw, str) and len(raw) <= 2 * MAX_QUOTE_CHARS + 8
                     and EXACT_DECIMAL.fullmatch(raw) is not None)
    value = Decimal(raw)
    require_verified(value.is_finite())
    return value


def _verify_difference(
    structured: StructuredAnswer, raw_comp: dict, raw_claims: list | tuple,
    citations: list[Citation], chunks: dict[str, Chunk], offsets: list[int], query: str | None,
) -> None:
    comp = structured.comparison
    refs = structured.evidence_refs
    require_verified(
        structured.answer_type == "two_period_comparison"
        and structured.verification_state == "verified"
        and (comp.period_a, comp.period_b) == structured.fiscal_periods
        and raw_comp.get("delta_direction") == "period_b_minus_period_a"
        and structured.company == refs[0].ticker == refs[1].ticker
        and structured.forms == tuple(dict.fromkeys(ref.form for ref in refs))
        and len(raw_claims) == 2
    )

    claims = []
    values = []
    for side, raw_claim, ref, citation, offset in zip(("operand_a", "operand_b"), raw_claims, refs, citations, offsets):
        chunk = chunks[ref.chunk_id]
        claim, _ = select_primary_claim(citation.quote, query=query, meta=chunk, require_exact_scalar=True)
        require_verified(claim is not None and claim.decimal_value is not None and claim.decimal_value.is_finite())
        require_verified(source_claim(chunk, claim, offset) is not None)
        expected = StructuredClaim.from_financial_claim(claim, citation)
        require_verified(ref.source_span == expected.source_span)
        for raw in (raw_comp[side], raw_claim):
            value = _exact_decimal(raw.get("exact_value"))
            require_verified(value == claim.decimal_value
                             and {**raw, "exact_value": expected.exact_value} == expected.to_dict())
        claims.append(claim)
        values.append(claim.decimal_value)

    compatible, _ = verify_claims_compatible(*claims, meta_a=chunks[refs[0].chunk_id].to_dict(),
                                             meta_b=chunks[refs[1].chunk_id].to_dict())
    require_verified(compatible)
    a, b = values
    delta = b - a
    delta_unit = "percentage_points" if claims[0].unit == "PERCENT" else claims[0].unit_key
    require_verified(_exact_decimal(raw_comp.get("delta_exact")) == delta and comp.delta_unit == delta_unit)
    relative = raw_comp.get("relative_change_pct_exact")
    if claims[0].currency is not None and a > 0:
        require_verified(_exact_decimal(relative) == round_decimal_financial(delta / a * Decimal(100), places=2))
    else:
        require_verified(relative is None)


def publish_answer(
    response: QAResponse, index: RagIndex, snapshot_id: str, requested: QueryFilter, *, query: str | None = None,
) -> tuple[str, dict]:
    # Parsing, evidence extraction and rendering all use Decimal operations.
    with localcontext(COMPARISON_CONTEXT):
        try:
            return _publish_answer(response, index, snapshot_id, requested, query)
        except (AttributeError, DecimalException, IndexError, KeyError, OverflowError, TypeError, ValueError):
            raise FilingsError("filings_validation_failed") from None


def _publish_answer(
    response: QAResponse, index: RagIndex, snapshot_id: str, requested: QueryFilter, query: str | None,
) -> tuple[str, dict]:
    require_verified(
        response.retriever == "bm25" and response.schema_version == ANSWER_SCHEMA_VERSION
        and not response.validation_errors and response.status in {"answered", "refused", "clarify"}
    )
    scope = {key: response.filters_applied[key] for key in FILTER_FIELDS if key in response.filters_applied}
    effective = QueryFilter(**scope).normalized()
    requested_scope = requested.normalized()
    if query is not None:
        resolved = resolve_query_scope(query, requested, index.chunks)
        require_verified(resolved.effective_filter == effective)
        if resolved.status is not None:
            require_verified((response.status, response.reason) == (resolved.status, resolved.reason))
        requested_scope = resolved.effective_filter
    filings = {
        "schema_version": "filings-v1",
        "status": response.status,
        "reason": None,
        "snapshot_id": snapshot_id,
        "retriever": "bm25",
        "filters_applied": scope,
        "citations": [],
    }
    if response.status != "answered":
        reasons = CLARIFY_REASONS if response.status == "clarify" else REFUSAL_REASONS
        reason = response.reason if response.reason in reasons else None
        filings["reason"] = reason
        fallback = ("Hãy làm rõ mã cổ phiếu, kỳ báo cáo hoặc ngày giới hạn công bố."
                    if response.status == "clarify" else INSUFFICIENT_EVIDENCE)
        return REASON_MESSAGES.get(reason, fallback), filings

    raw = response.structured_answer
    relative_comparison = RELATIVE_COMPARISON.search(query or "") is not None
    comparison_requested = relative_comparison or is_comparison_query(query or "", requested_scope)
    if relative_comparison and len(requested_scope.periods) != 2:
        return "Hãy chọn hai kỳ để so sánh.", {
            **filings, "status": "clarify", "reason": "ambiguous_comparison_periods",
        }
    if relative_comparison and isinstance(raw, dict) and raw.get("answer_type") != "two_period_comparison":
        return INSUFFICIENT_EVIDENCE, {
            **filings, "status": "refused", "reason": "insufficient_comparison_evidence",
        }
    require_verified(not comparison_requested or len(requested_scope.periods) == 2)

    require_verified(isinstance(raw, dict))
    raw_comp = raw.get("comparison")
    raw_claims = raw.get("claims")
    if raw_comp is not None:
        require_verified(
            _explicit_verified(raw) and _explicit_verified(raw_comp)
            and _explicit_verified(raw_comp.get("operand_a"))
            and _explicit_verified(raw_comp.get("operand_b"))
            and isinstance(raw_claims, (list, tuple))
            and all(_explicit_verified(claim) for claim in raw_claims)
        )
    structured = StructuredAnswer.from_dict(raw)
    expected_count = {"single_factual": 1, "extractive_evidence": 1, "two_period_comparison": 2}
    refs = structured.evidence_refs
    require_verified(
        response.reason is None and structured.status == "answered"
        and structured.schema_version == ANSWER_SCHEMA_VERSION
        and comparison_requested == (structured.answer_type == "two_period_comparison")
        and (comparison_requested or (raw_comp is None and response.comparison is None))
        and len(refs) == len(response.citations) == expected_count.get(structured.answer_type)
    )
    chunks = index.chunk_by_id
    hits = {hit["chunk_id"] for hit in response.retrieved_hits}
    require_verified(not validate_citations(response.citations, chunks, effective, allowed_chunk_ids=hits))
    require_verified(not validate_citations(response.citations, chunks, requested))

    public_refs = []
    offsets = []
    for occurrence, (ref, citation) in enumerate(zip(refs, response.citations), start=1):
        chunk = chunks[ref.chunk_id]
        url = SEC_URL.fullmatch(ref.citation_url)
        require_verified(
            ref == EvidenceRef.from_citation(citation, source_span=ref.source_span)
            and len(ref.quote) <= MAX_QUOTE_CHARS and ref.subheading == chunk.subheading
            and url is not None and url[1] == chunk.cik.lstrip("0")
            and url[2] == chunk.accession_number.replace("-", "")
        )
        start, end = quote_span(chunk, query or "", max_chars=MAX_QUOTE_CHARS)
        require_verified(ref.quote == chunk.text[start:end])
        offsets.append(start)
        ref_id = f"SEC-{occurrence}"
        public_refs.append(replace(ref, chunk_id=ref_id))
        filings["citations"].append({
            "ref_id": ref_id,
            "ticker": ref.ticker,
            "form": ref.form,
            "fiscal_period": ref.fiscal_period,
            "period_end": ref.period_end,
            "filing_date": ref.filing_date,
            "section": ref.section,
            "quote": ref.quote,
            "citation_url": ref.citation_url,
        })

    comp = structured.comparison
    insufficient_single_evidence = False
    require_verified(
        all(ref.ticker == structured.company for ref in refs)
        and structured.forms == tuple(dict.fromkeys(ref.form for ref in refs))
        and isinstance(raw_claims, (tuple, list))
    )
    if structured.answer_type == "two_period_comparison":
        periods = structured.fiscal_periods
        require_verified(
            len(periods) == 2 and refs[0].fiscal_period != refs[1].fiscal_period
            and refs[0].period_end != refs[1].period_end
            and periods == effective.periods == requested_scope.periods
            and all(period.upper() in (ref.fiscal_period.upper(), ref.period_end)
                    for period, ref in zip(periods, refs))
        )
        if comp is None:
            require_verified(not (response.comparison or {}).get("verified_delta")
                             and (query is None or not is_quantitative_query(query)))
    if comp is not None:
        _verify_difference(structured, raw_comp, raw_claims, response.citations, chunks, offsets, query)
        legacy = (response.comparison or {}).get("verified_delta")
        if legacy is not None:
            require_verified(
                _exact_decimal(legacy.get("delta_exact")) == _exact_decimal(comp.delta_exact)
                and legacy.get("delta_unit") == comp.delta_unit
                and legacy.get("direction") == "period_b_minus_period_a"
            )
        filings["comparison"] = {
            "period_a": comp.period_a,
            "period_b": comp.period_b,
            "delta_exact": format_exact_decimal(Decimal(comp.delta_exact), signed=True),
            "delta_unit": comp.delta_unit,
        }
    else:
        expected_claims = []
        for ref, citation, offset in zip(refs, response.citations, offsets):
            chunk = chunks[ref.chunk_id]
            claim, claim_error = select_primary_claim(citation.quote, query=query, meta=chunk,
                                                      require_exact_scalar=comparison_requested)
            if claim is None:
                require_verified(ref.source_span is None)
                if query is not None and is_quantitative_query(query):
                    # A verbatim extract with multiple matching amounts is useful when QA
                    # cannot pick just one. A missing or incompatible quantity is not evidence.
                    insufficient_single_evidence = claim_error != "ambiguous_multiple_values"
                    if not insufficient_single_evidence:
                        require_verified(all(
                            source_claim(chunk, item, offset, single=True) is not None
                            for item in extract_financial_claims(citation.quote, meta=chunk)
                        ))
                continue
            require_verified(source_claim(chunk, claim, offset, single=not comparison_requested) is not None)
            # Legacy internal callers can publish an intact extract without asking for a claim.
            if query is None and structured.answer_type == "extractive_evidence":
                require_verified(ref.source_span is None)
                continue
            expected = StructuredClaim.from_financial_claim(claim, citation)
            require_verified(ref.source_span == expected.source_span)
            expected_claims.append(expected.to_dict())
        require_verified(list(raw_claims) == expected_claims)
        if not comparison_requested:
            require_verified(structured.fiscal_periods == (refs[0].fiscal_period,))
            if query is not None:
                expected_type = "single_factual" if expected_claims else "extractive_evidence"
                require_verified(structured.answer_type == expected_type)
    require_verified(response.answer == render_structured_answer(structured))
    if insufficient_single_evidence:
        return INSUFFICIENT_EVIDENCE, {**filings, "status": "refused", "reason": "insufficient_evidence", "citations": []}
    return render_structured_answer(replace(structured, evidence_refs=tuple(public_refs))), filings
