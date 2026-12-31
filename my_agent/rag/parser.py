from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import re
import warnings
from typing import Iterable

from bs4 import BeautifulSoup, Tag, XMLParsedAsHTMLWarning

from .models import Chunk, FilingSpec

PARSER_VERSION = "sec-html-mda-v1"
TABLE_POLICY = "excluded_tables_prose_only"

DEFAULT_MAX_CHUNK_CHARS = 1000
DEFAULT_MIN_CHUNK_CHARS = 80

_CONTROL_CHAR_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_WHITESPACE_RE = re.compile(r"\s+")
_BOILERPLATE_RE = re.compile(
    r"^(?:table of contents|page \d+|\d+|apple inc\.\s*\|.*|nvidia corporation.*form 10-[qk].*|microsoft corporation.*form 10-[qk].*|part [ivx]+(?:\s*[-—–].*)?)$",
    re.IGNORECASE,
)
_HEADING_PREFIX_RE = re.compile(
    r"^(?:item\s+\d+[a-z]?\.?|overview|results of operations|liquidity and capital resources|"
    r"segment|products|services|gross margin|operating expenses|research and development|"
    r"selling, general and administrative|other income|provision for income taxes|"
    r"income taxes|cash flows|capital return|share repurchase|critical accounting|"
    r"recent accounting|macroeconomic|business overview|financial condition|"
    r"intelligent cloud|productivity and business processes|more personal computing|"
    r"compute\s*&\s*networking|graphics|data center|gaming|professional visualization|automotive|"
    r"contractual obligations|off-balance sheet|summary of results|highlights)",
    re.IGNORECASE,
)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9$(\"'])")
_SLUG_RE = re.compile(r"[^a-z0-9]+")


@dataclass(frozen=True)
class ParsedBlock:
    section: str
    subheading: str
    anchor: str | None
    text: str


def _clean_text(raw: str) -> str:
    text = _CONTROL_CHAR_RE.sub("", raw)
    text = text.replace("\u00a0", " ").replace("\u200b", "").replace("\ufeff", "")
    text = _WHITESPACE_RE.sub(" ", text).strip()
    return text


def _slugify(value: str) -> str:
    slug = _SLUG_RE.sub("_", value.lower()).strip("_")
    return slug[:40] or "section"


def _is_hidden_style(tag: Tag) -> bool:
    style = str(tag.get("style") or "").lower().replace(" ", "")
    return "display:none" in style or "visibility:hidden" in style


def _find_anchor(tag: Tag) -> str | None:
    for attr in ("id", "name"):
        val = tag.get(attr)
        if isinstance(val, str) and val.strip():
            return val.strip()
    a_tag = tag.find("a", attrs={"name": True}) or tag.find("a", attrs={"id": True})
    if a_tag:
        for attr in ("id", "name"):
            val = a_tag.get(attr)
            if isinstance(val, str) and val.strip():
                return val.strip()
    return None


def _is_heading_tag(tag: Tag, text: str) -> bool:
    if not text or len(text) > 160:
        return False
    if tag.name in {"h1", "h2", "h3", "h4", "h5", "h6"}:
        return True
    if text.endswith(".") and not re.match(r"^item\s+\d+[a-z]?\.", text, re.IGNORECASE):
        return False
    style = str(tag.get("style") or "").lower()
    has_bold = "font-weight:700" in style.replace(" ", "") or "font-weight:bold" in style.replace(" ", "")
    if not has_bold:
        bold_child = tag.find(["b", "strong"])
        if bold_child and _clean_text(bold_child.get_text(" ", strip=True)) == text:
            has_bold = True
        else:
            spans = tag.find_all("span")
            if spans:
                span_styles = " ".join(str(s.get("style") or "").lower().replace(" ", "") for s in spans)
                if "font-weight:700" in span_styles or "font-weight:bold" in span_styles:
                    bold_text = _clean_text(
                        " ".join(
                            s.get_text(" ", strip=True)
                            for s in spans
                            if "font-weight:700" in str(s.get("style") or "").lower().replace(" ", "")
                            or "font-weight:bold" in str(s.get("style") or "").lower().replace(" ", "")
                        )
                    )
                    if bold_text and len(bold_text) >= 0.8 * len(text):
                        has_bold = True
    if has_bold and len(text) <= 130 and not re.search(r"\$\d", text):
        return True
    if _HEADING_PREFIX_RE.match(text) and len(text) <= 100 and len(text.split()) <= 14:
        return True
    return False


def _locate_mda_bounds(soup: BeautifulSoup, form: str) -> tuple[Tag | None, Tag | None, str]:
    """Find start and end tags for MD&A (Item 2 in 10-Q, Item 7 in 10-K)."""
    is_10k = form.upper() == "10-K"
    section_label = "Item 7. Management's Discussion and Analysis" if is_10k else "Item 2. Management's Discussion and Analysis"
    start_item_re = re.compile(r"^\s*item\s+7\.?\b", re.IGNORECASE) if is_10k else re.compile(r"^\s*item\s+2\.?\b", re.IGNORECASE)
    end_item_re = (
        re.compile(r"^\s*item\s+(?:7a|8)\.?\b", re.IGNORECASE)
        if is_10k
        else re.compile(r"^\s*item\s+3\.?\b", re.IGNORECASE)
    )
    mda_phrase_re = re.compile(r"management.?s\s+discussion\s+and\s+analysis", re.IGNORECASE)
    end_phrase_re = (
        re.compile(r"quantitative\s+and\s+qualitative\s+disclosures\s+about\s+market\s+risk", re.IGNORECASE)
        if is_10k
        else re.compile(r"quantitative\s+and\s+qualitative\s+disclosures\s+about\s+market\s+risk", re.IGNORECASE)
    )

    # Pass 1: TOC internal links (most reliable for SEC iXBRL HTML).
    start_target: Tag | None = None
    end_target: Tag | None = None
    part_ii_seen = False
    for a in soup.find_all("a", href=True):
        href = str(a["href"]).strip()
        if not href.startswith("#") or len(href) < 2:
            continue
        target_id = href[1:]
        txt = _clean_text(a.get_text(" ", strip=True))
        if not txt:
            continue
        if re.match(r"^\s*part\s+ii\b", txt, re.IGNORECASE):
            part_ii_seen = True
        target = soup.find(id=target_id) or soup.find(attrs={"name": target_id})
        if target is None:
            continue
        if start_target is None and (
            mda_phrase_re.search(txt)
            or (not part_ii_seen and start_item_re.match(txt))
        ):
            start_target = target
            continue
        if start_target is not None and end_target is None:
            if target is start_target:
                continue
            if end_phrase_re.search(txt) or (not part_ii_seen and end_item_re.match(txt)):
                end_target = target
                break

    if start_target is not None:
        return start_target, end_target, section_label

    # Pass 2: Direct heading scan (handles clean/synthetic HTML fixtures without TOC).
    for tag in soup.find_all(["h1", "h2", "h3", "h4", "p", "div", "section"]):
        if tag.find_parent("table") is not None:
            continue
        txt = _clean_text(tag.get_text(" ", strip=True))
        if not txt or len(txt) > 220:
            continue
        if start_target is None and (
            (start_item_re.match(txt) and ("management" in txt.lower() or len(txt) <= 120))
            or mda_phrase_re.search(txt)
        ):
            start_target = tag
            continue
        if start_target is not None and (end_item_re.match(txt) or end_phrase_re.search(txt)):
            if tag is not start_target and start_target not in tag.parents:
                end_target = tag
                break

    return start_target, end_target, section_label


def _strip_untrusted_and_tables(soup: BeautifulSoup) -> None:
    """Remove executable, hidden, style, XBRL metadata, and table subtrees."""
    for bad_name in ("script", "style", "noscript", "iframe", "object", "embed", "svg"):
        for tag in soup.find_all(bad_name):
            tag.decompose()
    # Remove XBRL header/hidden tags (namespaced or local name).
    for tag in list(soup.find_all(True)):
        name = (tag.name or "").lower()
        if name.endswith("header") and ("ix:" in name or name == "ix:header"):
            tag.decompose()
        elif name.endswith("hidden") and ("ix:" in name or name == "ix:hidden"):
            tag.decompose()
        elif name.endswith("resources") and ("ix:" in name or name == "ix:resources"):
            tag.decompose()
        elif name == "table":
            tag.decompose()
        elif tag.attrs and _is_hidden_style(tag):
            tag.decompose()


def _is_leaf_block(tag: Tag) -> bool:
    if tag.name in {"h1", "h2", "h3", "h4", "h5", "h6", "p", "li"}:
        return True
    if tag.name == "div":
        # Only treat div as a leaf text block if it does not contain nested block elements.
        return tag.find(["div", "p", "h1", "h2", "h3", "h4", "h5", "h6", "li", "ul", "ol", "section"]) is None
    return False


def parse_filing_html(html_bytes: bytes, spec: FilingSpec) -> list[ParsedBlock]:
    """Parse included narrative sections (MD&A prose only, tables excluded) from SEC HTML."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)
        soup = BeautifulSoup(html_bytes, "lxml")

    start_tag, end_tag, section_label = _locate_mda_bounds(soup, spec.form)
    _strip_untrusted_and_tables(soup)

    # Re-verify start_tag/end_tag survived table stripping; if not, fallback to body.
    if start_tag is not None and start_tag.decomposed:
        start_tag = None
    if end_tag is not None and end_tag.decomposed:
        end_tag = None

    blocks: list[ParsedBlock] = []
    current_section = section_label
    current_subheading = section_label
    current_anchor: str | None = _find_anchor(start_tag) if start_tag is not None else None

    started = start_tag is None
    body = soup.body or soup
    seen_texts: set[tuple[str, str]] = set()

    for elem in body.descendants:
        if not isinstance(elem, Tag):
            continue
        if start_tag is not None and elem is start_tag:
            started = True
            anchor = _find_anchor(elem)
            if anchor:
                current_anchor = anchor
        if end_tag is not None and elem is end_tag and started:
            break
        if not started:
            continue

        # Track anchor changes on container tags too.
        elem_anchor = _find_anchor(elem)
        if elem_anchor:
            current_anchor = elem_anchor

        if not _is_leaf_block(elem):
            continue

        text = _clean_text(elem.get_text(" ", strip=True))
        if not text or len(text) < 4:
            continue
        if _BOILERPLATE_RE.match(text):
            continue
        if re.fullmatch(r"[\d,.$%()\-—–\s]+", text):
            continue

        if _is_heading_tag(elem, text):
            current_subheading = text
            if elem_anchor:
                current_anchor = elem_anchor
            continue

        # Skip tiny non-sentence labels (e.g., stray chart labels).
        if len(text) < 35 and "." not in text:
            continue

        dedup_key = (current_subheading, text)
        if dedup_key in seen_texts:
            continue
        seen_texts.add(dedup_key)

        blocks.append(
            ParsedBlock(
                section=current_section,
                subheading=current_subheading,
                anchor=elem_anchor or current_anchor,
                text=text,
            )
        )

    return blocks


def _split_long_paragraph(text: str, max_chars: int) -> list[str]:
    if len(text) <= max_chars:
        return [text]
    sentences = _SENTENCE_SPLIT_RE.split(text)
    if len(sentences) == 1:
        # Hard split on word boundary if single sentence exceeds max_chars.
        words = text.split()
        out: list[str] = []
        buf: list[str] = []
        cur = 0
        for w in words:
            add = len(w) + (1 if buf else 0)
            if buf and cur + add > max_chars:
                out.append(" ".join(buf))
                buf = [w]
                cur = len(w)
            else:
                buf.append(w)
                cur += add
        if buf:
            out.append(" ".join(buf))
        return out

    pieces: list[str] = []
    cur_sents: list[str] = []
    cur_len = 0
    for sent in sentences:
        sent = sent.strip()
        if not sent:
            continue
        if len(sent) > max_chars:
            if cur_sents:
                pieces.append(" ".join(cur_sents))
                cur_sents = []
                cur_len = 0
            pieces.extend(_split_long_paragraph(sent, max_chars))
            continue
        add = len(sent) + (1 if cur_sents else 0)
        if cur_sents and cur_len + add > max_chars:
            pieces.append(" ".join(cur_sents))
            cur_sents = [sent]
            cur_len = len(sent)
        else:
            cur_sents.append(sent)
            cur_len += add
    if cur_sents:
        pieces.append(" ".join(cur_sents))
    return pieces


def chunk_blocks(
    blocks: Iterable[ParsedBlock],
    spec: FilingSpec,
    *,
    max_chars: int = DEFAULT_MAX_CHUNK_CHARS,
    min_chars: int = DEFAULT_MIN_CHUNK_CHARS,
) -> list[Chunk]:
    """Chunk parsed narrative blocks by section/subheading with deterministic stable IDs."""
    chunks: list[Chunk] = []
    grouped: list[tuple[str, str, str | None, str]] = []

    for block in blocks:
        for piece in _split_long_paragraph(block.text, max_chars):
            if (
                grouped
                and grouped[-1][0] == block.section
                and grouped[-1][1] == block.subheading
                and (len(grouped[-1][3]) < min_chars or len(piece) < min_chars)
                and len(grouped[-1][3]) + 1 + len(piece) <= max_chars
            ):
                sec, sub, anc, prev_txt = grouped[-1]
                grouped[-1] = (sec, sub, anc or block.anchor, f"{prev_txt} {piece}")
            else:
                grouped.append((block.section, block.subheading, block.anchor, piece))

    for ordinal, (section, subheading, anchor, text) in enumerate(grouped, start=1):
        sec_slug = _slugify(section)
        chunk_id = f"{spec.doc_id}::{sec_slug}::c{ordinal:04d}"
        chunks.append(
            Chunk(
                chunk_id=chunk_id,
                doc_id=spec.doc_id,
                ticker=spec.ticker.upper(),
                company_name=spec.company_name,
                cik=spec.cik,
                accession_number=spec.accession_number,
                form=spec.form.upper(),
                fiscal_period=spec.fiscal_period,
                period_end=spec.period_end,
                filing_date=spec.filing_date,
                source_url=spec.source_url,
                section=section,
                subheading=subheading,
                anchor=anchor,
                ordinal=ordinal,
                page=None,  # HTML filings do not provide verified pagination.
                text=text,
                char_len=len(text),
            )
        )
    return chunks


def parse_and_chunk_filing(
    html_bytes: bytes,
    spec: FilingSpec,
    *,
    max_chars: int = DEFAULT_MAX_CHUNK_CHARS,
    min_chars: int = DEFAULT_MIN_CHUNK_CHARS,
) -> list[Chunk]:
    blocks = parse_filing_html(html_bytes, spec)
    return chunk_blocks(blocks, spec, max_chars=max_chars, min_chars=min_chars)


def compute_chunks_sha256(chunks: Iterable[Chunk]) -> str:
    payload = [c.to_dict() for c in chunks]
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()
