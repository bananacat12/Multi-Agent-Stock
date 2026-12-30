"""Structured temporal constraint parsing and filing-date eligibility evaluation (RAG-01 R4)."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
import re

VALID_TEMPORAL_OPERATORS = {"<=", "<", "=="}

_MONTH_MAP: dict[str, int] = {
    "january": 1, "jan": 1,
    "february": 2, "feb": 2,
    "march": 3, "mar": 3,
    "april": 4, "apr": 4,
    "may": 5,
    "june": 6, "jun": 6,
    "july": 7, "jul": 7,
    "august": 8, "aug": 8,
    "september": 9, "sep": 9, "sept": 9,
    "october": 10, "oct": 10,
    "november": 11, "nov": 11,
    "december": 12, "dec": 12,
}

_MONTH_NAMES_PAT = (
    r"(?:january|february|march|april|may|june|july|august|september|october|november|december|"
    r"jan\.?|feb\.?|mar\.?|apr\.?|jun\.?|jul\.?|aug\.?|sept?\.?|oct\.?|nov\.?|dec\.?)"
)

_ISO_DATE_RE = re.compile(r"^(20\d{2})-(\d{2})-(\d{2})$")
_SLASH_DATE_RE = re.compile(r"^(\d{1,2})/(\d{1,2})/(20\d{2})$")
# Month-first with optional ordinal suffix: "June 30, 2026", "June 30th, 2026", "Jun 1st, 2026"
_MONTH_DAY_YEAR_RE = re.compile(
    rf"^(?P<mon>{_MONTH_NAMES_PAT})\s+(?P<day>\d{{1,2}})(?:st|nd|rd|th)?,?\s+(?P<year>20\d{{2}})$",
    re.IGNORECASE,
)
# Day-first with optional ordinal suffix: "30 June 2026", "30th June 2026", "1st July, 2026"
_DAY_MONTH_YEAR_RE = re.compile(
    rf"^(?P<day>\d{{1,2}})(?:st|nd|rd|th)?\s+(?:of\s+)?(?P<mon>{_MONTH_NAMES_PAT}),?\s+(?P<year>20\d{{2}})$",
    re.IGNORECASE,
)
# Vietnamese written date: "ngày 30 tháng 6 năm 2026", "30 tháng 06 năm 2026"
_VI_DATE_RE = re.compile(
    r"^(?:ngày\s+)?(?P<day>\d{1,2})\s+tháng\s+(?P<mon>\d{1,2})\s+năm\s+(?P<year>20\d{2})$",
    re.IGNORECASE,
)

# Permissive date-token pattern capturing BOTH valid and invalid calendar dates (e.g. 2026-02-29, 31 June 2026)
# so invalid dates are caught and refused rather than silently dropped!
_DATE_TOKEN_PATTERN = (
    r"(?:20\d{2}-\d{2}-\d{2})|"
    r"(?:\d{1,2}/\d{1,2}/20\d{2})|"
    rf"(?:{_MONTH_NAMES_PAT}\s+\d{{1,2}}(?:st|nd|rd|th)?,?\s+20\d{{2}})|"
    rf"(?:\d{{1,2}}(?:st|nd|rd|th)?\s+(?:of\s+)?{_MONTH_NAMES_PAT},?\s+20\d{{2}})|"
    r"(?:(?:ngày\s+)?\d{1,2}\s+tháng\s+\d{1,2}\s+năm\s+20\d{2})"
)
_ANY_DATE_RE = re.compile(rf"(?<!\w)(?P<date>{_DATE_TOKEN_PATTERN})(?!\w)", re.IGNORECASE)

# Ordered from most specific phrasing to most general so "on or before" beats "before" / "on",
# "strictly before" beats "before", and "available on"/"available by" beat bare "on"/"by".
_LEAD_PHRASES_PAT = (
    r"as_of\s*[=:]?\s*|"
    r"(?:publicly\s+)?available\s+(?:strictly\s+before|prior\s+to|earlier\s+than|before|on\s+or\s+before|as\s+of|through|up\s+to|no\s+later\s+than|by|on)\s+|"
    r"(?:filed|submitted|published|released|disclosed)\s+(?:strictly\s+before|prior\s+to|earlier\s+than|before|on\s+or\s+before|as\s+of|through|up\s+to|no\s+later\s+than|by|on)\s+|"
    r"known\s+(?:strictly\s+before|prior\s+to|before|on\s+or\s+before|as\s+of|through|up\s+to|by|on)\s+|"
    r"strictly\s+before\s+|"
    r"prior\s+to\s+|"
    r"earlier\s+than\s+|"
    r"preceding\s+|"
    r"on\s+or\s+before\s+|"
    r"no\s+later\s+than\s+|"
    r"through\s+|"
    r"up\s+to\s+|"
    r"before\s+|"
    r"as\s+of\s+|"
    # Vietnamese temporal leads
    r"(?:đã\s+)?(?:nộp|công\s+bố|phát\s+hành|có\s+sẵn)\s+(?:vào\s+hoặc\s+trước|trước|tính\s+đến|đến\s+hết|đến|chậm\s+nhất\s+là|đúng|vào)(?:\s+ngày)?\s+|"
    r"vào\s+hoặc\s+trước(?:\s+ngày)?\s+|"
    r"chậm\s+nhất\s+là(?:\s+ngày)?\s+|"
    r"đến\s+hết(?:\s+ngày)?\s+|"
    r"tính\s+đến(?:\s+ngày)?\s+|"
    r"trước\s+ngày\s+|"
    r"trước\s+(?=20\d{2}-|\d{1,2}/\d{1,2}/20\d{2}|\d{1,2}\s+tháng)|"
    r"tại\s+thời\s+điểm(?:\s+ngày)?\s+"
)

_TEMPORAL_LEAD_RE = re.compile(
    rf"(?<!\w)(?P<lead>{_LEAD_PHRASES_PAT})"
    rf"(?P<date>{_DATE_TOKEN_PATTERN})(?!\w)",
    re.IGNORECASE,
)

# Fail-closed detector: temporal filing lead followed by an unparsed date-like token
# (e.g. "available by end of June 2026", "filed before 2026/06/30", "available on Jun-2026", "available by Q2 2026").
_UNPARSED_TEMPORAL_LEAD_RE = re.compile(
    rf"(?<!\w)(?P<lead>"
    r"(?:publicly\s+)?available\s+(?:strictly\s+before|prior\s+to|earlier\s+than|before|on\s+or\s+before|as\s+of|through|up\s+to|no\s+later\s+than|by|on)\s+|"
    r"(?:filed|submitted|published|released|disclosed)\s+(?:strictly\s+before|prior\s+to|earlier\s+than|before|on\s+or\s+before|as\s+of|through|up\s+to|no\s+later\s+than|by|on)\s+|"
    r"(?:đã\s+)?(?:nộp|công\s+bố|phát\s+hành|có\s+sẵn)\s+(?:vào\s+hoặc\s+trước|trước|tính\s+đến|đến\s+hết|đến|chậm\s+nhất\s+là|đúng|vào)(?:\s+ngày)?\s+|"
    r"tính\s+đến\s+ngày\s+|"
    r"trước\s+ngày\s+"
    r")"
    r"(?P<rest>[^,.;?!]{2,40})",
    re.IGNORECASE,
)
_DATE_LIKE_CONTENT_RE = re.compile(
    rf"(?:20\d{{2}}|{_MONTH_NAMES_PAT}|tháng|\d{{1,2}}[-/]\d{{1,2}}|\bq[1-4]\b|\bfy\s*20\d{{2}}|\d{{1,2}}(?:st|nd|rd|th)\b)",
    re.IGNORECASE,
)

# Explicit filing-availability / publication cutoff context words.
_FILING_CUTOFF_CONTEXT_RE = re.compile(
    r"(?:filings?\s+(?:publicly\s+)?available|publicly\s+available|available\s+(?:filings?|reports?|disclosures?|data|information)|"
    r"based\s+(?:only\s+)?on\s+(?:the\s+)?(?:filings?|reports?|disclosures?|data|information)|"
    r"using\s+(?:only\s+)?(?:the\s+)?(?:filings?|reports?|disclosures?|data|information)|"
    r"(?:filings?|reports?|disclosures?)\s+(?:filed|published|released|disclosed|submitted|existing|accessible|available)|"
    r"filed\s+(?:strictly\s+before|prior\s+to|before|on\s+or\s+before|by|through|up\s+to|as\s+of|on)|"
    r"published\s+(?:strictly\s+before|prior\s+to|before|on\s+or\s+before|by|through|as\s+of|on)|"
    r"known\s+(?:as\s+of|by|on|before)|point[\s-]+in[\s-]+time|cut[\s-]*off|look[\s-]*ahead|"
    r"chỉ\s+dựa\s+trên|dựa\s+trên\s+(?:các\s+)?báo\s+cáo|báo\s+cáo\s+(?:đã\s+)?(?:công\s+bố|nộp|phát\s+hành|có\s+sẵn)|"
    r"dữ\s+liệu\s+(?:đã\s+)?(?:công\s+bố|có\s+sẵn)|ngày\s+(?:nộp|công\s+bố)|trước\s+ngày)",
    re.IGNORECASE,
)

# Explicit balance-sheet / period-end observation cues (maps to fiscal_period, NOT filing cutoff!).
_EXPLICIT_BALANCE_SHEET_CONTEXT_RE = re.compile(
    r"(?:balance\s+sheet|period\s+ended|quarter\s+ended|fiscal\s+year\s+ended|months\s+ended|ended|"
    r"bảng\s+cân\s+đối|tại\s+ngày|kết\s+thúc(?:\s+ngày)?)\s*$",
    re.IGNORECASE,
)

# Context indicating a date IS tied to filing/report temporal filtering even when operator phrasing is unrecognized.
_UNRESOLVED_FILING_TEMPORAL_RE = re.compile(
    r"(?:filings?|reports?|disclosures?|sec\s+filings?|10-[kq]|báo\s+cáo|hồ\s+sơ)"
    r"[^?.!;]{0,55}"
    r"(?:around|near|circa|after|since|following|until|from|between|during|effective|dated|within|vào\s+khoảng|sau\s+ngày|kể\s+từ|quanh\s+ngày)\s*$",
    re.IGNORECASE,
)
_UNRESOLVED_AFTER_FILING_RE = re.compile(
    r"(?:around|near|circa|after|since|following|quanh\s+ngày|sau\s+ngày|kể\s+từ\s+ngày)\s*$",
    re.IGNORECASE,
)
_FILING_NOUN_NEARBY_RE = re.compile(
    r"\b(?:filings?|reports?|disclosures?|available|published|filed|submitted|báo\s+cáo|công\s+bố|nộp|có\s+sẵn)\b",
    re.IGNORECASE,
)
_VI_DATE_CONTEXT_RE = re.compile(r"(?:ngày|tháng|năm|báo\s+cáo|tính\s+đến|trước\s+ngày|tại\s+ngày|nộp)", re.IGNORECASE)


@dataclass(frozen=True)
class TemporalConstraint:
    date: str  # ISO YYYY-MM-DD (or raw string if ambiguous/invalid)
    role: str  # "filing_cutoff" | "filing_date_exact" | "balance_sheet" | "ambiguous"
    operator: str | None  # "<=" | "<" | "==" | None
    inclusive: bool | None  # True | False | None
    ambiguity_state: str  # "resolved" | "ambiguous_date_role" | "ambiguous_date_format" | "ambiguous_temporal_constraint" | "invalid_date"
    source_span: tuple[int, int]
    raw_text: str


def parse_iso_date(value: str, field_name: str = "as_of") -> date:
    try:
        parsed = date.fromisoformat(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid ISO date for {field_name}: {value!r}") from exc
    if parsed.isoformat() != value:
        raise ValueError(f"Date for {field_name} must use YYYY-MM-DD format: {value!r}")
    return parsed


def parse_flexible_date_detailed(raw: str, *, prefer_dmy: bool = False) -> tuple[str | None, str | None]:
    """Parse supported flexible date formats, returning (iso_date, error_state).

    Supported unambiguous formats:
      - ISO: YYYY-MM-DD (2026-06-30)
      - Month-first with optional ordinal: June 30, 2026 / June 30th, 2026 / Jun 30, 2026
      - Day-first with optional ordinal: 30 June 2026 / 30th June 2026 / 30 Jun 2026
      - Vietnamese: ngày 30 tháng 6 năm 2026 / 30 tháng 6 năm 2026
      - Numeric slash A/B/YYYY:
          * A > 12 and 1 <= B <= 12 -> unambiguously DD/MM/YYYY (e.g. 30/06/2026 -> 2026-06-30)
          * 1 <= A <= 12 and B > 12 -> unambiguously MM/DD/YYYY (e.g. 06/30/2026 -> 2026-06-30)
          * 1 <= A <= 12 and 1 <= B <= 12 and A == B -> unambiguous (e.g. 06/06/2026 -> 2026-06-06)
          * 1 <= A <= 12 and 1 <= B <= 12 and A != B:
              - if prefer_dmy=True (Vietnamese context like "ngày 06/07/2026") -> DD/MM/YYYY
              - else -> (None, "ambiguous_date_format") so caller clarifies rather than guessing!
          * Impossible calendar dates (e.g. 2026-02-29, 31/02/2026, 31 June 2026) -> (None, "invalid_date")
    """
    s = raw.strip()
    m_iso = _ISO_DATE_RE.fullmatch(s)
    if m_iso:
        try:
            return date(int(m_iso.group(1)), int(m_iso.group(2)), int(m_iso.group(3))).isoformat(), None
        except ValueError:
            return None, "invalid_date"

    m_slash = _SLASH_DATE_RE.fullmatch(s)
    if m_slash:
        a, b, y = int(m_slash.group(1)), int(m_slash.group(2)), int(m_slash.group(3))
        if a < 1 or b < 1 or a > 31 or b > 31:
            return None, "invalid_date"
        if a > 12 and b > 12:
            return None, "invalid_date"
        if a > 12:
            # Unambiguous DD/MM/YYYY
            try:
                return date(y, b, a).isoformat(), None
            except ValueError:
                return None, "invalid_date"
        if b > 12:
            # Unambiguous MM/DD/YYYY
            try:
                return date(y, a, b).isoformat(), None
            except ValueError:
                return None, "invalid_date"
        # Both a and b are in 1..12
        if a == b:
            try:
                return date(y, a, b).isoformat(), None
            except ValueError:
                return None, "invalid_date"
        if prefer_dmy:
            try:
                return date(y, b, a).isoformat(), None
            except ValueError:
                return None, "invalid_date"
        return None, "ambiguous_date_format"

    m_mdy = _MONTH_DAY_YEAR_RE.fullmatch(s)
    if m_mdy:
        mon_key = m_mdy.group("mon").rstrip(".").lower()
        mon = _MONTH_MAP.get(mon_key)
        if mon is None:
            return None, "invalid_date"
        try:
            return date(int(m_mdy.group("year")), mon, int(m_mdy.group("day"))).isoformat(), None
        except ValueError:
            return None, "invalid_date"

    m_dmy_w = _DAY_MONTH_YEAR_RE.fullmatch(s)
    if m_dmy_w:
        mon_key = m_dmy_w.group("mon").rstrip(".").lower()
        mon = _MONTH_MAP.get(mon_key)
        if mon is None:
            return None, "invalid_date"
        try:
            return date(int(m_dmy_w.group("year")), mon, int(m_dmy_w.group("day"))).isoformat(), None
        except ValueError:
            return None, "invalid_date"

    m_vi = _VI_DATE_RE.fullmatch(s)
    if m_vi:
        try:
            return date(int(m_vi.group("year")), int(m_vi.group("mon")), int(m_vi.group("day"))).isoformat(), None
        except ValueError:
            return None, "invalid_date"

    return None, "unparsed_date"


def parse_flexible_date(raw: str, *, prefer_dmy: bool = False) -> str | None:
    """Backward-compatible wrapper returning ISO YYYY-MM-DD or None if invalid/ambiguous."""
    iso, _err = parse_flexible_date_detailed(raw, prefer_dmy=prefer_dmy)
    return iso


def normalize_temporal_operator(
    as_of: str | None,
    *,
    as_of_inclusive: bool = True,
    as_of_operator: str | None = None,
) -> tuple[str | None, bool]:
    """Return canonical (operator, inclusive) for a QueryFilter temporal cutoff."""
    if not as_of:
        return None, True
    if as_of_operator is not None:
        op = as_of_operator.strip()
        if op not in VALID_TEMPORAL_OPERATORS:
            raise ValueError(f"Unsupported temporal operator: {as_of_operator!r}")
        return op, (op != "<")
    return ("<=" if as_of_inclusive else "<"), bool(as_of_inclusive)


def filing_date_satisfies_constraint(
    filing_date_str: str,
    cutoff_date_str: str,
    *,
    operator: str | None = None,
    inclusive: bool = True,
) -> bool:
    """Strictly evaluate filing_date against a temporal cutoff (NEVER comparing period_end!)."""
    eff_op, _ = normalize_temporal_operator(
        cutoff_date_str,
        as_of_inclusive=inclusive,
        as_of_operator=operator,
    )
    fdate = parse_iso_date(filing_date_str, "filing_date")
    cdate = parse_iso_date(cutoff_date_str, "as_of")
    if eff_op == "<":
        return fdate < cdate
    if eff_op == "==":
        return fdate == cdate
    return fdate <= cdate


def _lead_to_role_and_operator(lead_lower: str) -> tuple[str, str, bool]:
    s = re.sub(r"\s+", " ", lead_lower).strip()

    if (
        "strictly before" in s
        or "prior to" in s
        or "earlier than" in s
        or s.startswith("preceding")
        or (("before" in s and "on or before" not in s) and not s.startswith("as_of"))
        or ("trước" in s and "vào hoặc trước" not in s)
    ):
        return "filing_cutoff", "<", False

    if re.fullmatch(r"(?:filed|submitted)\s+on", s) or re.fullmatch(
        r"(?:đã\s+)?nộp\s+(?:đúng|vào)(?:\s+ngày)?", s
    ):
        return "filing_date_exact", "==", True

    return "filing_cutoff", "<=", True


def extract_temporal_constraints(
    query: str,
    *,
    ticker_period_ends: set[str] | None = None,
    has_explicit_as_of: bool = False,
    has_explicit_period: bool = False,
) -> list[TemporalConstraint]:
    """Classify all temporal date expressions in query into structured TemporalConstraint records.

    Guarantees:
      - Supports ISO, Month DD(th), YYYY, DD(th) Month YYYY, Vietnamese 'ngày D tháng M năm YYYY',
        and unambiguous slash dates; clarifies on ambiguous DD/MM vs MM/DD slash dates.
      - Paraphrases like 'available by D', 'available on D', 'on or before D', 'through D', 'tính đến ngày D' -> <= D.
      - 'before D', 'prior to D', 'strictly before D', 'trước ngày D' -> < D.
      - 'filed on D' -> == D.
      - Never silently drops a filing-context temporal constraint whose date cannot be parsed!
    """
    t_period_ends = ticker_period_ends or set()
    constraints: list[TemporalConstraint] = []
    consumed_spans: list[tuple[int, int]] = []
    is_vi_query = bool(_VI_DATE_CONTEXT_RE.search(query))

    def _span_overlaps(start: int, end: int) -> bool:
        return any(not (end <= s or start >= e) for s, e in consumed_spans)

    for m in _TEMPORAL_LEAD_RE.finditer(query):
        lead_raw = m.group("lead")
        lead = lead_raw.lower().strip()
        raw_date = m.group("date")
        prefer_dmy = is_vi_query or bool(re.search(r"ngày", lead, re.IGNORECASE))
        iso, date_err = parse_flexible_date_detailed(raw_date, prefer_dmy=prefer_dmy)
        span = (m.start(), m.end())
        consumed_spans.append(span)

        if not iso:
            amb_state = date_err if date_err in {"invalid_date", "ambiguous_date_format"} else "invalid_date"
            constraints.append(
                TemporalConstraint(
                    date=raw_date,
                    role="ambiguous",
                    operator=None,
                    inclusive=None,
                    ambiguity_state=amb_state,
                    source_span=span,
                    raw_text=m.group(0).strip(),
                )
            )
            continue

        prefix_wide = query[max(0, m.start() - 105) : m.start()]
        prefix_near = query[max(0, m.start() - 48) : m.start()]
        suffix_near = query[m.end() : min(len(query), m.end() + 28)]

        is_bare_as_of = bool(re.fullmatch(r"(?:as\s+of|tính\s+đến(?:\s+ngày)?|tại\s+thời\s+điểm(?:\s+ngày)?)", lead))

        # 1. Explicit filing-cutoff / availability / before / exact-filing phrasing ALWAYS wins over period_end!
        if not is_bare_as_of or _FILING_CUTOFF_CONTEXT_RE.search(prefix_wide):
            role, op, incl = _lead_to_role_and_operator(lead)
            if _EXPLICIT_BALANCE_SHEET_CONTEXT_RE.search(prefix_near) and is_bare_as_of and not _FILING_CUTOFF_CONTEXT_RE.search(prefix_wide):
                constraints.append(
                    TemporalConstraint(
                        date=iso,
                        role="balance_sheet",
                        operator=None,
                        inclusive=None,
                        ambiguity_state="resolved",
                        source_span=span,
                        raw_text=m.group(0).strip(),
                    )
                )
                continue
            constraints.append(
                TemporalConstraint(
                    date=iso,
                    role=role,
                    operator=op,
                    inclusive=incl,
                    ambiguity_state="resolved",
                    source_span=span,
                    raw_text=m.group(0).strip(),
                )
            )
            continue

        # 2. Bare "as of <date>" / "tính đến ngày <date>"
        if _EXPLICIT_BALANCE_SHEET_CONTEXT_RE.search(prefix_near) or re.match(
            r"^\s*\(\s*FY20\d{2}(?:-Q[1-4])?\s*\)", suffix_near, re.IGNORECASE
        ):
            constraints.append(
                TemporalConstraint(
                    date=iso,
                    role="balance_sheet",
                    operator=None,
                    inclusive=None,
                    ambiguity_state="resolved",
                    source_span=span,
                    raw_text=m.group(0).strip(),
                )
            )
            continue

        # 3. Bare "as of <company_period_end>" without cutoff/balance-sheet cues -> ambiguous_date_role!
        if iso in t_period_ends:
            if has_explicit_as_of and not has_explicit_period:
                constraints.append(
                    TemporalConstraint(
                        date=iso,
                        role="filing_cutoff",
                        operator="<=",
                        inclusive=True,
                        ambiguity_state="resolved",
                        source_span=span,
                        raw_text=m.group(0).strip(),
                    )
                )
            else:
                constraints.append(
                    TemporalConstraint(
                        date=iso,
                        role="ambiguous",
                        operator=None,
                        inclusive=None,
                        ambiguity_state="ambiguous_date_role",
                        source_span=span,
                        raw_text=m.group(0).strip(),
                    )
                )
            continue

        # 4. Bare "as of <date>" not matching company period_end -> inclusive filing cutoff
        constraints.append(
            TemporalConstraint(
                date=iso,
                role="filing_cutoff",
                operator="<=",
                inclusive=True,
                ambiguity_state="resolved",
                source_span=span,
                raw_text=m.group(0).strip(),
            )
        )

    # 5. Fail-closed scan for any filing/availability lead whose date expression failed to parse cleanly!
    for m in _UNPARSED_TEMPORAL_LEAD_RE.finditer(query):
        if _span_overlaps(m.start(), m.end()):
            continue
        rest = m.group("rest").strip()
        if _DATE_LIKE_CONTENT_RE.search(rest):
            span = (m.start(), m.end())
            consumed_spans.append(span)
            constraints.append(
                TemporalConstraint(
                    date=rest,
                    role="ambiguous",
                    operator=None,
                    inclusive=None,
                    ambiguity_state="ambiguous_temporal_constraint",
                    source_span=span,
                    raw_text=m.group(0).strip(),
                )
            )

    # 6. Fail-safe scan for any remaining date tokens paired with filing/availability temporal context
    #    that did NOT match a known operator (e.g. "using filings around 2026-06-30", "filings after 30 June 2026").
    for m in _ANY_DATE_RE.finditer(query):
        if _span_overlaps(m.start(), m.end()):
            continue
        raw_date = m.group("date")
        prefix_wide = query[max(0, m.start() - 80) : m.start()]
        prefix_near = query[max(0, m.start() - 35) : m.start()]
        suffix_near = query[m.end() : min(len(query), m.end() + 28)]
        prefer_dmy = is_vi_query or bool(re.search(r"ngày", prefix_near, re.IGNORECASE))
        iso, date_err = parse_flexible_date_detailed(raw_date, prefer_dmy=prefer_dmy)

        if _EXPLICIT_BALANCE_SHEET_CONTEXT_RE.search(prefix_near) or re.match(
            r"^\s*\(\s*FY20\d{2}(?:-Q[1-4])?\s*\)", suffix_near, re.IGNORECASE
        ):
            if iso:
                constraints.append(
                    TemporalConstraint(
                        date=iso,
                        role="balance_sheet",
                        operator=None,
                        inclusive=None,
                        ambiguity_state="resolved",
                        source_span=(m.start(), m.end()),
                        raw_text=raw_date,
                    )
                )
            elif date_err == "invalid_date":
                constraints.append(
                    TemporalConstraint(
                        date=raw_date,
                        role="ambiguous",
                        operator=None,
                        inclusive=None,
                        ambiguity_state="invalid_date",
                        source_span=(m.start(), m.end()),
                        raw_text=raw_date,
                    )
                )
            continue

        if _UNRESOLVED_FILING_TEMPORAL_RE.search(prefix_wide) or (
            _UNRESOLVED_AFTER_FILING_RE.search(prefix_near) and _FILING_NOUN_NEARBY_RE.search(query)
        ):
            amb_state = date_err if date_err in {"invalid_date", "ambiguous_date_format"} else "ambiguous_temporal_constraint"
            constraints.append(
                TemporalConstraint(
                    date=iso or raw_date,
                    role="ambiguous",
                    operator=None,
                    inclusive=None,
                    ambiguity_state=amb_state,
                    source_span=(m.start(), m.end()),
                    raw_text=query[max(0, m.start() - 18) : m.end()].strip(),
                )
            )
            continue

        if iso is None and _FILING_NOUN_NEARBY_RE.search(query):
            amb_state = date_err if date_err in {"invalid_date", "ambiguous_date_format"} else "ambiguous_temporal_constraint"
            constraints.append(
                TemporalConstraint(
                    date=raw_date,
                    role="ambiguous",
                    operator=None,
                    inclusive=None,
                    ambiguity_state=amb_state,
                    source_span=(m.start(), m.end()),
                    raw_text=raw_date,
                )
            )

    constraints.sort(key=lambda c: c.source_span[0])
    return constraints
