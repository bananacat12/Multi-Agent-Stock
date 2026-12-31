from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Iterable

from .models import Chunk, QueryFilter
from .temporal_scope import (
    TemporalConstraint,
    _ANY_DATE_RE,
    _FILING_CUTOFF_CONTEXT_RE,
    extract_temporal_constraints,
    filing_date_satisfies_constraint,
    parse_flexible_date as _parse_flexible_date,
    parse_iso_date,
)

COMPANY_ALIASES: dict[str, tuple[str, ...]] = {
    "AAPL": ("aapl", "apple"),
    "MSFT": ("msft", "microsoft"),
    "NVDA": ("nvda", "nvidia"),
    "AMZN": ("amzn", "amazon"),
    "GOOGL": ("googl", "goog", "alphabet", "google"),
    "META": ("meta", "facebook"),
    "TSLA": ("tsla", "tesla"),
    "NFLX": ("nflx", "netflix"),
    "AMD": ("amd", "advanced micro devices"),
    "INTC": ("intc", "intel"),
    "ORCL": ("orcl", "oracle"),
    "IBM": ("ibm",),
    "CRM": ("crm", "salesforce"),
    "ADBE": ("adbe", "adobe"),
    "AVGO": ("avgo", "broadcom"),
    "TSM": ("tsm", "tsmc"),
    "JPM": ("jpm", "jpmorgan", "jp morgan"),
    "WMT": ("wmt", "walmart"),
    "COST": ("cost", "costco"),
    "DIS": ("dis", "disney"),
    "BABA": ("baba", "alibaba"),
    "UBER": ("uber",),
    "SNOW": ("snow", "snowflake"),
    "PLTR": ("pltr", "palantir"),
    "COIN": ("coin", "coinbase"),
    "QCOM": ("qcom", "qualcomm"),
    "PYPL": ("pypl", "paypal"),
    "SHOP": ("shop", "shopify"),
    "SPOT": ("spot", "spotify"),
    "PANW": ("panw", "palo alto networks"),
    "CRWD": ("crwd", "crowdstrike"),
    "LLY": ("lly", "eli lilly"),
    "UNH": ("unh", "unitedhealth"),
    "XOM": ("xom", "exxon", "exxonmobil"),
    "CVX": ("cvx", "chevron"),
    "NKE": ("nke", "nike"),
    "SBUX": ("sbux", "starbucks"),
    "MCD": ("mcd", "mcdonald", "mcdonalds"),
}

_CORPORATE_SUFFIXES = {
    "inc", "incorporated", "corp", "corporation", "co", "company",
    "ltd", "limited", "llc", "plc", "holdings", "holding", "group",
    "technologies", "technology", "systems", "international", "sa", "nv",
}

_NON_TICKER_ACRONYMS = {
    "AI", "API", "AR", "AWS", "BPS", "CAGR", "CAPEX", "CEO", "CFO", "COO",
    "CPU", "CTO", "DA", "DC", "EBITDA", "EN", "EPS", "ETF", "EU", "FCF",
    "FORM", "FY", "GAAP", "GPU", "HTML", "INC", "IP", "IPO", "IRS", "IT",
    "ITEM", "JSON", "LLC", "LLM", "LTD", "MD", "NET", "NOPA", "NOPAS",
    "NOTE", "NYSE", "ODM", "OEM", "OEMS", "OHIO", "OPEX", "OS", "PART",
    "PC", "PLC", "PORTS", "Q1", "Q2", "Q3", "Q4", "QOQ", "QTD", "RAG",
    "RPO", "SB", "SEC", "TAX", "TCJA", "TTM", "TV", "UK", "US", "USA",
    "USD", "VI", "VR", "YOY", "YTD", "CORP", "FY25", "FY26", "FY27",
    "FY28", "FY29", "FY30", "H20", "B200", "GB200", "WHAT", "HOW", "THE",
    "AND", "FOR", "FROM", "WITH", "THAT", "THIS", "WERE", "WAS", "ARE",
}

_ORDINAL_Q_MAP = {
    "first": 1, "1st": 1, "1": 1, "i": 1,
    "second": 2, "2nd": 2, "2": 2, "ii": 2,
    "third": 3, "3rd": 3, "3": 3, "iii": 3,
    "fourth": 4, "4th": 4, "4": 4, "iv": 4,
}

_COMPARE_HINT_RE = re.compile(
    r"\b(?:compare|comparison|versus|vs\.?|difference|change\s+between|from\s+q[1-4]|"
    r"so\s+sánh|chênh\s+lệch|biến\s+động\s+giữa|giữa\s+hai\s+kỳ|từ\s+q[1-4]|so\s+với)\b",
    re.IGNORECASE,
)

_LATEST_HINT_RE = re.compile(
    r"\b(?:latest|most\s+recent|newest|mới\s+nhất|gần\s+nhất)\b",
    re.IGNORECASE,
)

# Abbreviated multi-quarter lists sharing a trailing fiscal year:
#   "Q2 and Q3 FY2026", "Q2, Q3, and Q4 FY2026", "Q2 versus Q3 of fiscal 2026", "Q2 vs Q3 of fiscal year 2026"
_EN_Q_LIST_TRAILING_FY_RE = re.compile(
    r"\b(?P<qlist>q[1-4](?:(?:\s*,\s*(?:and\s+)?|\s+(?:and|&|vs\.?|versus|to)\s+)q[1-4])+)"
    r"\s*(?:(?:of|in|for)\s+)?(?:fiscal\s+(?:year\s+)?|fy\s*)(?P<year>20\d{2})\b",
    re.IGNORECASE,
)
# Vietnamese abbreviated multi-quarter lists sharing a trailing fiscal year:
#   "quý 2, quý 3 và quý 4 năm tài chính 2026", "quý 2 và quý 3 năm tài chính 2026", "quý 2, 3 và 4 năm tài chính 2026"
_VI_Q_LIST_TRAILING_FY_RE = re.compile(
    r"\b(?P<qlist>quý\s*[1-4](?:(?:\s*,\s*(?:và\s+)?|\s+(?:và|với|so\s+với|đến)\s+)(?:quý\s*)?[1-4])+)"
    r"\s*(?:của\s+)?(?:năm\s+tài\s+chính\s+|fy\s*|năm\s+)(?P<year>20\d{2})\b",
    re.IGNORECASE,
)
# Single "Q2 of fiscal 2026" / "Q3 of fiscal year 2026"
_EN_SINGLE_Q_OF_FY_RE = re.compile(
    r"\bq([1-4])\s+(?:of|in)\s+(?:fiscal\s+(?:year\s+)?|fy\s*)(20\d{2})\b",
    re.IGNORECASE,
)

_FY_QUARTER_RE = re.compile(r"\bfy\s*(20\d{2})\s*[-/\s]?\s*q([1-4])\b", re.IGNORECASE)
_QUARTER_FY_RE = re.compile(r"\bq([1-4])\s*[-/\s]?\s*(?:fy\s*)?(20\d{2})\b", re.IGNORECASE)
_EN_QUARTER_RE = re.compile(
    r"\b(first|1st|second|2nd|third|3rd|fourth|4th)\s+quarter\s+(?:of\s+)?(?:fiscal\s+(?:year\s+)?|fy\s*)?(20\d{2})\b",
    re.IGNORECASE,
)
_VI_QUARTER_RE = re.compile(
    r"\bquý\s*([1-4]|iv|iii|ii|i)\s*(?:của\s+)?(?:năm\s+tài\s+chính\s+|fy\s*|năm\s+|/)?(20\d{2})\b",
    re.IGNORECASE,
)
_STANDALONE_FY_RE = re.compile(
    r"\b(?:fy\s*(20\d{2})|(?:fiscal\s+year|fiscal|năm\s+tài\s+chính)\s+(20\d{2}))\b",
    re.IGNORECASE,
)
_BARE_Q_RE = re.compile(r"\bq([1-4])\b", re.IGNORECASE)
_BARE_VI_Q_RE = re.compile(r"\bquý\s*([1-4])\b", re.IGNORECASE)
_INVALID_Q_RE = re.compile(r"\b(?:(?:fy\s*20\d{2}\s*[-/\s]?)?q([05-9])|quý\s*([05-9]))\b", re.IGNORECASE)

_SUBPERIOD_PREFIX_RE = re.compile(
    r"(?:quarter|quý|half|six\s+months|nine\s+months|three\s+months|6\s+tháng|9\s+tháng|3\s+tháng)\s+(?:of\s+|của\s+)?$",
    re.IGNORECASE,
)
_GUIDANCE_HORIZON_RE = re.compile(
    r"(?:guidance|forecast|outlook|projection|target|dự\s+báo|triển\s+vọng)[^?.!;]{0,50}\b(?:for|cho)\s+$",
    re.IGNORECASE,
)

_FORM_RE = re.compile(r"\b(?:form\s+)?(10-k|10-q|8-k)\b", re.IGNORECASE)

_EXPLICIT_DOLLAR_TICKER_RE = re.compile(r"(?<![A-Za-z0-9])\$([A-Z]{2,5})\b")
_EXPLICIT_LABELED_TICKER_RE = re.compile(
    r"\b(?:ticker|symbol|mã(?:\s+chứng\s+khoán|\s+cổ\s+phiếu)?|cổ\s+phiếu)\s*[:=]?\s*([A-Z]{2,5})\b"
)
_POSSESSIVE_TICKER_RE = re.compile(r"\b([A-Z]{2,5})(?:'s|’s)\b")
_PREP_TICKER_RE = re.compile(r"\b(?:of|for|at|by|from|của)\s+([A-Z]{2,5})\b")

_PERIOD_DATE_CONTEXT_RE = re.compile(
    r"(?:as\s+of|ended|period\s+ended|quarter\s+ended|fiscal\s+year\s+ended|tại\s+ngày|kết\s+thúc(?:\s+ngày)?)\s*$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class QueryScopeResolution:
    effective_filter: QueryFilter
    status: str | None = None  # None | "refused" | "clarify"
    reason: str | None = None
    message: str | None = None
    mentioned_tickers: tuple[str, ...] = ()
    mentioned_periods: tuple[str, ...] = ()
    mentioned_forms: tuple[str, ...] = ()
    mentioned_as_of: str | None = None
    temporal_constraints: tuple[TemporalConstraint, ...] = ()
    unresolved_periods: tuple[str, ...] = ()


def _period_matches(chunk: Chunk, target: str) -> bool:
    t = target.strip().lower()
    return chunk.fiscal_period.lower() == t or chunk.period_end.lower() == t


def chunk_matches_filter(chunk: Chunk, query_filter: QueryFilter) -> bool:
    """Strict hard metadata predicate: ticker, form, period(s), and temporal filing_date cutoff."""
    qf = query_filter.normalized()
    if qf.ticker and chunk.ticker.upper() != qf.ticker:
        return False
    if qf.form and chunk.form.upper() != qf.form:
        return False
    if qf.periods:
        if not any(_period_matches(chunk, p) for p in qf.periods):
            return False
    if qf.as_of:
        if not filing_date_satisfies_constraint(
            chunk.filing_date,
            qf.as_of,
            operator=qf.as_of_operator,
            inclusive=qf.as_of_inclusive,
        ):
            return False
    return True


def filter_chunks(chunks: Iterable[Chunk], query_filter: QueryFilter) -> list[Chunk]:
    qf = query_filter.normalized()
    if qf.as_of:
        parse_iso_date(qf.as_of, "as_of")
    return [c for c in chunks if chunk_matches_filter(c, qf)]


def _build_dynamic_aliases(chunks: Iterable[Chunk]) -> dict[str, set[str]]:
    aliases: dict[str, set[str]] = {k: set(v) for k, v in COMPANY_ALIASES.items()}
    for c in chunks:
        ticker = c.ticker.upper()
        bucket = aliases.setdefault(ticker, set())
        bucket.add(ticker.lower())
        raw_name = c.company_name.strip().lower()
        if raw_name:
            bucket.add(raw_name)
            words = [w for w in re.findall(r"[a-z0-9]+", raw_name) if w not in _CORPORATE_SUFFIXES]
            if words:
                stem = " ".join(words)
                if len(stem) >= 3:
                    bucket.add(stem)
                if len(words[0]) >= 4:
                    bucket.add(words[0])
    return aliases


def extract_mentioned_tickers(
    query: str,
    known_tickers: Iterable[str] | None = None,
    *,
    chunks: Iterable[Chunk] | None = None,
) -> list[str]:
    lowered = query.lower()
    alias_map = _build_dynamic_aliases(chunks or ())
    for t in known_tickers or ():
        tu = t.upper()
        alias_map.setdefault(tu, set()).add(tu.lower())

    found: list[str] = []
    seen: set[str] = set()
    for ticker in sorted(alias_map.keys()):
        for alias in sorted(alias_map[ticker], key=len, reverse=True):
            if re.search(rf"(?<![a-z0-9]){re.escape(alias)}(?![a-z0-9])", lowered):
                if ticker not in seen:
                    found.append(ticker)
                    seen.add(ticker)
                break

    explicit_candidates: list[str] = []
    for pat in (_EXPLICIT_DOLLAR_TICKER_RE, _EXPLICIT_LABELED_TICKER_RE, _POSSESSIVE_TICKER_RE, _PREP_TICKER_RE):
        for m in pat.finditer(query):
            cand = m.group(1).strip().upper()
            if cand and cand not in _NON_TICKER_ACRONYMS and not re.fullmatch(r"(?:FY|Q)[0-9]+", cand):
                explicit_candidates.append(cand)

    for cand in explicit_candidates:
        if cand not in seen:
            found.append(cand)
            seen.add(cand)

    return found


def extract_mentioned_forms(query: str) -> list[str]:
    forms: list[str] = []
    for m in _FORM_RE.finditer(query):
        f = m.group(1).upper()
        if f not in forms:
            forms.append(f)
    return forms


def extract_mentioned_periods_detailed(
    query: str,
    *,
    chunks: Iterable[Chunk] = (),
    ticker: str | None = None,
    has_explicit_period_filter: bool = False,
    excluded_spans: Iterable[tuple[int, int]] = (),
    explicit_periods: Iterable[str] = (),
) -> tuple[list[str], list[str], list[str]]:
    """Extract fiscal periods including unambiguous abbreviated quarter lists.

    Returns `(resolved_periods, unresolved_bare_quarters, invalid_periods)`.
    Never silently drops abbreviated quarters (`Q4`, `Q3`, `quý 4`) or guesses when multiple FYs exist.
    """
    matches: list[tuple[int, int, str]] = []
    consumed: list[tuple[int, int]] = []
    excl = list(excluded_spans)
    invalid_periods: list[str] = []
    unresolved_periods: list[str] = []

    def _overlaps(start: int, end: int) -> bool:
        if any(not (end <= s or start >= e) for s, e in excl):
            return True
        return any(not (end <= s or start >= e) for s, e in consumed)

    # 0. Detect invalid quarters like Q5 / FY2026-Q5 / quý 5
    for m in _INVALID_Q_RE.finditer(query):
        if not _overlaps(m.start(), m.end()):
            invalid_periods.append(m.group(0).strip())
            consumed.append((m.start(), m.end()))

    # 1. Abbreviated quarter lists with shared trailing FY ("Q2 and Q3 FY2026", "Q2 versus Q3 of fiscal 2026", "quý 2, quý 3 và quý 4 năm tài chính 2026")
    for m in _EN_Q_LIST_TRAILING_FY_RE.finditer(query):
        if _overlaps(m.start(), m.end()):
            continue
        year = m.group("year")
        qlist_str = m.group("qlist")
        for qm in re.finditer(r"q([1-4])", qlist_str, re.IGNORECASE):
            pos = m.start() + qm.start()
            matches.append((pos, pos + len(qm.group(0)), f"FY{year}-Q{qm.group(1)}"))
        consumed.append((m.start(), m.end()))

    for m in _VI_Q_LIST_TRAILING_FY_RE.finditer(query):
        if _overlaps(m.start(), m.end()):
            continue
        year = m.group("year")
        qlist_str = m.group("qlist")
        for qm in re.finditer(r"(?:quý\s*)?([1-4])", qlist_str, re.IGNORECASE):
            pos = m.start() + qm.start()
            matches.append((pos, pos + len(qm.group(0)), f"FY{year}-Q{qm.group(1)}"))
        consumed.append((m.start(), m.end()))

    for m in _EN_SINGLE_Q_OF_FY_RE.finditer(query):
        if not _overlaps(m.start(), m.end()):
            matches.append((m.start(), m.end(), f"FY{m.group(2)}-Q{m.group(1)}"))
            consumed.append((m.start(), m.end()))

    # 2. Standard explicit period expressions
    for m in _FY_QUARTER_RE.finditer(query):
        if not _overlaps(m.start(), m.end()):
            matches.append((m.start(), m.end(), f"FY{m.group(1)}-Q{m.group(2)}"))
            consumed.append((m.start(), m.end()))

    for m in _QUARTER_FY_RE.finditer(query):
        if not _overlaps(m.start(), m.end()):
            matches.append((m.start(), m.end(), f"FY{m.group(2)}-Q{m.group(1)}"))
            consumed.append((m.start(), m.end()))

    for m in _EN_QUARTER_RE.finditer(query):
        if not _overlaps(m.start(), m.end()):
            q = _ORDINAL_Q_MAP[m.group(1).lower()]
            matches.append((m.start(), m.end(), f"FY{m.group(2)}-Q{q}"))
            consumed.append((m.start(), m.end()))

    for m in _VI_QUARTER_RE.finditer(query):
        if not _overlaps(m.start(), m.end()):
            q = _ORDINAL_Q_MAP[m.group(1).lower()]
            matches.append((m.start(), m.end(), f"FY{m.group(2)}-Q{q}"))
            consumed.append((m.start(), m.end()))

    for m in _STANDALONE_FY_RE.finditer(query):
        if _overlaps(m.start(), m.end()):
            continue
        prefix = query[max(0, m.start() - 60) : m.start()]
        if _SUBPERIOD_PREFIX_RE.search(prefix):
            continue
        if has_explicit_period_filter and _GUIDANCE_HORIZON_RE.search(prefix):
            continue
        year = m.group(1) or m.group(2)
        matches.append((m.start(), m.end(), f"FY{year}"))
        consumed.append((m.start(), m.end()))

    # 3. Resolve remaining bare quarters ("FY2026-Q2, FY2026-Q3, Q4" or "FY2026-Q2, Q3 and Q4")
    #    ONLY inherit fiscal year when there is EXACTLY ONE distinct fiscal year in the query (or explicit filter)!
    #    NEVER guess when 0 or >=2 distinct fiscal years exist!
    matched_fys: set[str] = set()
    for _, _, p in matches:
        mfy = re.match(r"^FY(20\d{2})\b", p, re.IGNORECASE)
        if mfy:
            matched_fys.add(mfy.group(1))
    explicit_fys: set[str] = set()
    for ep in explicit_periods:
        mfy = re.match(r"^FY(20\d{2})\b", ep.strip(), re.IGNORECASE)
        if mfy:
            explicit_fys.add(mfy.group(1))

    candidate_bare: list[tuple[int, int, str, str]] = []
    for pat in (_BARE_Q_RE, _BARE_VI_Q_RE):
        for m in pat.finditer(query):
            if _overlaps(m.start(), m.end()):
                continue
            qnum = m.group(1)
            candidate_bare.append((m.start(), m.end(), qnum, m.group(0).strip()))
            consumed.append((m.start(), m.end()))

    if candidate_bare:
        if len(matched_fys) == 1:
            inferred_yr = next(iter(matched_fys))
            for s, e, qnum, _raw in candidate_bare:
                matches.append((s, e, f"FY{inferred_yr}-Q{qnum}"))
        elif len(matched_fys) == 0 and len(explicit_fys) == 1:
            inferred_yr = next(iter(explicit_fys))
            for s, e, qnum, _raw in candidate_bare:
                matches.append((s, e, f"FY{inferred_yr}-Q{qnum}"))
        else:
            for _s, _e, _qnum, raw in candidate_bare:
                unresolved_periods.append(raw)

    # 4. Map explicit balance-sheet/period-end dates to known fiscal_period ONLY for resolved ticker.
    chunk_list = list(chunks)
    if chunk_list:
        period_end_to_periods: dict[str, set[str]] = {}
        for c in chunk_list:
            if ticker and c.ticker.upper() != ticker.upper():
                continue
            period_end_to_periods.setdefault(c.period_end, set()).add(c.fiscal_period)
        for m in _ANY_DATE_RE.finditer(query):
            if _overlaps(m.start(), m.end()):
                continue
            prefix = query[max(0, m.start() - 32) : m.start()]
            if not _PERIOD_DATE_CONTEXT_RE.search(prefix):
                continue
            prefix_wide = query[max(0, m.start() - 95) : m.start()]
            if _FILING_CUTOFF_CONTEXT_RE.search(prefix_wide):
                continue
            prefer_dmy = bool(re.search(r"ngày", prefix, re.IGNORECASE))
            iso = _parse_flexible_date(m.group("date"), prefer_dmy=prefer_dmy)
            if iso and iso in period_end_to_periods and len(period_end_to_periods[iso]) == 1:
                fp = next(iter(period_end_to_periods[iso]))
                matches.append((m.start(), m.end(), fp))
                consumed.append((m.start(), m.end()))

    matches.sort(key=lambda item: item[0])
    ordered: list[str] = []
    seen_upper: set[str] = set()
    for _, _, period in matches:
        pu = period.upper()
        if pu not in seen_upper:
            ordered.append(period)
            seen_upper.add(pu)
    return ordered, unresolved_periods, invalid_periods


def extract_mentioned_periods(
    query: str,
    *,
    chunks: Iterable[Chunk] = (),
    ticker: str | None = None,
    has_explicit_period_filter: bool = False,
    excluded_spans: Iterable[tuple[int, int]] = (),
) -> list[str]:
    ordered, _unresolved, _invalid = extract_mentioned_periods_detailed(
        query,
        chunks=chunks,
        ticker=ticker,
        has_explicit_period_filter=has_explicit_period_filter,
        excluded_spans=excluded_spans,
    )
    return ordered


def extract_mentioned_as_of(
    query: str,
    *,
    known_period_ends: set[str] | None = None,
    ticker_period_ends: set[str] | None = None,
) -> str | None:
    """Extract filing-availability cutoff date (YYYY-MM-DD) from query context."""
    constraints = extract_temporal_constraints(query, ticker_period_ends=ticker_period_ends)
    for tc in constraints:
        if tc.role in {"filing_cutoff", "filing_date_exact"} and tc.ambiguity_state == "resolved":
            return tc.date
    return None


def is_comparison_query(query: str, query_filter: QueryFilter) -> bool:
    qf = query_filter.normalized()
    if len(qf.periods) >= 2:
        return True
    return bool(_COMPARE_HINT_RE.search(query))


def _periods_conflict(explicit_periods: tuple[str, ...], mentioned_periods: list[str], *, compare_intent: bool) -> bool:
    if not explicit_periods or not mentioned_periods:
        return False
    exp_set = {p.upper() for p in explicit_periods}
    men_set = {p.upper() for p in mentioned_periods}
    if compare_intent and len(exp_set) == 1 and exp_set.issubset(men_set):
        return False
    for mp in men_set:
        if mp in exp_set:
            continue
        if re.fullmatch(r"FY20\d{2}", mp) and any(ep.startswith(f"{mp}-Q") for ep in exp_set):
            continue
        return True
    return False


def _dedupe_periods(periods: Iterable[str]) -> tuple[str, ...]:
    out: list[str] = []
    seen: set[str] = set()
    for p in periods:
        pu = p.strip().upper()
        if pu and pu not in seen:
            out.append(p.strip())
            seen.add(pu)
    return tuple(out)


def resolve_query_scope(
    query: str,
    query_filter: QueryFilter,
    chunks: Iterable[Chunk],
) -> QueryScopeResolution:
    """Resolve company/ticker, fiscal period(s), form, and as_of constraints and detect conflicts/ambiguity."""
    qf = query_filter.normalized()
    chunk_list = list(chunks)

    if qf.as_of:
        parse_iso_date(qf.as_of, "as_of")

    available_tickers = sorted({c.ticker.upper() for c in chunk_list})
    mentioned_tickers = extract_mentioned_tickers(query, available_tickers, chunks=chunk_list)
    mentioned_forms = extract_mentioned_forms(query)

    # 1. Explicit-vs-query ticker conflict check.
    if qf.ticker and mentioned_tickers and qf.ticker not in mentioned_tickers:
        return QueryScopeResolution(
            effective_filter=qf,
            status="refused",
            reason="conflicting_filter",
            message=(
                f"Refused: explicit ticker filter ({qf.ticker}) conflicts with company/ticker "
                f"mentioned in the question ({', '.join(mentioned_tickers)})."
            ),
            mentioned_tickers=tuple(mentioned_tickers),
            mentioned_forms=tuple(mentioned_forms),
        )

    # 2. Resolve ticker from explicit filter or query mentions.
    effective_ticker = qf.ticker
    if effective_ticker is None:
        if len(mentioned_tickers) > 1:
            return QueryScopeResolution(
                effective_filter=qf,
                status="clarify",
                reason="ambiguous_multiple_tickers",
                message=(
                    "Clarification needed: multiple companies were mentioned "
                    f"({', '.join(mentioned_tickers)}). Please specify one ticker via --ticker."
                ),
                mentioned_tickers=tuple(mentioned_tickers),
                mentioned_forms=tuple(mentioned_forms),
            )
        if len(mentioned_tickers) == 1:
            effective_ticker = mentioned_tickers[0]
        elif len(available_tickers) > 1:
            return QueryScopeResolution(
                effective_filter=qf,
                status="clarify",
                reason="ambiguous_ticker",
                message=(
                    "Clarification needed: please specify which company/ticker "
                    f"({', '.join(available_tickers)}) this question refers to."
                ),
                mentioned_tickers=(),
                mentioned_forms=tuple(mentioned_forms),
            )
        elif len(available_tickers) == 1:
            effective_ticker = available_tickers[0]

    # 3. Extract structured temporal constraints using ONLY the resolved company's period_ends.
    ticker_period_ends = (
        {c.period_end for c in chunk_list if c.ticker.upper() == effective_ticker}
        if effective_ticker
        else set()
    )
    temporal_constraints = extract_temporal_constraints(
        query,
        ticker_period_ends=ticker_period_ends,
        has_explicit_as_of=bool(qf.as_of),
        has_explicit_period=bool(qf.periods),
    )

    invalid_date_refs = [tc for tc in temporal_constraints if tc.ambiguity_state == "invalid_date"]
    if invalid_date_refs:
        return QueryScopeResolution(
            effective_filter=qf,
            status="refused",
            reason="invalid_filter",
            message=f"Refused: invalid calendar date in temporal constraint ({invalid_date_refs[0].date!r}).",
            mentioned_tickers=tuple(mentioned_tickers),
            mentioned_forms=tuple(mentioned_forms),
            temporal_constraints=tuple(temporal_constraints),
        )

    cutoff_refs = [
        tc
        for tc in temporal_constraints
        if tc.role in {"filing_cutoff", "filing_date_exact"} and tc.ambiguity_state == "resolved"
    ]
    ambiguous_date_refs = [
        tc
        for tc in temporal_constraints
        if tc.role == "ambiguous" or tc.ambiguity_state != "resolved"
    ]

    distinct_cutoff_specs = sorted({(tc.date, tc.operator) for tc in cutoff_refs})
    if len(distinct_cutoff_specs) > 1:
        dates_desc = ", ".join(f"{op or '<='} {d}" for d, op in distinct_cutoff_specs)
        return QueryScopeResolution(
            effective_filter=qf,
            status="clarify",
            reason="ambiguous_as_of",
            message=(
                f"Clarification needed: multiple cutoff constraints were mentioned ({dates_desc}). "
                "Please specify a single --as-of date."
            ),
            mentioned_tickers=tuple(mentioned_tickers),
            mentioned_forms=tuple(mentioned_forms),
            temporal_constraints=tuple(temporal_constraints),
        )
    mentioned_as_of = distinct_cutoff_specs[0][0] if distinct_cutoff_specs else None
    mentioned_as_of_op = distinct_cutoff_specs[0][1] if distinct_cutoff_specs else None
    mentioned_as_of_incl = (mentioned_as_of_op != "<") if mentioned_as_of_op is not None else True

    non_period_spans = [
        tc.source_span
        for tc in temporal_constraints
        if tc.role in {"filing_cutoff", "filing_date_exact", "ambiguous"}
    ]

    # 4. Extract periods including abbreviated quarter lists; fail closed on invalid or ambiguous quarters!
    mentioned_periods, unresolved_periods, invalid_periods = extract_mentioned_periods_detailed(
        query,
        chunks=chunk_list,
        ticker=effective_ticker,
        has_explicit_period_filter=bool(qf.periods),
        excluded_spans=non_period_spans,
        explicit_periods=qf.periods,
    )

    if invalid_periods:
        return QueryScopeResolution(
            effective_filter=qf,
            status="refused",
            reason="invalid_filter",
            message=f"Refused: invalid fiscal period token(s) in query: {', '.join(invalid_periods)}.",
            mentioned_tickers=tuple(mentioned_tickers),
            mentioned_periods=tuple(mentioned_periods),
            mentioned_forms=tuple(mentioned_forms),
            mentioned_as_of=mentioned_as_of,
            temporal_constraints=tuple(temporal_constraints),
            unresolved_periods=tuple(invalid_periods),
        )

    compare_intent = bool(_COMPARE_HINT_RE.search(query)) or len(qf.periods) >= 2 or len(mentioned_periods) >= 2

    # 5. If an ambiguous/unresolved temporal reference exists, clarify BEFORE retrieval!
    if ambiguous_date_refs and not qf.as_of:
        amb = ambiguous_date_refs[0]
        if amb.ambiguity_state == "ambiguous_date_role":
            reason_code = "ambiguous_date_role"
            msg = (
                f"Clarification needed: the date {amb.date} matches a {effective_ticker or 'filing'} period end date. "
                "Please specify whether this is a filing-availability cutoff (--as-of) or a balance-sheet period (--period)."
            )
        elif amb.ambiguity_state == "ambiguous_date_format":
            reason_code = "ambiguous_date_format"
            msg = (
                f"Clarification needed: numeric date {amb.date!r} is ambiguous between MM/DD/YYYY and DD/MM/YYYY. "
                "Please specify an unambiguous ISO date (YYYY-MM-DD) or month name."
            )
        else:
            reason_code = "ambiguous_temporal_constraint"
            msg = (
                f"Clarification needed: temporal expression {amb.raw_text!r} could not be resolved to an exact "
                "filing-date cutoff operator (<=, <, or ==). Please specify an explicit --as-of date."
            )
        return QueryScopeResolution(
            effective_filter=QueryFilter(
                ticker=effective_ticker,
                form=qf.form or (mentioned_forms[0] if len(mentioned_forms) == 1 else None),
                period=qf.period,
                periods=qf.periods,
                as_of=qf.as_of,
                as_of_inclusive=qf.as_of_inclusive,
                as_of_operator=qf.as_of_operator,
            ).normalized(),
            status="clarify",
            reason=reason_code,
            message=msg,
            mentioned_tickers=tuple(mentioned_tickers),
            mentioned_periods=tuple(mentioned_periods),
            mentioned_forms=tuple(mentioned_forms),
            mentioned_as_of=mentioned_as_of,
            temporal_constraints=tuple(temporal_constraints),
            unresolved_periods=tuple(unresolved_periods),
        )

    # 5b. Unresolved abbreviated fiscal quarters (e.g. "Compare Q2 and Q3" with no FY, or "FY2025-Q2, FY2026-Q3, Q4" with multiple FYs)
    if unresolved_periods and not qf.periods:
        return QueryScopeResolution(
            effective_filter=QueryFilter(
                ticker=effective_ticker,
                form=qf.form or (mentioned_forms[0] if len(mentioned_forms) == 1 else None),
                period=None,
                periods=tuple(mentioned_periods),
                as_of=qf.as_of or mentioned_as_of,
                as_of_inclusive=qf.as_of_inclusive if qf.as_of else mentioned_as_of_incl,
                as_of_operator=qf.as_of_operator if qf.as_of else mentioned_as_of_op,
            ).normalized(),
            status="clarify",
            reason="ambiguous_period",
            message=(
                f"Clarification needed: abbreviated fiscal quarter(s) ({', '.join(unresolved_periods)}) "
                "could not be unambiguously bound to a single fiscal year. Please specify full fiscal periods (e.g. FY2026-Q3)."
            ),
            mentioned_tickers=tuple(mentioned_tickers),
            mentioned_periods=tuple(mentioned_periods),
            mentioned_forms=tuple(mentioned_forms),
            mentioned_as_of=mentioned_as_of,
            temporal_constraints=tuple(temporal_constraints),
            unresolved_periods=tuple(unresolved_periods),
        )

    # 6. Explicit-vs-query form / as_of / period conflict checks.
    if qf.form and mentioned_forms and qf.form not in mentioned_forms:
        return QueryScopeResolution(
            effective_filter=qf,
            status="refused",
            reason="conflicting_filter",
            message=(
                f"Refused: explicit form filter ({qf.form}) conflicts with form "
                f"mentioned in the question ({', '.join(mentioned_forms)})."
            ),
            mentioned_tickers=tuple(mentioned_tickers),
            mentioned_periods=tuple(mentioned_periods),
            mentioned_forms=tuple(mentioned_forms),
            mentioned_as_of=mentioned_as_of,
            temporal_constraints=tuple(temporal_constraints),
        )

    if qf.as_of and mentioned_as_of:
        if qf.as_of != mentioned_as_of or (mentioned_as_of_op and qf.as_of_operator and qf.as_of_operator != mentioned_as_of_op):
            return QueryScopeResolution(
                effective_filter=qf,
                status="refused",
                reason="conflicting_filter",
                message=(
                    f"Refused: explicit as_of filter ({qf.as_of_operator} {qf.as_of}) conflicts with temporal "
                    f"constraint mentioned in the question ({mentioned_as_of_op} {mentioned_as_of})."
                ),
                mentioned_tickers=tuple(mentioned_tickers),
                mentioned_periods=tuple(mentioned_periods),
                mentioned_forms=tuple(mentioned_forms),
                mentioned_as_of=mentioned_as_of,
                temporal_constraints=tuple(temporal_constraints),
            )

    if _periods_conflict(qf.periods, mentioned_periods, compare_intent=compare_intent):
        return QueryScopeResolution(
            effective_filter=qf,
            status="refused",
            reason="conflicting_filter",
            message=(
                f"Refused: explicit period filter ({', '.join(qf.periods)}) conflicts with fiscal period "
                f"mentioned in the question ({', '.join(mentioned_periods)})."
            ),
            mentioned_tickers=tuple(mentioned_tickers),
            mentioned_periods=tuple(mentioned_periods),
            mentioned_forms=tuple(mentioned_forms),
            mentioned_as_of=mentioned_as_of,
            temporal_constraints=tuple(temporal_constraints),
        )

    # 7. Propagate resolved constraints into a single hard effective_filter.
    effective_form = qf.form or (mentioned_forms[0] if len(mentioned_forms) == 1 else None)
    effective_as_of = qf.as_of or mentioned_as_of
    if qf.as_of:
        effective_as_of_op = qf.as_of_operator
        effective_as_of_incl = qf.as_of_inclusive
    elif mentioned_as_of:
        effective_as_of_op = mentioned_as_of_op
        effective_as_of_incl = mentioned_as_of_incl
    else:
        effective_as_of_op = None
        effective_as_of_incl = True

    if effective_as_of:
        parse_iso_date(effective_as_of, "as_of")

    if qf.periods:
        effective_periods = _dedupe_periods(qf.periods)
    elif mentioned_periods:
        effective_periods = _dedupe_periods(mentioned_periods)
    else:
        effective_periods = ()

    effective_filter = QueryFilter(
        ticker=effective_ticker,
        form=effective_form,
        period=effective_periods[0] if len(effective_periods) == 1 else None,
        periods=effective_periods,
        as_of=effective_as_of,
        as_of_inclusive=effective_as_of_incl,
        as_of_operator=effective_as_of_op,
    ).normalized()

    # 8. Out-of-corpus company/ticker must NEVER fall back to another company.
    if effective_ticker and effective_ticker not in available_tickers:
        return QueryScopeResolution(
            effective_filter=effective_filter,
            status="refused",
            reason="no_matching_documents",
            message=(
                f"Refused: company/ticker '{effective_ticker}' is not present in the frozen corpus "
                f"(available: {', '.join(available_tickers)})."
            ),
            mentioned_tickers=tuple(mentioned_tickers),
            mentioned_periods=tuple(mentioned_periods),
            mentioned_forms=tuple(mentioned_forms),
            mentioned_as_of=mentioned_as_of,
            temporal_constraints=tuple(temporal_constraints),
        )

    # 9. Never silently truncate 3+ requested periods to 2!
    if len(effective_filter.periods) > 2:
        eligible_periods = {
            c.fiscal_period.upper()
            for c in chunk_list
            if (not effective_ticker or c.ticker.upper() == effective_ticker)
            and (not effective_form or c.form.upper() == effective_form)
            and (
                not effective_as_of
                or filing_date_satisfies_constraint(
                    c.filing_date,
                    effective_as_of,
                    operator=effective_filter.as_of_operator,
                    inclusive=effective_filter.as_of_inclusive,
                )
            )
        }
        missing_periods = [p for p in effective_filter.periods if p.upper() not in eligible_periods]
        missing_note = f" (missing from eligible filings: {', '.join(missing_periods)})" if missing_periods else ""
        return QueryScopeResolution(
            effective_filter=effective_filter,
            status="clarify",
            reason="unsupported_multi_period_comparison",
            message=(
                f"Clarification needed: verified comparisons currently support exactly two fiscal periods, "
                f"but {len(effective_filter.periods)} periods were requested ({', '.join(effective_filter.periods)})"
                f"{missing_note}. Please specify which two periods to compare."
            ),
            mentioned_tickers=tuple(mentioned_tickers),
            mentioned_periods=tuple(mentioned_periods),
            mentioned_forms=tuple(mentioned_forms),
            mentioned_as_of=mentioned_as_of,
            temporal_constraints=tuple(temporal_constraints),
        )

    # 10. Check period ambiguity when ticker is valid and no period is specified.
    if effective_ticker and not effective_filter.periods:
        eligible_for_scope = [
            c
            for c in chunk_list
            if c.ticker.upper() == effective_ticker
            and (not effective_filter.form or c.form.upper() == effective_filter.form)
            and (
                not effective_as_of
                or filing_date_satisfies_constraint(
                    c.filing_date,
                    effective_as_of,
                    operator=effective_filter.as_of_operator,
                    inclusive=effective_filter.as_of_inclusive,
                )
            )
        ]
        distinct_periods = sorted({c.fiscal_period for c in eligible_for_scope})
        if len(distinct_periods) > 1 and not compare_intent:
            if _LATEST_HINT_RE.search(query):
                latest_chunk = max(
                    eligible_for_scope,
                    key=lambda c: (c.filing_date, c.period_end, c.fiscal_period),
                )
                effective_filter = QueryFilter(
                    ticker=effective_ticker,
                    form=effective_form,
                    period=latest_chunk.fiscal_period,
                    periods=(latest_chunk.fiscal_period,),
                    as_of=effective_as_of,
                    as_of_inclusive=effective_filter.as_of_inclusive,
                    as_of_operator=effective_filter.as_of_operator,
                ).normalized()
            else:
                form_label = f" {effective_filter.form}" if effective_filter.form else ""
                return QueryScopeResolution(
                    effective_filter=effective_filter,
                    status="clarify",
                    reason="ambiguous_period",
                    message=(
                        f"Clarification needed: {effective_ticker}{form_label} has multiple eligible filings in the corpus "
                        f"({', '.join(distinct_periods)}). Please specify a fiscal period via --period."
                    ),
                    mentioned_tickers=tuple(mentioned_tickers),
                    mentioned_periods=tuple(mentioned_periods),
                    mentioned_forms=tuple(mentioned_forms),
                    mentioned_as_of=mentioned_as_of,
                    temporal_constraints=tuple(temporal_constraints),
                )

    return QueryScopeResolution(
        effective_filter=effective_filter,
        status=None,
        reason=None,
        message=None,
        mentioned_tickers=tuple(mentioned_tickers),
        mentioned_periods=tuple(mentioned_periods),
        mentioned_forms=tuple(mentioned_forms),
        mentioned_as_of=mentioned_as_of,
        temporal_constraints=tuple(temporal_constraints),
    )


def detect_scope_ambiguity(
    query: str,
    query_filter: QueryFilter,
    chunks: Iterable[Chunk],
) -> tuple[str | None, str | None]:
    """Return (reason_code, message) when scope is ambiguous or invalid."""
    res = resolve_query_scope(query, query_filter, chunks)
    if res.status == "clarify":
        return res.reason, res.message
    return None, None
