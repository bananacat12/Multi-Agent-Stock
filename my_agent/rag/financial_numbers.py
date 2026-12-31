"""Strict financial numeric tokenization, exact Decimal parsing, certainty/currency classification, and range detection."""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
import re


SCALE_MAP: dict[str, str] = {
    "t": "trillion",
    "trillion": "trillion",
    "b": "billion",
    "bn": "billion",
    "billion": "billion",
    "tỷ": "billion",
    "m": "million",
    "mn": "million",
    "million": "million",
    "triệu": "million",
    "k": "thousand",
    "thousand": "thousand",
    "nghìn": "thousand",
}

SCALE_MULTIPLIERS: dict[str, Decimal] = {
    "unit": Decimal("1"),
    "thousand": Decimal("1000"),
    "million": Decimal("1000000"),
    "billion": Decimal("1000000000"),
    "trillion": Decimal("1000000000000"),
    "percent": Decimal("1"),
    "bps": Decimal("1"),
}

SUPPORTED_ARITHMETIC_CURRENCIES: frozenset[str] = frozenset({"USD", "EUR", "GBP"})

CURRENCY_SYMBOL_MAP: dict[str, str] = {
    "$": "USD",
    "us$": "USD",
    "usd": "USD",
    "c$": "CAD",
    "ca$": "CAD",
    "cad": "CAD",
    "a$": "AUD",
    "au$": "AUD",
    "aud": "AUD",
    "nz$": "NZD",
    "nzd": "NZD",
    "hk$": "HKD",
    "hkd": "HKD",
    "s$": "SGD",
    "sgd": "SGD",
    "€": "EUR",
    "eur": "EUR",
    "£": "GBP",
    "gbp": "GBP",
    "¥": "JPY",
    "jp¥": "JPY",
    "jpy": "JPY",
    "cn¥": "CNY",
    "cny": "CNY",
    "rmb": "CNY",
    "chf": "CHF",
}

# Strict full-token validation rules (NO partial matching allowed!).
_VALID_UNGROUPED_RE = re.compile(r"^\d+(?:\.\d+)?$")
_VALID_GROUPED_RE = re.compile(r"^\d{1,3}(?:,\d{3})+(?:\.\d+)?$")

# Maximal contiguous numeric-like token.
_MAXIMAL_NUM_TOKEN = r"\d+(?:[,.]+(?=[0-9,.])[0-9]*)*"

# Currency prefixes ordered longest-first; bare "$" requires NOT preceded by any ASCII letter so "C$"/"A$"/"X$" NEVER strip to USD!
_CURR_PREFIX_GROUP = (
    r"(?:"
    r"(?<![A-Za-z])(?:US\$|CA\$|C\$|AU\$|A\$|NZ\$|HK\$|S\$|JP¥|CN¥|\$|€|£|¥)"
    r"|\b(?:USD|CAD|AUD|EUR|GBP|JPY|NZD|HKD|SGD|CHF|CNY|RMB)\b\s+"
    r")"
)

# Catch unrecognized letter-prefixed dollar expressions like "X$10 million" so they fail closed as malformed/ambiguous.
_UNKNOWN_DOLLAR_PREFIX_RE = re.compile(
    rf"(?<![A-Za-z0-9])(?P<prefix>[A-Za-z]{{1,4}})\$\s*(?P<num>{_MAXIMAL_NUM_TOKEN})"
    r"(?:\s*(?:trillion|billion|million|thousand|bn|mn|b|m|k|t)\b)?",
    re.IGNORECASE,
)
_KNOWN_DOLLAR_PREFIXES = {"us", "c", "ca", "a", "au", "nz", "hk", "s"}

# Currency symbol or code prefix: "$1000 million", "($1000 million)", "-$1250.75 million",
# "USD 30 billion", "US$ 10 million", "C$29.3 billion", "A$10 million", "JPY 100 billion".
_CURRENCY_PREFIX_RE = re.compile(
    r"(?P<open_paren>\(\s*)?"
    r"(?P<pre_sign>[+\-\u2212\u2013]\s*)?"
    rf"(?P<curr>{_CURR_PREFIX_GROUP})"
    r"(?P<post_curr_paren>\(\s*)?"
    r"(?P<post_sign>[+\-\u2212\u2013]\s*)?"
    r"\s*(?<![0-9.,])"
    rf"(?P<num>{_MAXIMAL_NUM_TOKEN})"
    r"(?![0-9])"
    r"(?P<close_after_num>\s*\))?"
    r"(?:(?:\s*(?P<scale>trillion|billion|million|thousand|bn|mn|b|m|k|t)\b)|(?:\s+(?P<vi_scale>tỷ|triệu|nghìn)\b))?"
    r"(?P<per_share>\s*per\s+share\b)?"
    r"(?P<close_end>\s*\))?",
    re.IGNORECASE,
)

# Currency code suffix: "30 billion USD", "272 million USD", "30 tỷ USD", "100 million CAD", "(10 million) USD".
_CURRENCY_SUFFIX_RE = re.compile(
    r"(?<![A-Za-z0-9$€£¥.,])"
    r"(?P<open_paren>\(\s*)?"
    r"(?P<pre_sign>[+\-\u2212\u2013]\s*)?"
    rf"(?P<num>{_MAXIMAL_NUM_TOKEN})"
    r"(?![0-9])"
    r"(?:(?:\s*(?P<scale>trillion|billion|million|thousand|bn|mn)\b)|(?:\s+(?P<vi_scale>tỷ|triệu|nghìn)\b))?"
    r"\s+(?P<curr>USD|CAD|AUD|EUR|GBP|JPY|NZD|HKD|SGD|CHF|CNY|RMB)\b"
    r"(?P<per_share>\s*per\s+share\b)?"
    r"(?P<close_end>\s*\))?",
    re.IGNORECASE,
)

# Percentage quantities: "5%", "-5%", "(5%)", "+/-5%", "75.0 percent", "10 percentage points".
_PERCENT_QTY_RE = re.compile(
    r"(?<![A-Za-z0-9$€£¥.,])"
    r"(?P<open_paren>\(\s*)?"
    r"(?P<sign>[+\-\u2212\u2013]\s*)?"
    rf"(?P<num>{_MAXIMAL_NUM_TOKEN})"
    r"(?![0-9])"
    r"\s*(?P<uword>percentage\s+points?\b|pp\b|%|percent\b)"
    r"(?P<close_end>\s*\))?",
    re.IGNORECASE,
)

# Basis points quantities: "50 bps", "-25 basis points".
_BPS_QTY_RE = re.compile(
    r"(?<![A-Za-z0-9$€£¥.,])"
    r"(?P<open_paren>\(\s*)?"
    r"(?P<sign>[+\-\u2212\u2013]\s*)?"
    rf"(?P<num>{_MAXIMAL_NUM_TOKEN})"
    r"(?![0-9])"
    r"\s*(?:bps|basis\s+points?)\b"
    r"(?P<close_end>\s*\))?",
    re.IGNORECASE,
)

# Uncertainty markers: "+/-5%", "±5%", "plus or minus 5%".
_PLUS_MINUS_BEFORE_RE = re.compile(r"(?:\+/-|\+\s*/\s*-|±|plus\s+or\s+minus)\s*$", re.IGNORECASE)

# Bound & approximation markers immediately preceding a quantity.
_UPPER_BOUND_BEFORE_RE = re.compile(
    r"\b(?:up\s+to|at\s+most|no\s+more\s+than|not\s+more\s+than|not\s+exceeding|"
    r"less\s+than|fewer\s+than|under|below|maximum\s+of)\s+(?:approximately\s+|about\s+)?$",
    re.IGNORECASE,
)
_LOWER_BOUND_BEFORE_RE = re.compile(
    r"\b(?:at\s+least|more\s+than|greater\s+than|over|above|exceeding|in\s+excess\s+of|"
    r"no\s+less\s+than|not\s+less\s+than|minimum\s+of)\s+(?:approximately\s+|about\s+)?$",
    re.IGNORECASE,
)
_APPROX_BEFORE_RE = re.compile(
    r"\b(?:approximately|approx\.?|about|roughly|nearly|around|circa|estimated\s+at|khoảng)\s+$",
    re.IGNORECASE,
)

# Reusable operand fragment for range spans (supports sign before OR after currency symbol, e.g. $-1 million, -$1 million, ($1 million)).
_RANGE_CURR_OPT = r"(?:(?:US\$|CA\$|C\$|AU\$|A\$|NZ\$|HK\$|S\$|JP¥|CN¥|\$|€|£|¥|(?:USD|CAD|AUD|EUR|GBP|JPY)\s+)\s*)"
_RANGE_SCALE_OPT = r"(?:\s*(?:(?:trillion|billion|million|thousand|bn|mn|b|m|k|t|percent|percentage\s+points?|bps)\b|%))"
_RANGE_NUM_TERM = rf"(?:[+\-\u2212(]?\s*{_RANGE_CURR_OPT}?[+\-\u2212]?\s*\d[\d,.]*{_RANGE_SCALE_OPT}?\s*\)?)"

# Full uncertain range expressions (both bounds must be flagged certainty_kind="interval", is_ambiguous=True!).
_BETWEEN_RANGE_SPAN_RE = re.compile(
    rf"\bbetween\s+{_RANGE_NUM_TERM}\s+and\s+{_RANGE_NUM_TERM}",
    re.IGNORECASE,
)
_RANGING_FROM_TO_SPAN_RE = re.compile(
    rf"\b(?:rang(?:e|ing|ed)\s+(?:from|of)|estimated\s+(?:at|between)|approximately\s+between)\s+"
    rf"{_RANGE_NUM_TERM}\s+(?:to|and|[\-\u2013\u2014])\s+{_RANGE_NUM_TERM}",
    re.IGNORECASE,
)
# Hyphen/en-dash/em-dash ranges:
#   "5-10%", "5–10%", "5%-10%", "$10-15 million", "$10–15 million", "$10-$15 million", "$10 million - $15 million"
_HYPHEN_RANGE_SPAN_RE = re.compile(
    r"(?<![A-Za-z0-9])"
    r"(?:"
    rf"(?:{_RANGE_CURR_OPT}\s*[+\-\u2212]?\d[\d,.]*{_RANGE_SCALE_OPT}?\s*[\-\u2013\u2014]\s*{_RANGE_CURR_OPT}?\d[\d,.]*{_RANGE_SCALE_OPT}?)"
    r"|"
    r"(?:[+\-\u2212]?\d[\d,.]*(?:\s*(?:%|percent|bps))?\s*[\-\u2013\u2014]\s*\d[\d,.]*\s*(?:%|percent|bps))"
    r")",
    re.IGNORECASE,
)
# Bare "X to Y%" or "$X to $Y million" or "$X million to $Y million" (interval, UNLESS preceded by "from" as in "raised from $0.26 to $0.27" or "from $119 billion to $279 billion").
_TO_RANGE_SPAN_RE = re.compile(
    r"(?<![A-Za-z0-9])"
    r"(?:"
    rf"(?:{_RANGE_CURR_OPT}\s*[+\-\u2212]?\d[\d,.]*{_RANGE_SCALE_OPT}?\s+to\s+{_RANGE_CURR_OPT}?\d[\d,.]*{_RANGE_SCALE_OPT}?)"
    r"|"
    r"(?:[+\-\u2212]?\d[\d,.]*(?:\s*(?:%|percent|bps))?\s+to\s+\d[\d,.]*\s*(?:%|percent|bps))"
    r")",
    re.IGNORECASE,
)

# Value introducers for accounting parentheses & en-dash disambiguation.
_PERCENT_PAREN_INTRODUCER_RE = re.compile(
    r"(?:^|[:;,=]\s*|\b(?:was|were|is|are|be|been|of|to|at|equals?|equaled|equalled|amounted\s+to|"
    r"stood\s+at|came\s+in\s+at|reported|recorded|posted|totaled|reached|generated|incurred|"
    r"approximately|about|nearly|roughly|margin|rate|flow|income|loss|revenue|cash)\s+)$",
    re.IGNORECASE,
)
_PREV_QUANTITY_RE = re.compile(
    r"(?:(?:US\$|CA\$|C\$|AU\$|A\$|\$|€|£|¥)\s*\d[\d,.]*(?:\s*(?:trillion|billion|million|thousand|bn|mn|b|m|k))?|"
    r"\d[\d,.]*\s*(?:%|percent|bps|trillion|billion|million|thousand|bn|mn|USD|CAD|AUD|EUR|GBP|JPY))\s*$",
    re.IGNORECASE,
)

# Linguistic direction / polarity cues around a quantity.
_LINGUISTIC_DECREASE_BEFORE_RE = re.compile(
    r"\b(?:decreased|declined|fell|dropped|reduced|down|lower|shrank|contracted|contracting|"
    r"decrease\s+of|decline\s+of|drop\s+of|reduction\s+of|fall\s+of)\s+(?:by\s+)?(?:approximately\s+|about\s+|nearly\s+)?$",
    re.IGNORECASE,
)
_LINGUISTIC_INCREASE_BEFORE_RE = re.compile(
    r"\b(?:increased|grew|rose|raised|up|higher|expanded|gained|improved|"
    r"increase\s+of|growth\s+of|rise\s+of|gain\s+of)\s+(?:by\s+)?(?:approximately\s+|about\s+|nearly\s+)?$",
    re.IGNORECASE,
)
_LINGUISTIC_LOSS_BEFORE_RE = re.compile(
    r"\b(?:(?:a\s+|an\s+)?(?:net\s+|operating\s+|pre-?tax\s+|after-?tax\s+|realized\s+|unrealized\s+)?(?:loss|losses|deficit|outflow|outflows|shortfall|negative\s+cash\s+flow)\s+(?:of|was|were|equaled|totaled|reached)?\s*|"
    r"negative\s+)$",
    re.IGNORECASE,
)
_LINGUISTIC_GAIN_BEFORE_RE = re.compile(
    r"\b(?:(?:a\s+|an\s+)?(?:net\s+|operating\s+|realized\s+|unrealized\s+)?(?:gain|gains|profit|profits|inflow|inflows|surplus)\s+(?:of|was|were|equaled|totaled|reached)?\s*)$",
    re.IGNORECASE,
)
_LINGUISTIC_LOSS_AFTER_RE = re.compile(
    r"^\s*(?:(?:of|in|as|from)\s+)?(?:a\s+|an\s+)?(?:net\s+|operating\s+|pre-?tax\s+|after-?tax\s+|realized\s+|unrealized\s+)?(?:loss|losses|net\s+loss|net\s+losses|deficit|outflow|outflows)\b",
    re.IGNORECASE,
)
_LINGUISTIC_GAIN_AFTER_RE = re.compile(
    r"^\s*(?:(?:of|in|as|from)\s+)?(?:a\s+|an\s+)?(?:net\s+|operating\s+|pre-?tax\s+|after-?tax\s+|realized\s+|unrealized\s+)?(?:gain|gains|net\s+gain|net\s+gains|profit|profits|inflow|inflows)\b",
    re.IGNORECASE,
)
# Distinguish "increased to 75.0%" / "increased $46.8 billion to $182.9 billion" (level!) vs "fell by $10 million" (change!).
_LEVEL_TO_BEFORE_RE = re.compile(r"\bto\s+(?:approximately\s+|about\s+|nearly\s+)?$", re.IGNORECASE)
_TRANSITION_FROM_BEFORE_RE = re.compile(
    r"\b(?:increased|decreased|grew|rose|raised|reduced|fell|declined|dropped|expanded|improved|changed|moved|went|from)\s+$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ParsedQuantity:
    raw_text: str
    raw_number: str
    magnitude: Decimal
    signed_value: Decimal
    canonical_value: Decimal
    numeric_sign: str  # "unsigned" | "explicit_positive" | "negative" | "accounting_negative"
    linguistic_direction: str | None  # "increase" | "decrease" | "loss" | "gain" | None
    currency: str | None  # "USD" | "CAD" | "AUD" | "EUR" | "GBP" | "JPY" | ... | None
    unit: str  # currency code | "PERCENT" | "BPS"
    scale: str  # "unit" | "thousand" | "million" | "billion" | "trillion" | "percent" | "bps"
    unit_key: str  # e.g. "USD_million", "USD_usd", "USD_per_share", "PERCENT", "BPS", "CAD_billion"
    denominator: str | None  # None | "per_share" | "ratio" | "growth_rate" | "bps" | "percentage_points"
    start: int
    end: int
    is_ambiguous: bool = False
    verification_state: str = "verified"
    certainty_kind: str = "exact_scalar"  # "exact_scalar" | "interval" | "lower_bound" | "upper_bound" | "approximate" | "uncertain"
    value_kind_hint: str | None = None  # "level" | "absolute_change" | "relative_change" | "percentage_point_change" | None


@dataclass(frozen=True)
class MalformedNumericToken:
    raw_text: str
    raw_number: str
    reason: str
    start: int
    end: int


def normalize_decimal_zero(val: Decimal) -> Decimal:
    """Normalize -0 / -0.00 to positive Decimal('0') while preserving exact non-zero values."""
    if val == 0:
        return Decimal("0")
    return val


def format_exact_decimal(val: Decimal, *, signed: bool = False) -> str:
    """Format a Decimal with full precision and NO scientific notation or float rounding.

    Examples:
      Decimal('1234567')  -> '1234567'
      Decimal('12345.67') -> '12345.67'
      Decimal('0.000001') -> '0.000001'
      Decimal('11.0')     -> '11'
      Decimal('-0.00')    -> '0' (or '+0' when signed=True)
    """
    d = normalize_decimal_zero(val)
    if d == 0:
        s = "0"
    else:
        s = format(d.normalize(), "f")
        if "." in s:
            s = s.rstrip("0").rstrip(".")
    if signed and not s.startswith("-"):
        return f"+{s}"
    return s


def round_decimal_financial(val: Decimal, places: int = 4) -> Decimal:
    """Deterministic financial rounding using ROUND_HALF_UP (for derived ratios only)."""
    quant = Decimal("1").scaleb(-places)
    return normalize_decimal_zero(val.quantize(quant, rounding=ROUND_HALF_UP))


def decimal_to_float(val: Decimal) -> float:
    """Serialize Decimal cleanly to JSON-compatible float with -0.0 normalized to 0.0."""
    f = float(normalize_decimal_zero(val))
    return 0.0 if f == 0.0 else f


def validate_and_parse_numeric_token(raw_num: str) -> tuple[Decimal | None, str | None]:
    """Validate grouping and decimal syntax of a complete numeric token; return (Decimal, error)."""
    if not raw_num or raw_num != raw_num.strip():
        return None, "empty_or_padded_numeric_token"

    if "," in raw_num:
        if not _VALID_GROUPED_RE.fullmatch(raw_num):
            return None, "malformed_thousands_grouping"
        cleaned = raw_num.replace(",", "")
    else:
        if not _VALID_UNGROUPED_RE.fullmatch(raw_num):
            return None, "malformed_decimal_syntax"
        cleaned = raw_num

    try:
        parsed = Decimal(cleaned)
    except InvalidOperation:
        return None, "invalid_decimal"
    if not parsed.is_finite():
        return None, "non_finite_decimal"
    return normalize_decimal_zero(parsed), None


def _find_uncertain_range_spans(text: str) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    for pat in (_BETWEEN_RANGE_SPAN_RE, _RANGING_FROM_TO_SPAN_RE, _HYPHEN_RANGE_SPAN_RE, _TO_RANGE_SPAN_RE):
        for m in pat.finditer(text):
            prefix = text[max(0, m.start() - 25) : m.start()]
            # "from $0.26 to $0.27" or "from $119 billion last quarter to $279 billion" is a state transition, NOT a range!
            if pat in {_HYPHEN_RANGE_SPAN_RE, _TO_RANGE_SPAN_RE} and re.search(r"\bfrom\s+$", prefix, re.IGNORECASE):
                continue
            # "increased $46.8 billion to $182.9 billion" or "increased 84% to $678 billion" is a change-to-level statement, NOT a range!
            if pat is _TO_RANGE_SPAN_RE and re.search(
                r"\b(?:increased|decreased|grew|rose|raised|reduced|fell|declined|dropped|expanded|improved)\s+(?:by\s+)?$",
                prefix,
                re.IGNORECASE,
            ):
                continue
            # Guard against hyphenated fiscal codes like "FY2026-10%"
            if pat is _HYPHEN_RANGE_SPAN_RE and m.start() > 0 and text[m.start() - 1].isalpha():
                continue
            spans.append((m.start(), m.end()))
    return spans


def _inside_any_span(start: int, end: int, spans: list[tuple[int, int]]) -> bool:
    return any(not (end <= s or start >= e) for s, e in spans)


def _normalize_scale(scale_raw: str | None, vi_scale_raw: str | None) -> str:
    raw = (scale_raw or vi_scale_raw or "").strip().lower()
    return SCALE_MAP.get(raw, "unit")


def _detect_linguistic_direction(prefix: str, suffix: str) -> tuple[str | None, str | None]:
    """Return (linguistic_direction, value_kind_hint) without conflating levels with changes."""
    # "increased to 75.0%" or "decreased to $57.0 billion" specifies a LEVEL!
    if _LEVEL_TO_BEFORE_RE.search(prefix):
        if _LINGUISTIC_LOSS_AFTER_RE.search(suffix):
            return "loss", "level"
        if _LINGUISTIC_GAIN_AFTER_RE.search(suffix):
            return "gain", "level"
        return None, "level"

    # Loss / gain nouns apply to currency levels ("a loss of $10 million", "$272 million in net losses").
    if _LINGUISTIC_LOSS_BEFORE_RE.search(prefix) or _LINGUISTIC_LOSS_AFTER_RE.search(suffix):
        return "loss", "level"
    if _LINGUISTIC_GAIN_BEFORE_RE.search(prefix) or _LINGUISTIC_GAIN_AFTER_RE.search(suffix):
        return "gain", "level"

    # Directional change verbs ("fell by $10 million", "increased by $14.8 billion", "increased $46.8 billion to $182.9 billion").
    if _LINGUISTIC_DECREASE_BEFORE_RE.search(prefix):
        return "decrease", "change"
    if _LINGUISTIC_INCREASE_BEFORE_RE.search(prefix):
        return "increase", "change"

    return None, None


def _has_unmatched_open_paren(text: str, open_pos: int, match_end: int) -> bool:
    """Return True if an opening '(' immediately before a quantity has NO matching ')' in the clause/sentence."""
    tail = text[match_end:]
    # Stop at sentence-ending punctuation outside numbers
    sent_tail = re.split(r"[;!?]|\.(?:\s|$)", tail, maxsplit=1)[0]
    return ")" not in sent_tail


def _resolve_sign_and_state(
    *,
    text: str,
    match_start: int,
    match_end: int,
    raw_sign: str | None,
    has_open_paren: bool,
    has_close_paren: bool,
    is_currency: bool,
    currency: str | None,
    double_sign: bool,
    range_spans: list[tuple[int, int]],
) -> tuple[Decimal, str, str | None, bool, str, str, str | None]:
    """Resolve (sign_multiplier, numeric_sign, linguistic_direction, is_ambiguous, verification_state, certainty_kind, value_kind_hint)."""
    prefix = text[:match_start]
    suffix = text[match_end:]
    prefix_near = prefix[max(0, len(prefix) - 70) :]
    suffix_near = suffix[:55]

    sign_char = (raw_sign or "").strip()

    # 1. Explicit uncertainty (+/-, + / -, ±, plus or minus)
    if _PLUS_MINUS_BEFORE_RE.search(prefix_near) or (
        sign_char in {"-", "\u2212"} and re.search(r"\+\s*/\s*$", prefix_near)
    ):
        return Decimal("1"), "unsigned", None, True, "ambiguous_uncertainty", "uncertain", None

    # 2. Conflicting double signs (e.g. "-$-10 million")
    if double_sign:
        return Decimal("1"), "unsigned", None, True, "ambiguous_double_sign", "uncertain", None

    # 3. Inside an uncertain numeric range ("5-10%", "5 to 10%", "between -5% and -2%", "$10-15 million")
    in_range = _inside_any_span(match_start, match_end, range_spans)
    if in_range:
        # Never turn a range separator hyphen ("5-10%", "$10-15 million") into a negative sign!
        # Preserve negative sign ONLY when preceded by "between " or "and " or space + "-" (e.g. "between -5% and -2%").
        if sign_char in {"-", "\u2212", "\u2013"} and re.search(r"(?:\bbetween|\band|\bto|\bfrom)\s*$", prefix_near, re.IGNORECASE):
            return Decimal("-1"), "negative", None, True, "ambiguous_range", "interval", None
        return Decimal("1"), "unsigned", None, True, "ambiguous_range", "interval", None

    certainty_kind = "exact_scalar"
    numeric_sign = "unsigned"
    sign_mult = Decimal("1")
    is_ambig = False
    v_state = "verified"

    # 4. Upper bound / lower bound / approximate qualifiers
    if _UPPER_BOUND_BEFORE_RE.search(prefix_near):
        certainty_kind = "upper_bound"
        is_ambig = True
        v_state = "ambiguous_upper_bound"
    elif _LOWER_BOUND_BEFORE_RE.search(prefix_near):
        certainty_kind = "lower_bound"
        is_ambig = True
        v_state = "ambiguous_lower_bound"
    elif _APPROX_BEFORE_RE.search(prefix_near):
        # Approximate values are preserved as extractive facts (e.g. dev_sf_04 "approximately $11.9 billion"),
        # while verified arithmetic comparisons strictly require certainty_kind == "exact_scalar"!
        certainty_kind = "approximate"

    # 5. Guard against hyphen attached directly to alphanumeric token (e.g. "FY2026-10%", "5-10%").
    if sign_char in {"-", "\u2013"}:
        if prefix and not prefix[-1].isspace() and prefix[-1] not in {"(", "[", ":", ",", ";", "$", "€", "£", "¥"}:
            sign_char = ""
        elif sign_char == "\u2013" and not _PERCENT_PAREN_INTRODUCER_RE.search(prefix_near):
            is_ambig = True
            certainty_kind = "interval"
            v_state = "ambiguous_range"

    if sign_char in {"-", "\u2212", "\u2013"}:
        numeric_sign = "negative"
        sign_mult = Decimal("-1")
    elif sign_char == "+":
        numeric_sign = "explicit_positive"
        sign_mult = Decimal("1")
    elif has_open_paren and has_close_paren:
        if _PREV_QUANTITY_RE.search(prefix_near):
            numeric_sign = "unsigned"
            sign_mult = Decimal("1")
        elif is_currency:
            numeric_sign = "accounting_negative"
            sign_mult = Decimal("-1")
        else:
            if _PERCENT_PAREN_INTRODUCER_RE.search(prefix_near) or not prefix.strip():
                numeric_sign = "accounting_negative"
                sign_mult = Decimal("-1")

    ling_dir, val_hint = _detect_linguistic_direction(prefix_near, suffix_near)

    # Combine linguistic direction and numeric sign WITHOUT double-negation,
    # and explicitly flag sign-vs-direction contradictions (e.g. "increased by -$14.8 billion").
    if ling_dir in {"increase", "gain"} and numeric_sign in {"negative", "accounting_negative"}:
        is_ambig = True
        v_state = "sign_direction_contradiction"
    elif ling_dir in {"decrease", "loss"}:
        if numeric_sign in {"negative", "accounting_negative"}:
            sign_mult = Decimal("-1")
        elif numeric_sign == "explicit_positive":
            sign_mult = Decimal("-1")
        else:
            sign_mult = Decimal("-1")

    # Unsupported currency check (parsed with true currency code, marked unverified for arithmetic)
    if is_currency and currency is not None and currency not in SUPPORTED_ARITHMETIC_CURRENCIES:
        if v_state == "verified":
            v_state = f"unsupported_currency:{currency}"

    return sign_mult, numeric_sign, ling_dir, is_ambig, v_state, certainty_kind, val_hint


def scan_financial_quantities(text: str) -> tuple[list[ParsedQuantity], list[MalformedNumericToken]]:
    """Scan text for all financial quantities (currency, percent, bps) using strict full-token parsing.

    Returns (valid_or_ambiguous_quantities, malformed_tokens).
    Malformed tokens and unmatched accounting parentheses are NEVER silently truncated into valid numbers.
    """
    if not text or not text.strip():
        return [], []

    quantities: list[ParsedQuantity] = []
    malformed: list[MalformedNumericToken] = []
    occupied_spans: list[tuple[int, int]] = []
    range_spans = _find_uncertain_range_spans(text)

    def _overlaps_occupied(s: int, e: int) -> bool:
        return any(not (e <= os_ or s >= oe_) for os_, oe_ in occupied_spans)

    def _trailing_garbage(end_idx: int) -> bool:
        if end_idx >= len(text):
            return False
        return text[end_idx].isalnum()

    # 0. Reject unrecognized letter-prefixed dollar symbols (e.g. "X$10 million", "Z$5 billion")
    #    so they NEVER silently drop the prefix and parse as USD!
    for m in _UNKNOWN_DOLLAR_PREFIX_RE.finditer(text):
        pfx = m.group("prefix").lower()
        if pfx not in _KNOWN_DOLLAR_PREFIXES:
            malformed.append(
                MalformedNumericToken(
                    raw_text=m.group(0).strip(),
                    raw_number=m.group("num"),
                    reason=f"unsupported_or_ambiguous_currency:{m.group('prefix')}$",
                    start=m.start(),
                    end=m.end(),
                )
            )
            occupied_spans.append((m.start(), m.end()))

    # 1. Currency-prefix quantities
    for m in _CURRENCY_PREFIX_RE.finditer(text):
        if _overlaps_occupied(m.start(), m.end()):
            continue
        raw_num = m.group("num")
        scale_raw = m.group("scale")
        vi_scale_raw = m.group("vi_scale")
        per_share_grp = m.group("per_share")
        if not scale_raw and not vi_scale_raw and not per_share_grp and not m.group("close_after_num") and not m.group("close_end"):
            if _trailing_garbage(m.end()):
                malformed.append(
                    MalformedNumericToken(
                        raw_text=m.group(0).strip(),
                        raw_number=raw_num,
                        reason="trailing_alphanumeric_attached",
                        start=m.start(),
                        end=m.end(),
                    )
                )
                occupied_spans.append((m.start(), m.end()))
                continue

        has_open = bool(m.group("open_paren") or m.group("post_curr_paren"))
        has_close = bool(m.group("close_after_num") or m.group("close_end"))
        if has_open and not has_close:
            if _has_unmatched_open_paren(text, m.start(), m.end()):
                malformed.append(
                    MalformedNumericToken(
                        raw_text=m.group(0).strip(),
                        raw_number=raw_num,
                        reason="unmatched_accounting_parenthesis",
                        start=m.start(),
                        end=m.end(),
                    )
                )
                occupied_spans.append((m.start(), m.end()))
                continue
            has_open = False
        elif has_close and not has_open:
            # Allow closing ')' that terminates an earlier balanced parenthetical phrase (e.g. "(totaling $10 million)").
            before_text = text[: m.start()]
            if "(" not in before_text or before_text.count("(") <= before_text.count(")"):
                malformed.append(
                    MalformedNumericToken(
                        raw_text=m.group(0).strip(),
                        raw_number=raw_num,
                        reason="unmatched_closing_parenthesis",
                        start=m.start(),
                        end=m.end(),
                    )
                )
                occupied_spans.append((m.start(), m.end()))
                continue
            has_close = False

        mag, err = validate_and_parse_numeric_token(raw_num)
        if err is not None or mag is None:
            malformed.append(
                MalformedNumericToken(
                    raw_text=m.group(0).strip(),
                    raw_number=raw_num,
                    reason=err or "malformed_number",
                    start=m.start(),
                    end=m.end(),
                )
            )
            occupied_spans.append((m.start(), m.end()))
            continue

        curr_raw = m.group("curr").strip().lower()
        currency = CURRENCY_SYMBOL_MAP.get(curr_raw)
        if currency is None:
            malformed.append(
                MalformedNumericToken(
                    raw_text=m.group(0).strip(),
                    raw_number=raw_num,
                    reason=f"unsupported_currency:{curr_raw}",
                    start=m.start(),
                    end=m.end(),
                )
            )
            occupied_spans.append((m.start(), m.end()))
            continue

        pre_sign = (m.group("pre_sign") or "").strip()
        post_sign = (m.group("post_sign") or "").strip()
        double_sign = bool(pre_sign and post_sign)
        raw_sign = pre_sign or post_sign or None

        sign_mult, num_sign, ling_dir, is_ambig, v_state, cert_kind, val_hint = _resolve_sign_and_state(
            text=text,
            match_start=m.start(),
            match_end=m.end(),
            raw_sign=raw_sign,
            has_open_paren=has_open,
            has_close_paren=has_close,
            is_currency=True,
            currency=currency,
            double_sign=double_sign,
            range_spans=range_spans,
        )

        signed_val = normalize_decimal_zero(sign_mult * mag)
        scale = _normalize_scale(scale_raw, vi_scale_raw)
        canonical_val = normalize_decimal_zero(signed_val * SCALE_MULTIPLIERS[scale])

        per_share = bool(per_share_grp) or bool(
            re.search(
                r"^\s*(?:to\s+[+\-\u2212]?\$\s*\d[\d,.]*\s+)?per\s+share\b",
                text[m.end() : m.end() + 35],
                re.IGNORECASE,
            )
        )
        denominator = "per_share" if per_share else None
        if per_share:
            unit_key = f"{currency}_per_share"
        elif scale == "unit":
            unit_key = f"{currency}_usd" if currency == "USD" else f"{currency}_unit"
        else:
            unit_key = f"{currency}_{scale}"

        vk_hint = "absolute_change" if val_hint == "change" else ("level" if val_hint == "level" else None)

        quantities.append(
            ParsedQuantity(
                raw_text=m.group(0).strip(),
                raw_number=raw_num,
                magnitude=mag,
                signed_value=signed_val,
                canonical_value=canonical_val,
                numeric_sign=num_sign,
                linguistic_direction=ling_dir,
                currency=currency,
                unit=currency,
                scale=scale,
                unit_key=unit_key,
                denominator=denominator,
                start=m.start(),
                end=m.end(),
                is_ambiguous=is_ambig,
                verification_state=v_state,
                certainty_kind=cert_kind,
                value_kind_hint=vk_hint,
            )
        )
        occupied_spans.append((m.start(), m.end()))

    # 2. Currency-suffix quantities ("30 billion USD", "272 triệu USD", "100 million CAD")
    for m in _CURRENCY_SUFFIX_RE.finditer(text):
        if _overlaps_occupied(m.start(), m.end()):
            continue
        raw_num = m.group("num")
        has_open = bool(m.group("open_paren"))
        has_close = bool(m.group("close_end"))
        if has_open and not has_close:
            if _has_unmatched_open_paren(text, m.start(), m.end()):
                malformed.append(
                    MalformedNumericToken(
                        raw_text=m.group(0).strip(),
                        raw_number=raw_num,
                        reason="unmatched_accounting_parenthesis",
                        start=m.start(),
                        end=m.end(),
                    )
                )
                occupied_spans.append((m.start(), m.end()))
                continue
            has_open = False
        elif has_close and not has_open:
            before_text = text[: m.start()]
            if "(" not in before_text or before_text.count("(") <= before_text.count(")"):
                malformed.append(
                    MalformedNumericToken(
                        raw_text=m.group(0).strip(),
                        raw_number=raw_num,
                        reason="unmatched_closing_parenthesis",
                        start=m.start(),
                        end=m.end(),
                    )
                )
                occupied_spans.append((m.start(), m.end()))
                continue
            has_close = False

        mag, err = validate_and_parse_numeric_token(raw_num)
        if err is not None or mag is None:
            malformed.append(
                MalformedNumericToken(
                    raw_text=m.group(0).strip(),
                    raw_number=raw_num,
                    reason=err or "malformed_number",
                    start=m.start(),
                    end=m.end(),
                )
            )
            occupied_spans.append((m.start(), m.end()))
            continue

        curr_raw = m.group("curr").strip().lower()
        currency = CURRENCY_SYMBOL_MAP.get(curr_raw)
        if currency is None:
            malformed.append(
                MalformedNumericToken(
                    raw_text=m.group(0).strip(),
                    raw_number=raw_num,
                    reason=f"unsupported_currency:{curr_raw}",
                    start=m.start(),
                    end=m.end(),
                )
            )
            occupied_spans.append((m.start(), m.end()))
            continue

        raw_sign = (m.group("pre_sign") or "").strip() or None
        sign_mult, num_sign, ling_dir, is_ambig, v_state, cert_kind, val_hint = _resolve_sign_and_state(
            text=text,
            match_start=m.start(),
            match_end=m.end(),
            raw_sign=raw_sign,
            has_open_paren=has_open,
            has_close_paren=has_close,
            is_currency=True,
            currency=currency,
            double_sign=False,
            range_spans=range_spans,
        )
        signed_val = normalize_decimal_zero(sign_mult * mag)
        scale = _normalize_scale(m.group("scale"), m.group("vi_scale"))
        canonical_val = normalize_decimal_zero(signed_val * SCALE_MULTIPLIERS[scale])
        per_share = bool(m.group("per_share"))
        denominator = "per_share" if per_share else None
        if per_share:
            unit_key = f"{currency}_per_share"
        elif scale == "unit":
            unit_key = f"{currency}_usd" if currency == "USD" else f"{currency}_unit"
        else:
            unit_key = f"{currency}_{scale}"

        vk_hint = "absolute_change" if val_hint == "change" else ("level" if val_hint == "level" else None)

        quantities.append(
            ParsedQuantity(
                raw_text=m.group(0).strip(),
                raw_number=raw_num,
                magnitude=mag,
                signed_value=signed_val,
                canonical_value=canonical_val,
                numeric_sign=num_sign,
                linguistic_direction=ling_dir,
                currency=currency,
                unit=currency,
                scale=scale,
                unit_key=unit_key,
                denominator=denominator,
                start=m.start(),
                end=m.end(),
                is_ambiguous=is_ambig,
                verification_state=v_state,
                certainty_kind=cert_kind,
                value_kind_hint=vk_hint,
            )
        )
        occupied_spans.append((m.start(), m.end()))

    # 3. Percentages & percentage points ("75.0%", "-5%", "(5%)", "+/-5%", "10 percentage points")
    for m in _PERCENT_QTY_RE.finditer(text):
        if _overlaps_occupied(m.start(), m.end()):
            continue
        if m.end() < len(text) and text[m.end()].isalnum():
            continue
        raw_num = m.group("num")
        has_open = bool(m.group("open_paren"))
        has_close = bool(m.group("close_end"))
        if has_open and not has_close:
            if _has_unmatched_open_paren(text, m.start(), m.end()):
                malformed.append(
                    MalformedNumericToken(
                        raw_text=m.group(0).strip(),
                        raw_number=raw_num,
                        reason="unmatched_accounting_parenthesis",
                        start=m.start(),
                        end=m.end(),
                    )
                )
                occupied_spans.append((m.start(), m.end()))
                continue
            has_open = False
        elif has_close and not has_open:
            before_text = text[: m.start()]
            if "(" not in before_text or before_text.count("(") <= before_text.count(")"):
                malformed.append(
                    MalformedNumericToken(
                        raw_text=m.group(0).strip(),
                        raw_number=raw_num,
                        reason="unmatched_closing_parenthesis",
                        start=m.start(),
                        end=m.end(),
                    )
                )
                occupied_spans.append((m.start(), m.end()))
                continue
            has_close = False

        mag, err = validate_and_parse_numeric_token(raw_num)
        if err is not None or mag is None:
            malformed.append(
                MalformedNumericToken(
                    raw_text=m.group(0).strip(),
                    raw_number=raw_num,
                    reason=err or "malformed_number",
                    start=m.start(),
                    end=m.end(),
                )
            )
            occupied_spans.append((m.start(), m.end()))
            continue

        raw_sign = (m.group("sign") or "").strip() or None
        sign_mult, num_sign, ling_dir, is_ambig, v_state, cert_kind, val_hint = _resolve_sign_and_state(
            text=text,
            match_start=m.start(),
            match_end=m.end(),
            raw_sign=raw_sign,
            has_open_paren=has_open,
            has_close_paren=has_close,
            is_currency=False,
            currency=None,
            double_sign=False,
            range_spans=range_spans,
        )
        uword = m.group("uword").strip().lower()
        is_pp = "point" in uword or uword == "pp"
        signed_val = normalize_decimal_zero(sign_mult * mag)
        vk_hint = (
            "percentage_point_change"
            if is_pp
            else ("relative_change" if val_hint == "change" else ("level" if val_hint == "level" else None))
        )
        quantities.append(
            ParsedQuantity(
                raw_text=m.group(0).strip(),
                raw_number=raw_num,
                magnitude=mag,
                signed_value=signed_val,
                canonical_value=signed_val,
                numeric_sign=num_sign,
                linguistic_direction=ling_dir,
                currency=None,
                unit="PERCENT",
                scale="percent",
                unit_key="PERCENT",
                denominator="percentage_points" if is_pp else None,
                start=m.start(),
                end=m.end(),
                is_ambiguous=is_ambig,
                verification_state=v_state,
                certainty_kind=cert_kind,
                value_kind_hint=vk_hint,
            )
        )
        occupied_spans.append((m.start(), m.end()))

    # 4. Basis points ("50 bps", "-25 basis points")
    for m in _BPS_QTY_RE.finditer(text):
        if _overlaps_occupied(m.start(), m.end()):
            continue
        raw_num = m.group("num")
        has_open = bool(m.group("open_paren"))
        has_close = bool(m.group("close_end"))
        if has_open != has_close:
            if has_open and _has_unmatched_open_paren(text, m.start(), m.end()):
                malformed.append(
                    MalformedNumericToken(
                        raw_text=m.group(0).strip(),
                        raw_number=raw_num,
                        reason="unmatched_accounting_parenthesis",
                        start=m.start(),
                        end=m.end(),
                    )
                )
                occupied_spans.append((m.start(), m.end()))
                continue
            has_open = has_close = False

        mag, err = validate_and_parse_numeric_token(raw_num)
        if err is not None or mag is None:
            malformed.append(
                MalformedNumericToken(
                    raw_text=m.group(0).strip(),
                    raw_number=raw_num,
                    reason=err or "malformed_number",
                    start=m.start(),
                    end=m.end(),
                )
            )
            occupied_spans.append((m.start(), m.end()))
            continue

        raw_sign = (m.group("sign") or "").strip() or None
        sign_mult, num_sign, ling_dir, is_ambig, v_state, cert_kind, _val_hint = _resolve_sign_and_state(
            text=text,
            match_start=m.start(),
            match_end=m.end(),
            raw_sign=raw_sign,
            has_open_paren=has_open,
            has_close_paren=has_close,
            is_currency=False,
            currency=None,
            double_sign=False,
            range_spans=range_spans,
        )
        signed_val = normalize_decimal_zero(sign_mult * mag)
        quantities.append(
            ParsedQuantity(
                raw_text=m.group(0).strip(),
                raw_number=raw_num,
                magnitude=mag,
                signed_value=signed_val,
                canonical_value=signed_val,
                numeric_sign=num_sign,
                linguistic_direction=ling_dir,
                currency=None,
                unit="BPS",
                scale="bps",
                unit_key="BPS",
                denominator="bps",
                start=m.start(),
                end=m.end(),
                is_ambiguous=is_ambig,
                verification_state=v_state,
                certainty_kind=cert_kind,
                value_kind_hint="percentage_point_change",
            )
        )
        occupied_spans.append((m.start(), m.end()))

    quantities.sort(key=lambda q: q.start)
    malformed.sort(key=lambda m: m.start)
    return quantities, malformed
