"""Structured financial claims with metric identity, bidirectional scope/qualifier extraction, certainty, value kind, and time basis."""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
import re
from typing import Any

from .bm25 import tokenize_bm25
from .financial_numbers import (
    decimal_to_float,
    scan_financial_quantities,
)


@dataclass(frozen=True)
class MetricSpec:
    metric_id: str
    stock_or_flow: str  # "stock" | "flow"
    preferred_unit: str  # "CURRENCY" | "PERCENT_LEVEL" | "PERCENT_CHANGE" | "CURRENCY_PER_SHARE"
    patterns: tuple[re.Pattern[str], ...]


def _compile_all(*raw_patterns: str) -> tuple[re.Pattern[str], ...]:
    return tuple(re.compile(p, re.IGNORECASE) for p in raw_patterns)


# Ordered from most specific to most general to prevent broad metrics shadowing specific ones.
METRIC_SPECS: tuple[MetricSpec, ...] = (
    MetricSpec(
        "manufacturing_purchase_obligations",
        "stock",
        "CURRENCY",
        _compile_all(
            r"\bmanufacturing\s+purchase\s+obligations?\b",
            r"nghĩa\s+vụ\s+mua\s+hàng\s+sản\s+xuất",
        ),
    ),
    MetricSpec(
        "other_purchase_obligations",
        "stock",
        "CURRENCY",
        _compile_all(
            r"\bother\s+purchase\s+obligations?\b",
            r"nghĩa\s+vụ\s+mua\s+hàng\s+khác",
        ),
    ),
    MetricSpec(
        "supply_capacity_commitments",
        "stock",
        "CURRENCY",
        _compile_all(
            r"\bsupply\s+and\s+capacity\s+commitments?\b",
            r"\bsupply\s+commitments?\b",
            r"\bcapacity\s+commitments?\b",
            r"cam\s+kết\s+cung\s+ứng",
        ),
    ),
    MetricSpec(
        "commercial_rpo",
        "stock",
        "CURRENCY",
        _compile_all(
            r"\bcommercial\s+remaining\s+performance\s+obligations?\b",
            r"\bremaining\s+performance\s+obligations?\b",
            r"nghĩa\s+vụ\s+thực\s+hiện\s+còn\s+lại(?:\s+mảng\s+thương\s+mại)?",
        ),
    ),
    MetricSpec(
        "cash_and_short_term_investments",
        "stock",
        "CURRENCY",
        _compile_all(
            r"\bcash,?\s+cash\s+equivalents,?\s+and\s+(?:short-term\s+investments|marketable\s+securities)\b",
            r"tiền\s+mặt,?\s+các\s+khoản\s+tương\s+đương\s+tiền\s+và\s+đầu\s+tư\s+ngắn\s+hạn",
            r"tiền\s+mặt\s+và\s+đầu\s+tư\s+ngắn\s+hạn",
        ),
    ),
    MetricSpec(
        "cash_from_operations",
        "flow",
        "CURRENCY",
        _compile_all(
            r"\bcash\s+(?:from|provided\s+by)\s+operating\s+activities\b",
            r"\bcash\s+from\s+operations\b",
            r"\boperating\s+cash\s+flow\b",
            r"dòng\s+tiền\s+từ\s+hoạt\s+động\s+kinh\s+doanh",
        ),
    ),
    MetricSpec(
        "share_repurchases",
        "flow",
        "CURRENCY",
        _compile_all(
            r"\bcommon\s+stock\s+repurchases?\b",
            r"\brepurchased\b(?:[^.;]|\.\d){0,60}\bcommon\s+stock\b",
            r"\bshare\s+repurchases?\b",
            r"\bstock\s+buybacks?\b",
            r"mua\s+lại\s+cổ\s+phiếu",
        ),
    ),
    MetricSpec(
        "dividend_per_share",
        "flow",
        "CURRENCY_PER_SHARE",
        _compile_all(
            r"\b(?:quarterly\s+)?(?:cash\s+)?dividend(?:s)?\s+per\s+share\b",
            r"\bcash\s+dividend\b(?:[^.;]|\.\d){0,60}\bper\s+share\b",
            r"cổ\s+tức\s+trên\s+mỗi\s+cổ\s+phiếu",
        ),
    ),
    MetricSpec(
        "dividends_paid",
        "flow",
        "CURRENCY",
        _compile_all(
            r"\bpaid\s+dividends\b",
            r"\bdividends\s+and\s+dividend\s+equivalents\b",
            r"\bcash\s+dividends\s+paid\b",
            r"\bdividends?\b",
            r"cổ\s+tức",
        ),
    ),
    MetricSpec(
        "gross_margin",
        "flow",
        "PERCENT_LEVEL",
        _compile_all(
            r"\bgross\s+(?:profit\s+)?margin\b",
            r"biên\s+(?:lợi\s+nhuận\s+)?gộp",
        ),
    ),
    MetricSpec(
        "operating_margin",
        "flow",
        "PERCENT_LEVEL",
        _compile_all(
            r"\boperating\s+(?:income\s+)?margin\b",
            r"biên\s+(?:lợi\s+nhuận\s+)?hoạt\s+động",
        ),
    ),
    MetricSpec(
        "net_margin",
        "flow",
        "PERCENT_LEVEL",
        _compile_all(
            r"\bnet\s+(?:profit\s+)?margin\b",
            r"\bprofit\s+margin\b",
            r"biên\s+(?:lợi\s+nhuận\s+)?ròng",
        ),
    ),
    MetricSpec(
        "effective_tax_rate",
        "flow",
        "PERCENT_LEVEL",
        _compile_all(
            r"\beffective\s+tax\s+rate\b",
            r"thuế\s+suất\s+hiệu\s+lực",
        ),
    ),
    MetricSpec(
        "revenue_growth",
        "flow",
        "PERCENT_CHANGE",
        _compile_all(
            r"\brevenue\s+growth\b",
            r"\bsales\s+growth\b",
            r"tăng\s+trưởng\s+doanh\s+thu",
        ),
    ),
    MetricSpec(
        "operating_income",
        "flow",
        "CURRENCY",
        _compile_all(
            r"\boperating\s+income\b",
            r"lợi\s+nhuận\s+hoạt\s+động",
        ),
    ),
    MetricSpec(
        "other_income_net",
        "flow",
        "CURRENCY",
        _compile_all(
            r"\bother\s+income(?:\s*\(expense\))?,?\s*net\b",
            r"thu\s+nhập\s+khác\s+ròng",
        ),
    ),
    MetricSpec(
        "net_income",
        "flow",
        "CURRENCY",
        _compile_all(
            r"\bnet\s+income\b",
            r"lợi\s+nhuận\s+ròng",
        ),
    ),
    MetricSpec(
        "research_and_development",
        "flow",
        "CURRENCY",
        _compile_all(
            r"\bresearch\s+and\s+development\b",
            r"\br&d\b",
            r"nghiên\s+cứu\s+và\s+phát\s+triển",
        ),
    ),
    MetricSpec(
        "capital_expenditures",
        "flow",
        "CURRENCY",
        _compile_all(
            r"\bcapital\s+expenditures?\b",
            r"\bcapex\b",
            r"chi\s+tiêu\s+vốn",
        ),
    ),
    MetricSpec(
        "repatriation_tax",
        "flow",
        "CURRENCY",
        _compile_all(
            r"\brepatriation\s+tax\b",
            r"thuế\s+hồi\s+hương",
        ),
    ),
    MetricSpec(
        "irs_tax_adjustment",
        "stock",
        "CURRENCY",
        _compile_all(
            r"\badditional\s+tax\s+payment\b",
            r"\bnotices?\s+of\s+proposed\s+adjustment\b",
            r"\bnopas?\b",
        ),
    ),
    MetricSpec(
        "senior_unsecured_notes",
        "stock",
        "CURRENCY",
        _compile_all(
            r"\bsenior\s+unsecured\s+notes\b",
            r"trái\s+phiếu\s+không\s+có\s+tài\s+sản\s+đảm\s+bảo",
        ),
    ),
    MetricSpec(
        "guarantee_obligation",
        "stock",
        "CURRENCY",
        _compile_all(
            r"\bobligation\s+capped\b",
            r"\bguarantees?\b",
            r"bảo\s+lãnh",
        ),
    ),
    MetricSpec(
        "acquisition_price",
        "stock",
        "CURRENCY",
        _compile_all(
            r"\bacquisition\b",
            r"\bacquire\b",
            r"thỏa\s+thuận\s+mua\s+lại",
        ),
    ),
    MetricSpec(
        "prepaid_assets",
        "stock",
        "CURRENCY",
        _compile_all(r"\bprepaid\s+assets?\b"),
    ),
    MetricSpec(
        "equity_investments",
        "stock",
        "CURRENCY",
        _compile_all(r"\bequity\s+and\s+other\s+investments?\b"),
    ),
    MetricSpec(
        "revenue",
        "flow",
        "CURRENCY",
        _compile_all(
            r"\brevenues?\b",
            r"\bnet\s+sales\b",
            r"doanh\s+thu",
        ),
    ),
)

METRIC_SPEC_BY_ID: dict[str, MetricSpec] = {m.metric_id: m for m in METRIC_SPECS}

# Domain-general canonical qualifier categories classified by dimension:
# ("geo" | "product" | "segment", canonical_slug, pattern)
_CANONICAL_QUALIFIER_SPECS: tuple[tuple[str, str, re.Pattern[str]], ...] = (
    ("geo", "greater_china", re.compile(r"\bgreater\s+china\b", re.IGNORECASE)),
    ("geo", "china", re.compile(r"\bchina\b", re.IGNORECASE)),
    ("geo", "us", re.compile(r"\b(?:u\.s\.a?\.?|united\s+states|usa|us|domestic)\b", re.IGNORECASE)),
    ("geo", "uk", re.compile(r"\b(?:u\.k\.?|united\s+kingdom|uk|britain|great\s+britain)\b", re.IGNORECASE)),
    ("geo", "eu", re.compile(r"\b(?:e\.u\.?|european\s+union|eu)\b", re.IGNORECASE)),
    ("geo", "north_america", re.compile(r"\bnorth\s+america\b", re.IGNORECASE)),
    ("geo", "latin_america", re.compile(r"\blatin\s+america\b", re.IGNORECASE)),
    ("geo", "americas", re.compile(r"\bamericas\b", re.IGNORECASE)),
    ("geo", "europe", re.compile(r"\beurope\b", re.IGNORECASE)),
    ("geo", "emea", re.compile(r"\bemea\b", re.IGNORECASE)),
    ("geo", "apac", re.compile(r"\b(?:apac|asia[\s-]+pacific|asia)\b", re.IGNORECASE)),
    ("geo", "japan", re.compile(r"\bjapan\b", re.IGNORECASE)),
    ("geo", "canada", re.compile(r"\bcanada\b", re.IGNORECASE)),
    ("geo", "international", re.compile(r"\b(?:international|rest\s+of\s+world)\b", re.IGNORECASE)),
    ("segment", "data_center", re.compile(r"\bdata\s+center\b", re.IGNORECASE)),
    ("segment", "cloud", re.compile(r"\bcloud\b", re.IGNORECASE)),
    ("segment", "services", re.compile(r"\bservices?\b", re.IGNORECASE)),
    ("product", "product", re.compile(r"\bproducts?\b", re.IGNORECASE)),
    ("product", "hardware", re.compile(r"\bhardware\b", re.IGNORECASE)),
    ("product", "software", re.compile(r"\bsoftware\b", re.IGNORECASE)),
    ("segment", "enterprise", re.compile(r"\benterprise\b", re.IGNORECASE)),
    ("segment", "consumer", re.compile(r"\bconsumer\b", re.IGNORECASE)),
    ("product", "semiconductor", re.compile(r"\bsemiconductors?\b", re.IGNORECASE)),
    ("segment", "gaming", re.compile(r"\bgaming\b", re.IGNORECASE)),
    ("segment", "automotive", re.compile(r"\bautomotive\b", re.IGNORECASE)),
    ("segment", "advertising", re.compile(r"\badvertising\b", re.IGNORECASE)),
    ("product", "subscription", re.compile(r"\bsubscriptions?\b", re.IGNORECASE)),
    ("product", "licensing", re.compile(r"\blicensing\b", re.IGNORECASE)),
    ("product", "networking", re.compile(r"\bnetworking\b", re.IGNORECASE)),
    ("product", "devices", re.compile(r"\bdevices?\b", re.IGNORECASE)),
)

_CONSOLIDATED_MODIFIERS = {
    "total", "consolidated", "company-wide", "companywide", "overall",
    "combined", "worldwide", "global", "aggregate", "entire", "all",
    "tổng", "toàn", "hợp", "nhất",
}

_PRODUCT_HEAD_WORDS = {
    "product", "products", "model", "series", "tier", "line", "plan", "project", "platform",
}

_KNOWN_CORPORATE_WORDS = {
    "apple", "aapl", "microsoft", "msft", "nvidia", "nvda", "amazon", "amzn",
    "alphabet", "google", "googl", "goog", "meta", "facebook", "tesla", "tsla",
    "oracle", "orcl", "intel", "intc", "amd", "acme",
}

_NON_QUALIFIER_WORDS = {
    "the", "a", "an", "s", "our", "its", "their", "his", "her", "this", "that", "these", "those",
    "company", "companies", "corp", "corporation", "inc", "incorporated", "ltd", "limited", "llc",
    "what", "which", "how", "much", "many", "was", "were", "is", "are", "be", "been", "being",
    "did", "does", "do", "had", "has", "have", "will", "would", "can", "could", "should",
    "compare", "comparing", "comparison", "between", "from", "to", "in", "on", "of", "for",
    "at", "by", "as", "with", "about", "during", "over", "under", "into", "through", "across",
    "and", "or", "but", "vs", "versus", "than", "also", "only", "just", "based", "available",
    "publicly", "reported", "recorded", "disclosed", "stated", "announced", "estimated",
    "projected", "expected", "actual", "exact", "approximate", "approximately", "roughly",
    "nearly", "adjusted", "non-gaap", "gaap", "net", "gross", "operating", "effective",
    "quarterly", "annual", "annually", "monthly", "yearly", "fiscal", "full-year", "full",
    "first", "second", "third", "fourth", "1st", "2nd", "3rd", "4th", "prior", "previous",
    "current", "latest", "recent", "remaining", "additional", "new", "other", "average",
    "common", "stock", "share", "shares", "cash", "dollar", "dollars", "usd", "eur", "gbp",
    "cad", "aud", "jpy", "percent", "percentage", "rate", "margin", "growth", "change", "difference", "delta",
    "amount", "value", "balance", "level", "figure", "number", "metric", "item", "line",
    "segment", "division", "business", "unit", "region", "geographic", "geography", "category",
    "specific", "attributable", "related",
    "higher", "lower", "increased", "decreased", "grew", "rose", "fell", "declined",
    "improved", "reached", "totaled", "equaled", "repurchased", "paid", "issued", "seeking",
    "capped", "payable", "deemed", "irs", "board", "directors", "entered", "received",
    "general", "corporate", "purposes", "purpose", "activities",
    "operations", "investments", "investment", "gain", "gains", "loss", "losses", "income",
    "expense", "expenses", "revenue", "revenues", "sales", "tax", "taxes", "obligations",
    "obligation", "commitments", "commitment", "notes", "tranches", "seven", "million",
    "billion", "thousand", "trillion", "period", "periods", "quarter", "quarters", "year",
    "years", "month", "months", "three", "six", "nine", "twelve", "ago", "ended", "ending",
    "beginning", "within", "next", "last", "past", "following", "future", "demand",
    "january", "february", "march", "april", "may", "june", "july", "august",
    "september", "october", "november", "december",
    "q1", "q2", "q3", "q4", "10-k", "10-q", "8-k", "form", "filing", "filings", "report",
    # Vietnamese stopwords / functional words
    "là", "của", "trong", "và", "bao", "nhiêu", "so", "sánh", "giữa", "kỳ", "quý",
    "năm", "tài", "chính", "báo", "cáo", "cho", "biết", "thay", "đổi", "tại", "về",
    "theo", "có", "không", "được", "ngày", "tháng", "từ", "đã", "cộng", "khoảng",
    "tỷ", "triệu", "cuối", "đầu", "mức", "giá", "trị", "mảng", "thương", "mại",
    "mục", "ghi", "nhận", "lãi", "lỗ", "ròng", "phần", "trăm", "các", "khoản", "nghĩa", "vụ",
    "tối", "đa", "thỏa", "thuận", "mua", "lại",
}

_TEMPORAL_OR_NON_SCOPE_NP_RE = re.compile(
    r"^(?:"
    r"(?:the\s+)?(?:first|second|third|fourth|1st|2nd|3rd|4th|prior|previous|current|next|last|same)\s+"
    r"(?:quarter|half|fiscal\s+year|year|three\s+months|six\s+months|nine\s+months|twelve\s+months)\b|"
    r"(?:the\s+)?(?:three|six|nine|twelve)\s+months\b|"
    r"(?:fiscal\s+(?:year\s+)?|fy\s*)?20\d{2}(?:-q[1-4])?\b|"
    r"q[1-4]\b|"
    r"(?:a\s+)?year\s+ago\b|"
    r"(?:january|february|march|april|may|june|july|august|september|october|november|december)\b|"
    r"\d+\s+(?:months?|years?|quarters?|days?)\b|"
    r"(?:its|our|their|the\s+company['’]s)\s+(?:common\s+stock|10-[kq]|form\s+10-[kq]|balance\s+sheet|filing|filings|latest)\b|"
    r"(?:cash|dollars|usd|eur|gbp|cad|aud|jpy|general\s+corporate\s+purposes|operating\s+activities|percent|percentage)\b|"
    r"(?:the\s+)?(?:september|october|november|december|january|february|march|april|may|june|july|august)\s+\d{1,2}\b|"
    r"(?:the\s+)?notices?\s+of\s+proposed\s+adjustment\b|"
    r"(?:the\s+)?nopas?\b|"
    r"(?:the\s+)?(?:u\.s\.\s+)?tax\s+cuts\b|"
    r"investments?\s+in\b|"
    r"net\s+(?:gains?|losses?)\b|"
    r"(?:its|the)\s+(?:latest|most\s+recent)?\s*(?:10-[kq]|8-k|form)\b"
    r")",
    re.IGNORECASE,
)

# Dotted abbreviations like U.S., U.S.A., U.K., E.U., Inc., Corp., Ltd., vs. must NEVER be treated as sentence boundaries!
_DOTTED_GEO_ABBREV_RE = re.compile(r"\b([A-Za-z])\.([A-Za-z])\.(?:([A-Za-z])\.)?")
_ABBREV_PROTECT_RE = re.compile(
    r"\b(?:U\.S\.A\.|U\.S\.|U\.K\.|E\.U\.|Inc\.|Corp\.|Ltd\.|Co\.|No\.|vs\.|approx\.|e\.g\.|i\.e\.)",
    re.IGNORECASE,
)

# Post-metric, post-value, or post-period prepositional scope attachment:
# Matches "for <NP>", "attributable to <NP>", "from <NP>", "in <NP>", "of <NP>"
# preserving dotted abbreviations like "U.S." and "U.K." inside <NP>!
_POST_PREP_SCOPE_RE = re.compile(
    r"(?:^|\s)(?P<prep>attributable\s+to|specific\s+to|for|from|in|of)\s+(?:the\s+)?"
    r"(?P<np>(?:(?:[A-Za-z]\.){2,}|[A-Za-z][A-Za-z0-9&\-]*)(?:\s+(?:(?:[A-Za-z]\.){2,}|[A-Za-z0-9&\-]+)){0,3}?)"
    r"(?=\s*(?:[,;:!?()]|\.(?!\s*[A-Za-z]\.)(?:\s|$)|\b(?:between|during|was|were|is|are|had|has|have|equaled|equals|totaled|reached|"
    r"increased|decreased|grew|rose|fell|declined|improved|compared|versus|vs\.?|as\s+of|ended|ending|"
    r"beginning|payable|subject|driven|reflecting|due|with|on|to|at|by|which|that|and\s+(?:FY|Q[1-4]|20\d{2}|paid|had|repurchased)|"
    r"in\s+(?:FY|Q[1-4]|20\d{2}|the\s+(?:first|second|third|fourth|three|six|nine|twelve)|fiscal)|"
    r"for\s+(?:FY|Q[1-4]|20\d{2}|the\s+(?:first|second|third|fourth|three|six|nine|twelve)|fiscal)|"
    r"FY20\d{2}|20\d{2})\b|$))",
    re.IGNORECASE,
)

_EXPLICIT_SEG_SUFFIX_RE = re.compile(
    r"(?<!['’])\b(?P<np>(?:(?:[A-Za-z]\.){2,}|[A-Za-z][A-Za-z0-9&\-]*)(?:\s+(?:(?:[A-Za-z]\.){2,}|[A-Za-z0-9&\-]+)){0,2})"
    r"(?:\s+(?:segment|division|business\s+unit|unit|category|region)|-specific)\b",
    re.IGNORECASE,
)

_BETWEEN_PERIODS_SPAN_RE = re.compile(
    r"\bbetween\s+(?:(?:fy\s*)?20\d{2}(?:\s*[-/]\s*q[1-4])?|q[1-4](?:\s*(?:fy\s*)?20\d{2})?|the\s+(?:first|second|third|fourth)\s+quarter(?:\s+of\s+(?:fiscal\s+(?:year\s+)?)?20\d{2})?)"
    r"\s+and\s+"
    r"(?:(?:fy\s*)?20\d{2}(?:\s*[-/]\s*q[1-4])?|q[1-4](?:\s*(?:fy\s*)?20\d{2})?|the\s+(?:first|second|third|fourth)\s+quarter(?:\s+of\s+(?:fiscal\s+(?:year\s+)?)?20\d{2})?)",
    re.IGNORECASE,
)

_CLAUSE_SPLIT_RE = re.compile(
    r";\s+|,\s+(?:and\s+|while\s+|whereas\s+)|\s+and\s+(?=(?:paid|had|repurchased|earned|reported|recorded|incurred|spent)\b)",
    re.IGNORECASE,
)

_PRIOR_COMPARATIVE_RE = re.compile(
    r"(?:compared\s+(?:to|with)|versus|vs\.?|from(?=\s+[(\-+\u2212]?(?:US\$|\$|USD\s+)?\d))\s*$",
    re.IGNORECASE,
)
_SUBSET_CLAUSE_RE = re.compile(
    r"(?:with\s*$|payable\s+within\s+\d+\s+months)",
    re.IGNORECASE,
)
_PCT_CHANGE_BEFORE_RE = re.compile(
    r"(?:increased|grew|rose|up|decreased|declined|fell|down|dropped|change\s+of|growth\s+(?:of|was))\s+(?:by\s+)?$",
    re.IGNORECASE,
)
_PCT_LEVEL_TO_RE = re.compile(r"\bto\s+$", re.IGNORECASE)

_TIME_BASIS_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("nine_months", re.compile(r"\b(?:first\s+nine\s+months|nine\s+months|9\s+months)\b", re.IGNORECASE)),
    ("half_year", re.compile(r"\b(?:first\s+half|first\s+six\s+months|six\s+months|6\s+months)\b", re.IGNORECASE)),
    (
        "quarterly",
        re.compile(
            r"\b(?:three\s+months|(?:first|second|third|fourth|1st|2nd|3rd|4th)\s+quarter|q[1-4]\b|fy\s*20\d{2}-q[1-4]|quarterly|quý\s*[1-4])\b",
            re.IGNORECASE,
        ),
    ),
    (
        "annual",
        re.compile(
            r"\b(?:twelve\s+months|full\s+year|annual(?:ly)?|(?:for|in|during)\s+(?:fiscal\s+year|fy)\s*20\d{2}(?!\s*[-/]\s*q[1-4])|năm\s+tài\s+chính\s+20\d{2})\b",
            re.IGNORECASE,
        ),
    ),
    ("point_in_time", re.compile(r"\bas\s+of\b", re.IGNORECASE)),
)

_METRIC_STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "were", "was", "are", "is",
    "had", "has", "have", "during", "ended", "quarter", "fiscal", "year", "three",
    "months", "six", "nine", "first", "second", "third", "fourth", "company", "our",
    "its", "their", "increased", "decreased", "reached", "totaled", "improved",
    "declined", "grew", "rose", "fell", "million", "billion", "thousand", "usd",
    "percent", "percentage", "approximately", "about", "nearly", "over", "under",
    "compared", "versus", "vs", "between", "in", "on", "of", "to", "at", "by", "as",
    "january", "february", "march", "april", "may", "june", "july", "august",
    "september", "october", "november", "december", "apple", "aapl", "microsoft",
    "msft", "nvidia", "nvda", "acme", "beta", "tesla", "tsla", "amazon", "amzn",
    "q1", "q2", "q3", "q4", "fy2025", "fy2026", "fy2027", "fy2028",
}

_QUANT_QUERY_RE = re.compile(
    r"\b(?:how\s+much|how\s+many|what\s+was|what\s+were|compare|comparison|difference|change\s+between|"
    r"percentage|percent|margin|rate|amount|total|revenue|income|cash|obligations?|commitments?|"
    r"repurchases?|buybacks?|dividend|spending|tax|cap|guarantees?|"
    r"bao\s+nhiêu|tỷ\s+usd|triệu\s+usd|phần\s+trăm|so\s+sánh|chênh\s+lệch|tổng|mức|giá\s+trị)\b",
    re.IGNORECASE,
)


def split_sentences_abbrev_safe(text: str) -> list[str]:
    """Split text into sentences without splitting inside dotted abbreviations (U.S., U.K., Inc., vs.) or decimals."""
    if not text or not text.strip():
        return []
    # Protect dotted abbreviations by replacing '.' inside them with a placeholder char during splitting.
    placeholder = "\u0000"
    protected = _ABBREV_PROTECT_RE.sub(lambda m: m.group(0).replace(".", placeholder), text)
    protected = _DOTTED_GEO_ABBREV_RE.sub(lambda m: m.group(0).replace(".", placeholder), protected)
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9$€£¥(\"'\-\u2212+])", protected)
    return [p.replace(placeholder, ".").strip() for p in parts if p.strip()]


def _head_before_sentence_end(text: str) -> str:
    """Return text up to the first true sentence boundary (preserving U.S., U.K., Inc., decimals)."""
    placeholder = "\u0000"
    protected = _ABBREV_PROTECT_RE.sub(lambda m: m.group(0).replace(".", placeholder), text)
    protected = _DOTTED_GEO_ABBREV_RE.sub(lambda m: m.group(0).replace(".", placeholder), protected)
    head = re.split(r"[;!?]|\.(?!\d)(?:\s|$)", protected, maxsplit=1)[0]
    return head.replace(placeholder, ".")


def _normalize_dotted_abbrevs(text: str) -> str:
    """Normalize dotted geographic/entity abbreviations before punctuation splitting ('U.S.' -> 'US', 'U.K.' -> 'UK')."""
    def _repl(m: re.Match[str]) -> str:
        return "".join(g for g in m.groups() if g)
    return _DOTTED_GEO_ABBREV_RE.sub(_repl, text)


@dataclass(frozen=True)
class ScopeQualifier:
    business_segment: str | None = None
    product_category: str | None = None
    geographic_scope: str | None = None
    consolidated_scope: str = "unspecified"  # "explicit_consolidated" | "segment_specific" | "unspecified" | "ambiguous"

    @property
    def segment(self) -> str | None:
        parts = [p for p in (self.business_segment, self.product_category, self.geographic_scope) if p]
        if not parts:
            return None
        dedup: list[str] = []
        for p in parts:
            if p not in dedup:
                dedup.append(p)
        return "_".join(dedup)

    @property
    def scope_kind(self) -> str | None:
        if self.segment is not None:
            return "segment"
        if self.consolidated_scope == "explicit_consolidated":
            return "consolidated"
        return None


@dataclass(frozen=True)
class FinancialClaim:
    value: float
    unit: str  # currency code | "PERCENT" | "BPS"
    scale: str  # "billion" | "million" | "thousand" | "trillion" | "unit" | "percent" | "bps"
    unit_key: str  # e.g. "USD_billion", "USD_usd", "USD_per_share", "PERCENT", "BPS", "CAD_billion"
    denominator: str | None  # None | "per_share" | "ratio" | "growth_rate" | "bps" | "percentage_points"
    percent_kind: str | None  # None | "level" | "change"
    metric_id: str | None
    segment: str | None
    metric_terms: tuple[str, ...]
    time_basis: str | None  # "quarterly" | "half_year" | "nine_months" | "annual" | "point_in_time" | None
    is_comparative_prior: bool
    is_subset_clause: bool
    clause_text: str
    raw_match: str
    start: int
    end: int
    scope_kind: str | None = None  # "consolidated" | "segment" | None
    is_ambiguous: bool = False
    decimal_value: Decimal | None = None
    canonical_value: Decimal | None = None
    currency: str | None = None
    numeric_sign: str = "unsigned"
    linguistic_direction: str | None = None
    company: str | None = None
    fiscal_period: str | None = None
    business_segment: str | None = None
    product_category: str | None = None
    geographic_scope: str | None = None
    consolidated_scope: str = "unspecified"
    verification_state: str = "verified"
    # Round 4 fields:
    certainty_kind: str = "exact_scalar"  # "exact_scalar" | "interval" | "lower_bound" | "upper_bound" | "approximate" | "uncertain"
    value_kind: str = "flow_over_period"  # "balance_at_date" | "flow_over_period" | "absolute_change" | "relative_change" | "percentage_point_change"

    @property
    def source_span(self) -> tuple[int, int]:
        return (self.start, self.end)


def is_quantitative_query(query: str) -> bool:
    return bool(_QUANT_QUERY_RE.search(query))


def _meta_to_dict(meta: Any) -> dict[str, Any] | None:
    if meta is None:
        return None
    if isinstance(meta, dict):
        return meta
    out: dict[str, Any] = {}
    for key in ("ticker", "company_name", "fiscal_period", "period_end", "form"):
        if hasattr(meta, key):
            out[key] = getattr(meta, key)
    return out


def _company_tokens_from_meta(meta: dict[str, Any] | None) -> set[str]:
    if not meta:
        return set()
    tokens: set[str] = set()
    ticker = str(meta.get("ticker") or "").strip().lower()
    if ticker:
        tokens.add(ticker)
    cname = str(meta.get("company_name") or "").strip().lower()
    for w in re.findall(r"[a-z0-9]+", cname):
        if len(w) >= 2:
            tokens.add(w)
    return tokens


def _classify_qualifier_np(
    phrase: str,
    *,
    extra_company_tokens: set[str] | None = None,
    strip_leading_boundaries: bool = True,
) -> ScopeQualifier:
    """Classify a candidate modifier phrase into structured ScopeQualifier dimensions."""
    cleaned = _normalize_dotted_abbrevs(phrase.strip())
    if not cleaned:
        return ScopeQualifier()

    if strip_leading_boundaries:
        parts = re.split(
            r"(?:['’]s\b|[.,;:()!?]|\b(?:was|were|is|are|had|has|have|equaled|equals|compare|comparing|"
            r"between|during|of|in|for|by|to|from|at|on|as|with|about|that|which|and|or|vs\.?|versus|"
            r"included|include|reported|recorded|increased|decreased|grew|rose|fell|reached|totaled|driven|"
            r"của|trong|tại|giữa|so\s+sánh)\b)",
            cleaned,
            flags=re.IGNORECASE,
        )
        tail = parts[-1].strip() if parts else cleaned
    else:
        tail = cleaned

    if not tail:
        return ScopeQualifier()

    # Strip "-specific" suffix (e.g. "Azure-specific" -> "Azure")
    tail = re.sub(r"-specific\b", "", tail, flags=re.IGNORECASE).strip()

    if _TEMPORAL_OR_NON_SCOPE_NP_RE.match(tail):
        return ScopeQualifier()

    company_toks = extra_company_tokens or set()
    raw_words = re.findall(r"[^\W_]+(?:-[^\W_]+)?", tail, flags=re.UNICODE)

    meaningful_words: list[str] = []
    has_consolidated = False
    for idx, w in enumerate(raw_words):
        wl = w.lower()
        if wl.endswith("-specific"):
            wl = wl[:-9]
        prev_wl = raw_words[idx - 1].lower() if idx > 0 else ""
        if wl in _CONSOLIDATED_MODIFIERS:
            has_consolidated = True
            continue
        if prev_wl in _PRODUCT_HEAD_WORDS:
            if not re.fullmatch(r"(?:fy)?20\d{2}(?:-q[1-4])?", wl):
                meaningful_words.append(wl)
            continue
        if wl in _NON_QUALIFIER_WORDS or wl in _KNOWN_CORPORATE_WORDS or wl in company_toks:
            continue
        if wl == "beta" and len(raw_words) == 1:
            continue
        if re.fullmatch(r"(?:fy)?20\d{2}(?:-q[1-4])?", wl) or re.fullmatch(r"\d+(?:\.\d+)?", wl):
            continue
        if wl:
            meaningful_words.append(wl)

    if not meaningful_words:
        if has_consolidated:
            return ScopeQualifier(consolidated_scope="explicit_consolidated")
        return ScopeQualifier()

    reduced = " ".join(meaningful_words)
    if re.fullmatch(r"u\s+s(?:\s+a)?", reduced):
        return ScopeQualifier(geographic_scope="us", consolidated_scope="segment_specific")
    if re.fullmatch(r"u\s+k", reduced):
        return ScopeQualifier(geographic_scope="uk", consolidated_scope="segment_specific")
    if re.fullmatch(r"e\s+u", reduced):
        return ScopeQualifier(geographic_scope="eu", consolidated_scope="segment_specific")

    for dim, canon_name, pat in _CANONICAL_QUALIFIER_SPECS:
        m = pat.search(reduced)
        if m and m.group(0).strip().lower() == reduced:
            if dim == "geo":
                return ScopeQualifier(geographic_scope=canon_name, consolidated_scope="segment_specific")
            if dim == "product":
                return ScopeQualifier(product_category=canon_name, consolidated_scope="segment_specific")
            return ScopeQualifier(business_segment=canon_name, consolidated_scope="segment_specific")

    for dim, canon_name, pat in _CANONICAL_QUALIFIER_SPECS:
        if pat.fullmatch(tail.strip()):
            if dim == "geo":
                return ScopeQualifier(geographic_scope=canon_name, consolidated_scope="segment_specific")
            if dim == "product":
                return ScopeQualifier(product_category=canon_name, consolidated_scope="segment_specific")
            return ScopeQualifier(business_segment=canon_name, consolidated_scope="segment_specific")

    slug_words: list[str] = []
    for w in meaningful_words:
        if w == "products":
            w = "product"
        elif w == "service":
            w = "services"
        elif w == "semiconductors":
            w = "semiconductor"
        elif w == "subscriptions":
            w = "subscription"
        slug_words.append(w)

    slug = "_".join(slug_words)
    if not slug:
        return ScopeQualifier(consolidated_scope="explicit_consolidated" if has_consolidated else "unspecified")

    if slug_words[0] in _PRODUCT_HEAD_WORDS:
        return ScopeQualifier(product_category=slug, consolidated_scope="segment_specific")
    return ScopeQualifier(business_segment=slug, consolidated_scope="segment_specific")


def _merge_scopes(primary: ScopeQualifier, secondary: ScopeQualifier) -> ScopeQualifier:
    biz = primary.business_segment or secondary.business_segment
    if primary.business_segment and secondary.business_segment and primary.business_segment != secondary.business_segment:
        biz = f"{primary.business_segment}_{secondary.business_segment}"
    prod = primary.product_category or secondary.product_category
    if primary.product_category and secondary.product_category and primary.product_category != secondary.product_category:
        prod = f"{primary.product_category}_{secondary.product_category}"
    geo = primary.geographic_scope or secondary.geographic_scope
    if primary.geographic_scope and secondary.geographic_scope and primary.geographic_scope != secondary.geographic_scope:
        geo = f"{primary.geographic_scope}_{secondary.geographic_scope}"

    if biz or prod or geo:
        cscope = "segment_specific"
    elif "explicit_consolidated" in {primary.consolidated_scope, secondary.consolidated_scope}:
        cscope = "explicit_consolidated"
    else:
        cscope = "unspecified"
    return ScopeQualifier(
        business_segment=biz,
        product_category=prod,
        geographic_scope=geo,
        consolidated_scope=cscope,
    )


def _extract_post_phrase_scope(
    after_text: str,
    *,
    extra_company_tokens: set[str] | None = None,
    allow_bare_of: bool = True,
    scan_past_periods: bool = False,
) -> ScopeQualifier:
    """Extract post-metric, post-value, or post-period qualifiers ('for Azure', 'attributable to Azure',
    'from cloud', 'in the U.S.', 'in the U.K.', 'Azure segment', 'Azure division', 'Azure-specific')."""
    if not after_text or not after_text.strip():
        return ScopeQualifier()

    head = _head_before_sentence_end(after_text)
    if not head.strip():
        return ScopeQualifier()

    scope = ScopeQualifier()

    # 1. Explicit "<X> segment|division|unit|region" or "<X>-specific" in the post-metric head.
    seg_scan_len = len(head) if scan_past_periods else 85
    for m_seg in _EXPLICIT_SEG_SUFFIX_RE.finditer(head[:seg_scan_len]):
        cand = _classify_qualifier_np(
            m_seg.group("np"),
            extra_company_tokens=extra_company_tokens,
            strip_leading_boundaries=False,
        )
        scope = _merge_scopes(scope, cand)

    # 2. Prepositional qualifiers: scan immediate segment AND (when scan_past_periods=True) after "between P1 and P2"!
    fragments: list[str] = []
    immediate = re.split(
        r"\b(?:was|were|is|are|had|has|have|equaled|equals|totaled|reached|increased|decreased|grew|rose|fell|"
        r"declined|improved|compared|versus|vs\.?|between|during|as\s+of|driven|reflecting|due\s+to|beginning|"
        r"payable|subject|with)\b",
        head,
        maxsplit=1,
        flags=re.IGNORECASE,
    )[0]
    fragments.append(immediate[:100])

    if scan_past_periods:
        # Remove "between <P1> and <P2>" spans and inspect trailing prepositional qualifiers ("... between FY2026 and FY2027-Q1 for Azure")!
        for m_bt in _BETWEEN_PERIODS_SPAN_RE.finditer(head):
            trailing = head[m_bt.end() :]
            if trailing.strip():
                fragments.append(trailing[:120])
        # Also catch trailing qualifiers after standalone fiscal period mentions (e.g. "... in FY2026 for Azure")
        for m_fp in re.finditer(r"\b(?:fy\s*20\d{2}(?:\s*[-/]\s*q[1-4])?|q[1-4]\s*(?:fy\s*)?20\d{2})\b", head, re.IGNORECASE):
            trailing = head[m_fp.end() :]
            if trailing.strip() and trailing[:120] not in fragments:
                fragments.append(trailing[:120])

    for frag in fragments:
        for m_prep in _POST_PREP_SCOPE_RE.finditer(frag):
            prep = re.sub(r"\s+", " ", m_prep.group("prep").lower())
            np = m_prep.group("np").strip()
            if not np:
                continue
            if prep == "of" and not allow_bare_of:
                continue
            if re.match(r"^(?:US\$|CA\$|C\$|AU\$|A\$|\$|€|£|¥|USD\b|CAD\b|AUD\b|EUR\b|GBP\b|JPY\b|\d)", np, re.IGNORECASE):
                continue
            if _TEMPORAL_OR_NON_SCOPE_NP_RE.match(np):
                continue
            cand = _classify_qualifier_np(
                np,
                extra_company_tokens=extra_company_tokens,
                strip_leading_boundaries=False,
            )
            if cand.segment is not None:
                scope = _merge_scopes(scope, cand)

    return scope


def _detect_metric_and_structured_scope(
    text: str,
    *,
    meta: dict[str, Any] | None = None,
    post_value_text: str = "",
    scan_past_periods: bool = False,
) -> tuple[str | None, ScopeQualifier]:
    """Return (metric_id, ScopeQualifier) bound to the matched metric span and optional post-value tail."""
    company_toks = _company_tokens_from_meta(meta)
    matched_spec: MetricSpec | None = None
    best_match: re.Match[str] | None = None
    for spec in METRIC_SPECS:
        for pat in spec.patterns:
            m = pat.search(text)
            if m is not None:
                matched_spec = spec
                best_match = m
                break
        if matched_spec is not None:
            break

    if matched_spec is None or best_match is None:
        return None, ScopeQualifier()

    before_metric = text[max(0, best_match.start() - 95) : best_match.start()]
    after_limit = len(text) if scan_past_periods else min(len(text), best_match.end() + 110)
    after_metric = text[best_match.end() : after_limit]

    pre_scope = _classify_qualifier_np(before_metric, extra_company_tokens=company_toks, strip_leading_boundaries=True)
    # Also detect explicit "<X>-specific" or "<X> segment|division" immediately before metric.
    for m_seg in _EXPLICIT_SEG_SUFFIX_RE.finditer(before_metric):
        cand = _classify_qualifier_np(
            m_seg.group("np"),
            extra_company_tokens=company_toks,
            strip_leading_boundaries=False,
        )
        pre_scope = _merge_scopes(pre_scope, cand)

    non_segmentable_metrics = {
        "irs_tax_adjustment",
        "guarantee_obligation",
        "acquisition_price",
        "repatriation_tax",
        "senior_unsecured_notes",
        "other_income_net",
        "dividend_per_share",
        "share_repurchases",
    }
    if matched_spec.metric_id in non_segmentable_metrics:
        return matched_spec.metric_id, pre_scope

    post_scope = _extract_post_phrase_scope(
        after_metric,
        extra_company_tokens=company_toks,
        allow_bare_of=True,
        scan_past_periods=scan_past_periods,
    )
    merged = _merge_scopes(pre_scope, post_scope)

    if post_value_text:
        pv_scope = _extract_post_phrase_scope(
            post_value_text,
            extra_company_tokens=company_toks,
            allow_bare_of=False,
            scan_past_periods=False,
        )
        merged = _merge_scopes(merged, pv_scope)

    return matched_spec.metric_id, merged


def _detect_metric_and_scope(
    text: str,
    *,
    meta: dict[str, Any] | None = None,
) -> tuple[str | None, str | None, str | None]:
    metric_id, scope = _detect_metric_and_structured_scope(text, meta=meta)
    return metric_id, scope.segment, scope.scope_kind


def infer_query_metric(query: str) -> tuple[str | None, str | None, str | None]:
    """Return (metric_id, segment, preferred_unit) inferred strictly from full query text."""
    metric_id, scope = _detect_metric_and_structured_scope(query, scan_past_periods=True)
    preferred_unit: str | None = (
        METRIC_SPEC_BY_ID[metric_id].preferred_unit if metric_id in METRIC_SPEC_BY_ID else None
    )

    lowered = query.lower()
    if re.search(r"\b(?:percentage|percent|phần\s+trăm|%)\b", lowered):
        if metric_id and METRIC_SPEC_BY_ID[metric_id].preferred_unit == "PERCENT_CHANGE":
            preferred_unit = "PERCENT_CHANGE"
        else:
            preferred_unit = "PERCENT_LEVEL"
    elif re.search(r"\b(?:per\s+share|trên\s+mỗi\s+cổ\s+phiếu)\b", lowered):
        preferred_unit = "CURRENCY_PER_SHARE"
    elif re.search(r"(?:\$|\busd\b|\bbillion\b|\bmillion\b|tỷ\s+usd|triệu\s+usd|dollars?)", lowered):
        if preferred_unit != "CURRENCY_PER_SHARE":
            preferred_unit = "CURRENCY"

    return metric_id, scope.segment, preferred_unit


def infer_query_scope(query: str) -> ScopeQualifier:
    """Return full structured ScopeQualifier inferred strictly from full query text."""
    _metric_id, scope = _detect_metric_and_structured_scope(query, scan_past_periods=True)
    return scope


def infer_query_scope_kind(query: str) -> str | None:
    """Return 'consolidated', 'segment', or None inferred from query text."""
    return infer_query_scope(query).scope_kind


def _extract_metric_terms(clause: str) -> tuple[str, ...]:
    terms = [
        t
        for t in tokenize_bm25(clause)
        if len(t) > 2 and t not in _METRIC_STOPWORDS and not re.fullmatch(r"\d+(?:\.\d+)?", t)
    ]
    seen: list[str] = []
    for t in terms:
        if t not in seen:
            seen.append(t)
    return tuple(seen)


def _extract_time_basis(local_after: str, clause: str, sentence: str, meta: dict[str, Any] | None = None) -> str | None:
    for basis, pat in _TIME_BASIS_PATTERNS:
        if pat.search(local_after):
            return basis
    for basis, pat in _TIME_BASIS_PATTERNS:
        if pat.search(clause):
            return basis
    for basis, pat in _TIME_BASIS_PATTERNS:
        if pat.search(sentence):
            return basis
    if meta:
        fp = str(meta.get("fiscal_period") or "").upper()
        form = str(meta.get("form") or "").upper()
        if re.fullmatch(r"FY20\d{2}-Q[1-4]", fp) or form == "10-Q":
            return "quarterly"
        if re.fullmatch(r"FY20\d{2}", fp) or form == "10-K":
            return "annual"
    return None


def _is_respectively_second(clause: str, match_start: int) -> bool:
    if "respectively" not in clause.lower():
        return False
    before = clause[:match_start]
    if re.search(
        r"(?:[+\-\u2212]?(?:US\$|\$|USD\s+)?\s*\d[\d,.]*(?:\s*(?:billion|million|thousand))?(?:\s+(?:of|in)\s+net\s+(?:gains?|losses?))?|[+\-\u2212]?\d[\d,.]*\s*%)\s+and\s*$",
        before,
        re.IGNORECASE,
    ):
        return True
    return False


def extract_financial_claims(
    text: str,
    *,
    meta: Any = None,
) -> list[FinancialClaim]:
    """Extract structured financial claims from evidence or answer text.

    Strictly uses evidence text + filing metadata (`meta`); never borrows query scope.
    Malformed numeric tokens are never silently truncated into valid claims.
    """
    claims: list[FinancialClaim] = []
    if not text or not text.strip():
        return claims
    meta_dict = _meta_to_dict(meta)
    company = str(meta_dict.get("ticker")).upper() if meta_dict and meta_dict.get("ticker") else None
    fiscal_period = str(meta_dict.get("fiscal_period")) if meta_dict and meta_dict.get("fiscal_period") else None

    sentences = split_sentences_abbrev_safe(text) or [text.strip()]

    offset_cursor = 0
    for sent in sentences:
        sent_pos = text.find(sent, offset_cursor)
        if sent_pos == -1:
            sent_pos = offset_cursor
        offset_cursor = sent_pos + len(sent)

        sent_metric, sent_scope = _detect_metric_and_structured_scope(sent, meta=meta_dict)
        clauses = [c.strip() for c in _CLAUSE_SPLIT_RE.split(sent) if c.strip()]
        if not clauses:
            clauses = [sent]

        clause_cursor = 0
        for clause in clauses:
            c_rel = sent.find(clause, clause_cursor)
            if c_rel == -1:
                c_rel = clause_cursor
            clause_cursor = c_rel + len(clause)
            c_abs = sent_pos + c_rel

            c_metric, c_scope = _detect_metric_and_structured_scope(clause, meta=meta_dict)
            if c_metric is not None:
                eff_metric = c_metric
                eff_scope = c_scope
            else:
                eff_metric = sent_metric
                eff_scope = c_scope if c_scope.segment is not None else sent_scope
            metric_terms = _extract_metric_terms(clause)

            parsed_quantities, _malformed = scan_financial_quantities(clause)
            for pq in parsed_quantities:
                before = clause[max(0, pq.start - 50) : pq.start]
                after = clause[pq.end : min(len(clause), pq.end + 80)]
                local_window = clause[max(0, pq.start - 85) : min(len(clause), pq.end + 55)]
                post_value_tail = clause[pq.end : min(len(clause), pq.end + 75)]

                loc_metric, loc_scope = _detect_metric_and_structured_scope(
                    local_window,
                    meta=meta_dict,
                    post_value_text=post_value_tail,
                )
                if loc_metric is not None:
                    final_metric = loc_metric
                    final_scope = loc_scope
                else:
                    final_metric = eff_metric
                    if post_value_tail and final_metric not in {
                        "irs_tax_adjustment",
                        "guarantee_obligation",
                        "acquisition_price",
                        "repatriation_tax",
                        "senior_unsecured_notes",
                        "other_income_net",
                        "dividend_per_share",
                        "share_repurchases",
                    }:
                        pv_scope = _extract_post_phrase_scope(
                            post_value_tail,
                            extra_company_tokens=_company_tokens_from_meta(meta_dict),
                            allow_bare_of=False,
                        )
                        final_scope = _merge_scopes(eff_scope, pv_scope)
                    else:
                        final_scope = eff_scope

                percent_kind: str | None = None
                denominator = pq.denominator
                if pq.unit == "PERCENT":
                    if pq.denominator == "percentage_points":
                        percent_kind = "change"
                        denominator = "percentage_points"
                    elif final_metric == "revenue_growth" or re.search(r"\bgrowth\b", before, re.IGNORECASE):
                        percent_kind = "change"
                        denominator = "growth_rate"
                    elif _PCT_LEVEL_TO_RE.search(before):
                        percent_kind = "level"
                        denominator = "ratio"
                    elif _PCT_CHANGE_BEFORE_RE.search(before):
                        percent_kind = "change"
                        denominator = "growth_rate"
                    elif final_metric and METRIC_SPEC_BY_ID[final_metric].preferred_unit == "PERCENT_LEVEL":
                        percent_kind = "level"
                        denominator = "ratio"
                    elif re.search(r"^\s*to\s+[+\-\u2212(]?(?:US\$|\$|USD\s+)", after, re.IGNORECASE):
                        percent_kind = "change"
                        denominator = "growth_rate"
                    else:
                        percent_kind = "level"
                        denominator = "ratio"
                elif pq.unit == "BPS":
                    percent_kind = "change"
                    denominator = "bps"

                # Determine semantic value_kind (balance_at_date | flow_over_period | absolute_change | relative_change | percentage_point_change)
                if pq.unit == "BPS" or denominator == "percentage_points":
                    value_kind = "percentage_point_change"
                elif pq.unit == "PERCENT":
                    value_kind = "relative_change" if percent_kind == "change" else "flow_over_period"
                elif pq.value_kind_hint == "absolute_change":
                    value_kind = "absolute_change"
                else:
                    stock_or_flow = (
                        METRIC_SPEC_BY_ID[final_metric].stock_or_flow
                        if final_metric and final_metric in METRIC_SPEC_BY_ID
                        else "flow"
                    )
                    value_kind = "balance_at_date" if stock_or_flow == "stock" else "flow_over_period"

                is_prior = bool(_PRIOR_COMPARATIVE_RE.search(before)) or _is_respectively_second(clause, pq.start)
                if pq.currency is not None and re.search(r"\bfrom\s+$", before, re.IGNORECASE) and re.search(
                    r"\bto\s+[+\-\u2212(]?(?:US\$|\$|USD\s+)", after, re.IGNORECASE
                ):
                    is_prior = True
                is_subset = (
                    pq.currency is not None
                    and (bool(_SUBSET_CLAUSE_RE.search(before)) or bool(_SUBSET_CLAUSE_RE.search(after)))
                )

                time_basis = _extract_time_basis(after, clause, sent, meta=meta_dict)
                if (
                    pq.currency is not None
                    and final_metric
                    and METRIC_SPEC_BY_ID[final_metric].stock_or_flow == "stock"
                    and time_basis is None
                ):
                    time_basis = "point_in_time"

                claims.append(
                    FinancialClaim(
                        value=decimal_to_float(pq.signed_value),
                        unit=pq.unit,
                        scale=pq.scale,
                        unit_key=pq.unit_key,
                        denominator=denominator,
                        percent_kind=percent_kind,
                        metric_id=final_metric,
                        segment=final_scope.segment,
                        metric_terms=metric_terms,
                        time_basis=time_basis,
                        is_comparative_prior=is_prior,
                        is_subset_clause=is_subset,
                        clause_text=clause,
                        raw_match=pq.raw_text,
                        start=c_abs + pq.start,
                        end=c_abs + pq.end,
                        scope_kind=final_scope.scope_kind,
                        is_ambiguous=pq.is_ambiguous,
                        decimal_value=pq.signed_value,
                        canonical_value=pq.canonical_value,
                        currency=pq.currency,
                        numeric_sign=pq.numeric_sign,
                        linguistic_direction=pq.linguistic_direction,
                        company=company,
                        fiscal_period=fiscal_period,
                        business_segment=final_scope.business_segment,
                        product_category=final_scope.product_category,
                        geographic_scope=final_scope.geographic_scope,
                        consolidated_scope=final_scope.consolidated_scope,
                        verification_state=pq.verification_state,
                        certainty_kind=pq.certainty_kind,
                        value_kind=value_kind,
                    )
                )

    return claims
