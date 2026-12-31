"""Validate the occurrence and economic period of a public financial claim."""
from dataclasses import replace
from datetime import date
import re

from .financial_claims import FinancialClaim, extract_financial_claims, split_sentences_abbrev_safe
from .financial_numbers import SUPPORTED_ARITHMETIC_CURRENCIES
from .models import Chunk


MONTHS = (
    "january", "february", "march", "april", "may", "june",
    "july", "august", "september", "october", "november", "december",
)
MONTH_NUMBER = {name: i for i, name in enumerate(MONTHS, 1)}
MONTH_NUMBER.update({name[:3]: i for i, name in enumerate(MONTHS, 1)})
MONTH_NUMBER["sept"] = 9
MONTH = "|".join(sorted(MONTH_NUMBER, key=len, reverse=True))
YEAR = r"(?:19|20)\d{2}"
QUARTER = r"first|second|third|fourth"
PERIOD = re.compile(
    rf"\b(?:(?P<iso>{YEAR}-\d{{2}}-\d{{2}})|"
    rf"(?P<slash>\d{{1,2}}[/-]\d{{1,2}}[/-]{YEAR})|"
    rf"(?P<month>{MONTH})\.?(?:\s+(?P<day>\d{{1,2}}),?)?\s+(?P<year>{YEAR})|"
    rf"(?P<day_first>\d{{1,2}})\s+(?P<month_second>{MONTH})\.?\s+(?P<year_last>{YEAR})|"
    rf"(?P<quarter_first>Q(?P<quarter_no>[1-4])\s+(?:FY\s*|fiscal\s+(?:year\s+)?)(?P<q_year>{YEAR}))|"
    rf"(?P<ordinal>{QUARTER})\s+quarter\s+of\s+(?:fiscal\s+(?:year\s+)?)?(?P<quarter_year>{YEAR})|"
    rf"(?P<fiscal>FY\s*{YEAR}(?:-?Q[1-4])?|fiscal\s+(?:year\s+)?{YEAR})|"
    rf"(?P<calendar>(?:calendar\s+(?:year\s+)?|year\s+)(?P<calendar_year>{YEAR}))|"
    rf"(?P<localized>\d{{1,2}}\s+(?:juin|juillet|janvier|février|mars|avril|mai|août|septembre|octobre|novembre|décembre|tháng\s+\d{{1,2}})\s+(?:năm\s+)?{YEAR})|"
    rf"(?P<bare_year>{YEAR}))\b", re.I,
)
ECONOMIC_CUE = re.compile(
    r"\b(?:as of|as at|at|on|in|for|during|ended|ending|through|since|from|prior|previous|last)\s*$", re.I,
)
FILING_CUE = re.compile(
    r"\b(?:filed|filing date|published|publication date|cutoff|dated)\s+(?:(?:on|in|of|was|is|as of)\s+)*$", re.I,
)
RELATIVE_PERIOD = re.compile(
    r"\b(?:prior|previous|last)\s+(?:(?:fiscal|calendar|reporting)\s+)?(?:quarter|year|period|month)\b", re.I,
)
EXPLICIT_PERIOD = re.compile(
    r"\b(?:as of|as at|ended|ending|through|since)\s+(?:the\s+)?"
    r"(?=\d|[A-Z]|fiscal|year|quarter|month|end|prior|previous|last)", re.I,
)
PARTIAL_DATE = re.compile(rf"\b(?:at|on|in|during)\s+(?:{MONTH})\b", re.I)
CASH_BALANCE = re.compile(r"\bcash(?:,?\s+and)?\s+cash\s+equivalents\b", re.I)
DAY_ROLE = re.compile(r"\b(?:on|at)\s*$", re.I)
DATE_CONTINUATION = re.compile(r"\s*(?:,|and|or|to|through|versus|vs\.?)\s*", re.I)
DURATION = re.compile(
    r"\b(?:(?P<count>\d+|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen)"
    r"[ -]+(?P<unit>days?|weeks?|months?|years?|quarters?)|"
    r"(?P<short>(?:first|second)\s+half|half[ -]year|month|week|day)|"
    r"(?P<annual>full[ -]year|fiscal\s+year|calendar\s+year|year)|"
    r"(?P<quarter>(?:first|second|third|fourth|fiscal)\s+quarter|quarter))\s+"
    r"(?:period\s+)?(?=ended\b|ending\b|of\b|through\b|to\b|in\b)", re.I,
)
YTD_OR_ROLLING = re.compile(r"\b(?:year[ -]to[ -]date|YTD|TTM|rolling|trailing)\b", re.I)
OPENING_OR_CLOSING = re.compile(
    r"\b(?:beginning|start|opening)\s+(?:of\b|balance\b|cash\b)|"
    r"\b(?:last|prior|previous)\s+(?:fiscal\s+)?(?:year|quarter)[ -]end\b|"
    r"\b(?:year|quarter)[ -]end\b", re.I,
)
HEADING_DATE = re.compile(r"\b(?:balance[s]?|as of|as at|ended|ending|through|"
                          r"fiscal|quarter|month|week|year)\b", re.I)
POINT_ROLE = re.compile(r"\b(?:as\s+of|as\s+at|at|on)\s*$", re.I)
FISCAL_LABEL = re.compile(r"\bFY\s*20\d{2}(?:-?Q[1-4])?\b|\bfiscal\s+(?:year\s+)?20\d{2}\b", re.I)
NUMBER_WORDS = {"three": 3, "twelve": 12}
# A code adjoining a symbol can be overlooked when the shared scanner starts
# at the symbol. Inspect the immediately adjoining text in the intact source.
CURRENCY_CODE = r"(?:USD|CAD|AUD|EUR|GBP|JPY|NZD|HKD|SGD|CHF|CNY|RMB|[A-Z]{3})"
CODE_BEFORE = re.compile(rf"(?<!\w)({CURRENCY_CODE})[\s(+\-−–]*$", re.ASCII)
CODE_AFTER = re.compile(rf"^[\s()]*({CURRENCY_CODE})(?!\w)", re.ASCII)
KNOWN_CODES = re.compile(r"\b(?:USD|CAD|AUD|EUR|GBP|JPY|NZD|HKD|SGD|CHF|CNY|RMB)\b", re.I)
EVENT_VERBS = {
    "senior_unsecured_notes": re.compile(r"\b(?:issued|sold)\b", re.I),
    "acquisition_price": re.compile(r"\b(?:agreement to acquire|agreed to acquire|completed the acquisition)\b", re.I),
    "dividend_per_share": re.compile(r"\b(?:announced|declared)\b", re.I),
    "guarantee_obligation": re.compile(r"\bobligation\s+capped\s+at\b", re.I),
    "irs_tax_adjustment": re.compile(r"\bIRS\s+is\s+seeking\b", re.I),
}
REPORT_HIGHLIGHTS = re.compile(r"^\s*highlights from (.*?)\s+compared with .*?\s+included:\s*", re.I)


def _period_matches(match: re.Match, chunk: Chunk, *, balance: bool, context: str) -> bool:
    if match["iso"]:
        return date.fromisoformat(match["iso"]) == date.fromisoformat(chunk.period_end)
    if match["slash"]:
        # The filing metadata cannot disambiguate US and international numeric date formats.
        return False
    if match["month"] or match["month_second"]:
        month = MONTH_NUMBER[(match["month"] or match["month_second"]).lower()]
        day = match["day"] or match["day_first"]
        year = match["year"] or match["year_last"]
        return day is not None and date(int(year), month, int(day)).isoformat() == chunk.period_end
    if match["quarter_first"]:
        return not balance and chunk.fiscal_period == f"FY{match['q_year']}-Q{match['quarter_no']}"
    if match["ordinal"]:
        quarter = QUARTER.split("|").index(match["ordinal"].lower()) + 1
        return not balance and chunk.fiscal_period == f"FY{match['quarter_year']}-Q{quarter}"
    if match["fiscal"]:
        label = re.sub(r"^(?:fiscal(?:\s+year)?)\s+", "FY", match["fiscal"], flags=re.I)
        label = re.sub(r"(?<=\d)Q", "-Q", label.replace(" ", "").upper())
        return label == chunk.fiscal_period and (
            not balance or re.search(r"\bend\b|\bclose\b", context, re.I) is not None
        )
    if match["calendar"]:
        return (not balance and "-Q" not in chunk.fiscal_period
                and chunk.period_end == f"{match['calendar_year']}-12-31"
                and match["calendar"].lower().startswith("calendar"))
    # Calendar year alone cannot name a balance date or a fiscal flow.
    return False


def _currency_matches(text: str, claim: FinancialClaim) -> bool:
    if claim.currency is None:
        return True
    if claim.currency not in SUPPORTED_ARITHMETIC_CURRENCIES:
        return False
    left, right = text[:claim.start], text[claim.end:]
    # Normalize only recognized codes so ordinary prose is left intact.
    left = KNOWN_CODES.sub(lambda match: match[0].upper(), left)
    right = KNOWN_CODES.sub(lambda match: match[0].upper(), right)
    codes = (CODE_BEFORE.search(left), CODE_AFTER.match(right))
    return all(code is None or code[1] == claim.currency for code in codes)


def _duration_matches(
    context: str, chunk: Chunk, claim: FinancialClaim, *, balance: bool,
    point_date: bool, single: bool, named_period: bool,
) -> bool:
    durations = list(DURATION.finditer(context))
    expected = 3 if "-Q" in chunk.fiscal_period else 12
    for duration in durations:
        if single and not re.match(r"ended\b", context[duration.end():], re.I):
            continue
        count, unit = duration["count"], duration["unit"]
        if duration["annual"]:
            months = 12
        elif duration["quarter"]:
            months = 3
        elif unit and unit.lower().startswith("month"):
            months = int(count) if count.isdigit() else NUMBER_WORDS.get(count.lower())
        elif unit and unit.lower().startswith("year") and count.lower() in {"one", "1"}:
            months = 12
        else:
            months = None
        if balance or months != expected:
            return False
    if balance or single:
        return True
    if YTD_OR_ROLLING.search(context):
        return False
    if point_date:
        # A published margin level can be reported at the fiscal endpoint.
        # An amount accumulated over time needs an explicit flow period.
        return claim.unit == "PERCENT" and claim.percent_kind == "level" and not durations
    return bool(durations or named_period)


def _leading_context(
    text: str, sentences: list[str], sentence_index: int, start: int, left: int,
    claims: list[FinancialClaim], subheading: str,
) -> str:
    """Collect adjacent, amount-free headers without inheriting another amount's date."""
    headings = []
    prefix = text[start:left].rstrip(" ;\n\r")
    if prefix and not any(start <= item.start < left for item in claims):
        headings.append(prefix)
    if sentence_index:
        previous = sentences[sentence_index - 1]
        previous_start = text.rfind(previous, 0, start)
        if not any(previous_start <= item.start < start for item in claims):
            headings.append(previous)
    headings.append(subheading)
    relevant = []
    for heading in headings:
        if REPORT_HIGHLIGHTS.match(heading) or FILING_CUE.search(heading) or not (
            HEADING_DATE.search(heading) or PERIOD.fullmatch(heading.strip(" .:;"))
        ):
            continue
        if PERIOD.search(heading) or OPENING_OR_CLOSING.search(heading) or DURATION.search(heading):
            relevant.append(heading)
    return " ; ".join(relevant)


def source_claim(chunk: Chunk, selected: FinancialClaim, quote_start: int, *, single: bool = False) -> FinancialClaim | None:
    """Find the selected occurrence and verify its semantics against intact source text."""
    start = quote_start + selected.start
    end = quote_start + selected.end
    claims = extract_financial_claims(chunk.text, meta=chunk)
    for claim in claims:
        if (claim.start, claim.end) != (start, end):
            continue
        in_quote = replace(claim, start=selected.start, end=selected.end,
                           clause_text=selected.clause_text, metric_terms=selected.metric_terms)
        if (in_quote == selected and _currency_matches(chunk.text, claim)
                and _aligned_period(chunk, claim, claims, single=single)):
            return claim
    return None


def _aligned_period(chunk: Chunk, claim: FinancialClaim, claims: list[FinancialClaim], *, single: bool) -> bool:
    if claim.is_comparative_prior:
        return False
    cursor = 0
    sentences = split_sentences_abbrev_safe(chunk.text)
    for sentence_index, sentence in enumerate(sentences):
        start = chunk.text.index(sentence, cursor)
        cursor = start + len(sentence)
        if start <= claim.start < cursor:
            break
    else:
        return False

    # Separate independent statements before looking for date ownership.
    left = max(chunk.text.rfind(separator, start, claim.start) for separator in ";\n") + 1
    left = max(start, left)
    right = min((pos for sep in ";\n" if (pos := chunk.text.find(sep, claim.end, cursor)) >= 0),
                default=cursor)
    local = chunk.text[left:right]
    event_verb = EVENT_VERBS.get(claim.metric_id)
    if single and event_verb and event_verb.search(chunk.text[left:claim.start]):
        # The filing can describe a transaction or announcement outside its balance date.
        return not RELATIVE_PERIOD.search(chunk.text[left:claim.start])
    heading = _leading_context(chunk.text, sentences, sentence_index, start, left, claims, chunk.subheading)
    highlights = REPORT_HIGHLIGHTS.match(chunk.text)
    if highlights and highlights.end() <= claim.start:
        left = max(left, highlights.end())
        local = chunk.text[left:right]
    else:
        highlights = REPORT_HIGHLIGHTS.match(chunk.subheading)
    if highlights:
        period = PERIOD.search(highlights[1])
        if period is None or not _period_matches(period, chunk, balance=False, context=highlights[1]):
            return False
    balance = claim.value_kind == "balance_at_date" or (
        claim.metric_id is None and claim.currency is not None and CASH_BALANCE.search(claim.clause_text)
    )
    amounts = [item for item in claims if left <= item.start < right]
    side = amounts.index(claim)
    dates = []
    previous = None
    for match in PERIOD.finditer(local):
        # Avoid interpreting a digit sequence inside a financial amount as a year.
        if any(item.start <= left + match.start() < item.end for item in amounts):
            continue
        before = local[:match.start()]
        if FILING_CUE.search(before):
            previous = None
            continue
        if (match.lastgroup != "bare_year" or ECONOMIC_CUE.search(before)
                or re.match(r"\s*\)", local[match.end():]) and before.rstrip().endswith("(")
                or (previous and DATE_CONTINUATION.fullmatch(local[previous.end():match.start()]))):
            dates.append(match)
            previous = match

    if dates and re.search(r"\brespectively\b", local, re.I):
        if len(dates) != len(amounts) or dates[0].start() < amounts[-1].end - left:
            return False
        dates = [dates[side]]
    else:
        # An introductory time phrase applies to the clause. A trailing phrase
        # belongs to the preceding amount, up to the next financial occurrence.
        next_start = amounts[side + 1].start - left if side + 1 < len(amounts) else len(local)
        own = [item for item in dates if item.start() < amounts[0].start - left
               or claim.end - left <= item.start() < next_start]
        if dates and not own and balance:
            return False
        dates = own

    before_amount = local[:amounts[0].start - left]
    after_amount = local[claim.end - left:amounts[side + 1].start - left if side + 1 < len(amounts) else len(local)]
    context = before_amount + " " + after_amount
    # Filing/publication dates in a header do not describe the amount.
    header_dates = [match for match in PERIOD.finditer(heading) if not FILING_CUE.search(heading[:match.start()])]
    if header_dates:
        dates = [*dates, *header_dates]
    if heading and (header_dates or not PERIOD.search(heading)):
        context = heading + " ; " + context

    if RELATIVE_PERIOD.search(context):
        return False
    opening_or_closing = OPENING_OR_CLOSING.search(context)
    if opening_or_closing and (not dates or not balance or re.match(r"beginning|start|opening", opening_or_closing[0], re.I)):
        return False
    if not dates and ((balance and not highlights) or EXPLICIT_PERIOD.search(context) or PARTIAL_DATE.search(context)):
        return False
    if not all(_period_matches(match, chunk, balance=balance, context=context) for match in dates):
        return False
    point_date = any(POINT_ROLE.search(match.string[:match.start()]) for match in dates)
    if not balance and any(DAY_ROLE.search(match.string[:match.start()]) for match in dates):
        return False
    return _duration_matches(
        context, chunk, claim, balance=balance, point_date=point_date, single=single,
        named_period=bool(highlights or FISCAL_LABEL.search(context) or any(match["ordinal"] or match["quarter_first"] for match in dates)),
    )
