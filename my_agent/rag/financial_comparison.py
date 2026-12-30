"""Verified financial claim selection, compatibility validation, and exact Decimal delta arithmetic."""
from __future__ import annotations

from decimal import Decimal
import re
from typing import Any

from .financial_claims import (
    FinancialClaim,
    METRIC_SPEC_BY_ID,
    _extract_metric_terms,
    _meta_to_dict,
    extract_financial_claims,
    infer_query_metric,
    infer_query_scope,
)
from .financial_numbers import (
    SUPPORTED_ARITHMETIC_CURRENCIES,
    decimal_to_float,
    format_exact_decimal,
    normalize_decimal_zero,
    round_decimal_financial,
    scan_financial_quantities,
)

_CHANGE_VALUE_KINDS: frozenset[str] = frozenset({
    "absolute_change",
    "relative_change",
    "percentage_point_change",
})
_LEVEL_VALUE_KINDS: frozenset[str] = frozenset({
    "balance_at_date",
    "flow_over_period",
})


def _expected_time_basis_from_meta(meta: dict[str, Any] | None) -> str | None:
    if not meta:
        return None
    fp = str(meta.get("fiscal_period") or "").upper()
    form = str(meta.get("form") or "").upper()
    if re.fullmatch(r"FY20\d{2}-Q[1-4]", fp) or form == "10-Q":
        return "quarterly"
    if re.fullmatch(r"FY20\d{2}", fp) or form == "10-K":
        return "annual"
    return None


def _claim_matches_unit_preference(claim: FinancialClaim, preferred_unit: str | None) -> bool:
    if not preferred_unit:
        return True
    if preferred_unit == "CURRENCY":
        return claim.currency is not None and claim.denominator != "per_share"
    if preferred_unit == "CURRENCY_PER_SHARE":
        return claim.currency is not None and claim.denominator == "per_share"
    if preferred_unit == "PERCENT_LEVEL":
        return claim.unit == "PERCENT" and claim.percent_kind == "level"
    if preferred_unit == "PERCENT_CHANGE":
        return claim.unit == "PERCENT" and claim.percent_kind == "change"
    return True


def _query_expects_change(query: str | None, target_metric: str | None, target_unit: str | None) -> bool:
    if target_unit == "PERCENT_CHANGE" or target_metric == "revenue_growth":
        return True
    if not query:
        return False
    return bool(re.search(r"\b(?:growth\s+rate|rate\s+of\s+change|percentage\s+growth|yoy\s+growth|qoq\s+growth)\b", query, re.IGNORECASE))


def select_primary_claim(
    text: str,
    *,
    query: str | None = None,
    meta: Any = None,
    require_exact_scalar: bool = False,
) -> tuple[FinancialClaim | None, str | None]:
    """Select the single verifiable financial claim from text for the query/period.

    Fails closed when missing, malformed, qualitative-only, metric-mismatched,
    segment/scope-mismatched, ambiguous (ranges / +/- / bounds / sign contradictions),
    or conflicting. When `require_exact_scalar=True`, also requires `certainty_kind == 'exact_scalar'`
    and a supported arithmetic currency.
    """
    meta_dict = _meta_to_dict(meta)
    claims = extract_financial_claims(text, meta=meta_dict)
    if not claims:
        _, malformed = scan_financial_quantities(text)
        if malformed:
            return None, f"malformed_numeric_token:{malformed[0].reason}"
        return None, "no_quantitative_value"

    target_metric: str | None = None
    target_segment: str | None = None
    target_unit: str | None = None
    target_scope_kind: str | None = None
    if query:
        target_metric, target_segment, target_unit = infer_query_metric(query)
        target_scope = infer_query_scope(query)
        target_scope_kind = target_scope.scope_kind

    candidates = list(claims)

    # 1. Metric filter (strict when query specifies a canonical metric).
    if target_metric:
        metric_matched = [c for c in candidates if c.metric_id == target_metric]
        if not metric_matched:
            return None, f"metric_mismatch:expected_{target_metric}"
        candidates = metric_matched

    # 2. Strict segment/scope verification (fail closed: missing/company-wide NEVER satisfies a segment-specific query!).
    if target_segment is not None:
        seg_matched = [c for c in candidates if c.segment == target_segment]
        if not seg_matched:
            return None, f"segment_mismatch:expected_{target_segment}"
        candidates = seg_matched
    elif target_scope_kind == "consolidated":
        cons_matched = [c for c in candidates if c.segment is None]
        if not cons_matched:
            return None, "segment_mismatch:expected_consolidated"
        candidates = cons_matched

    # 3. Unit preference filter.
    if target_unit:
        unit_matched = [c for c in candidates if _claim_matches_unit_preference(c, target_unit)]
        if not unit_matched:
            return None, f"unit_mismatch:expected_{target_unit}"
        candidates = unit_matched

    # 4. Reject ambiguous numeric expressions (ranges, +/- uncertainty, bounds, sign/direction contradictions).
    if all(c.is_ambiguous for c in candidates):
        state = candidates[0].verification_state
        return None, state if state != "verified" else f"ambiguous_{candidates[0].certainty_kind}"
    non_ambig = [c for c in candidates if not c.is_ambiguous]
    if non_ambig:
        candidates = non_ambig

    # 4b. When exact scalar is required (e.g. verified arithmetic), reject approximate/non-exact scalars and unsupported currencies.
    if require_exact_scalar:
        exact_only = [c for c in candidates if c.certainty_kind == "exact_scalar"]
        if not exact_only:
            return None, f"non_exact_certainty:{candidates[0].certainty_kind}"
        candidates = exact_only
        supported_curr = [
            c for c in candidates
            if c.currency is None or c.currency in SUPPORTED_ARITHMETIC_CURRENCIES
        ]
        if not supported_curr:
            return None, f"unsupported_currency:{candidates[0].currency}"
        candidates = supported_curr

    # 5. Prefer level over change when query asks for a metric level (e.g. "Cash from operations increased $46.8B to $182.9B").
    expects_change = _query_expects_change(query, target_metric, target_unit)
    if not expects_change:
        level_only = [c for c in candidates if c.value_kind in _LEVEL_VALUE_KINDS]
        if level_only:
            candidates = level_only
        elif query and require_exact_scalar and all(c.value_kind in _CHANGE_VALUE_KINDS for c in candidates):
            return None, f"value_kind_mismatch:expected_level_got_{candidates[0].value_kind}"

    # 6. Prefer non-comparative-prior and non-subset claims.
    non_prior = [c for c in candidates if not c.is_comparative_prior]
    if non_prior:
        candidates = non_prior

    non_subset = [c for c in candidates if not c.is_subset_clause]
    if non_subset:
        candidates = non_subset

    # 7. Prefer claims matching filing time basis when multiple sub-period numbers appear together.
    exp_basis = _expected_time_basis_from_meta(meta_dict)
    if exp_basis and len(candidates) > 1:
        basis_matched = [c for c in candidates if c.time_basis == exp_basis]
        if basis_matched:
            candidates = basis_matched

    # 8. Tie-break ONLY when one candidate has strictly greater query metric-term overlap.
    if len(candidates) > 1 and query:
        q_terms = set(_extract_metric_terms(query))
        if q_terms:
            scored = [(len(q_terms & set(c.metric_terms)), -c.start, c) for c in candidates]
            scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
            if scored[0][0] > scored[1][0]:
                return scored[0][2], None

    if len(candidates) == 1:
        return candidates[0], None

    distinct_vals = {
        (
            c.decimal_value if c.decimal_value is not None else c.value,
            c.unit_key,
            c.percent_kind,
            c.metric_id,
            c.segment,
            c.value_kind,
        )
        for c in candidates
    }
    if len(distinct_vals) == 1:
        return candidates[0], None

    return None, "ambiguous_multiple_values"


def verify_claims_compatible(
    claim_a: FinancialClaim,
    claim_b: FinancialClaim,
    *,
    meta_a: dict[str, Any] | None = None,
    meta_b: dict[str, Any] | None = None,
) -> tuple[bool, str | None]:
    """Verify two financial claims are strictly comparable across certainty, value kind (level vs change),
    company, period, metric, scope/segment, supported currency, unit, scale, denominator, percentage kind,
    and time basis. Fails closed on any ambiguity or mismatch."""
    # 0. Reject ambiguous / unverified / non-exact-scalar claims.
    if claim_a.is_ambiguous or claim_b.is_ambiguous:
        return False, "ambiguous_numeric_expression"
    if claim_a.certainty_kind != "exact_scalar" or claim_b.certainty_kind != "exact_scalar":
        return False, f"non_exact_certainty:{claim_a.certainty_kind}_vs_{claim_b.certainty_kind}"
    if claim_a.verification_state != "verified" or claim_b.verification_state != "verified":
        return False, f"unverified_claim:{claim_a.verification_state}_vs_{claim_b.verification_state}"

    # 0b. Level vs change semantic basis check (NEVER compare a change like "fell by $10M" with a level "was $5M"!).
    if claim_a.value_kind != claim_b.value_kind:
        # Allow balance_at_date vs balance_at_date, flow_over_period vs flow_over_period; reject level vs change!
        return False, f"value_kind_mismatch:{claim_a.value_kind}_vs_{claim_b.value_kind}"

    # 1. Company & distinct period checks.
    if meta_a and meta_b:
        t_a = str(meta_a.get("ticker") or "").upper()
        t_b = str(meta_b.get("ticker") or "").upper()
        if t_a and t_b and t_a != t_b:
            return False, f"company_mismatch:{t_a}_vs_{t_b}"
        p_a = str(meta_a.get("fiscal_period") or "").upper()
        p_b = str(meta_b.get("fiscal_period") or "").upper()
        if p_a and p_b and p_a == p_b:
            return False, f"identical_period:{p_a}"

    # 2. Currency (must be supported if present), unit, scale, denominator, and percentage-kind checks.
    if claim_a.currency is not None and claim_a.currency not in SUPPORTED_ARITHMETIC_CURRENCIES:
        return False, f"unsupported_currency:{claim_a.currency}"
    if claim_b.currency is not None and claim_b.currency not in SUPPORTED_ARITHMETIC_CURRENCIES:
        return False, f"unsupported_currency:{claim_b.currency}"
    if claim_a.currency != claim_b.currency:
        return False, f"currency_mismatch:{claim_a.currency}_vs_{claim_b.currency}"
    if claim_a.unit != claim_b.unit:
        return False, f"unit_mismatch:{claim_a.unit}_vs_{claim_b.unit}"
    if claim_a.scale != claim_b.scale:
        return False, f"scale_mismatch:{claim_a.scale}_vs_{claim_b.scale}"
    if claim_a.denominator != claim_b.denominator:
        return False, f"denominator_mismatch:{claim_a.denominator}_vs_{claim_b.denominator}"
    if claim_a.percent_kind != claim_b.percent_kind:
        return False, f"percent_kind_mismatch:{claim_a.percent_kind}_vs_{claim_b.percent_kind}"

    # 3. Metric identity AND strict multi-dimensional scope equality.
    if claim_a.metric_id is not None or claim_b.metric_id is not None:
        if claim_a.metric_id != claim_b.metric_id:
            return False, f"metric_mismatch:{claim_a.metric_id}_vs_{claim_b.metric_id}"
    else:
        terms_a = set(claim_a.metric_terms)
        terms_b = set(claim_b.metric_terms)
        if not terms_a or not terms_b or not (terms_a & terms_b):
            return False, "unverified_metric_identity"

    if (
        claim_a.segment != claim_b.segment
        or claim_a.business_segment != claim_b.business_segment
        or claim_a.product_category != claim_b.product_category
        or claim_a.geographic_scope != claim_b.geographic_scope
    ):
        sa = claim_a.segment or claim_a.consolidated_scope
        sb = claim_b.segment or claim_b.consolidated_scope
        return False, f"segment_mismatch:{sa}_vs_{sb}"

    # 4. Time basis check (flow/rate metrics must share time basis; stock balances may span 10-K & 10-Q).
    stock_or_flow = (
        METRIC_SPEC_BY_ID[claim_a.metric_id].stock_or_flow
        if claim_a.metric_id and claim_a.metric_id in METRIC_SPEC_BY_ID
        else "flow"
    )
    if stock_or_flow == "flow":
        if claim_a.time_basis and claim_b.time_basis and claim_a.time_basis != claim_b.time_basis:
            return False, f"time_basis_mismatch:{claim_a.time_basis}_vs_{claim_b.time_basis}"

    return True, None


def _claim_decimal(claim: FinancialClaim) -> Decimal:
    if claim.decimal_value is not None:
        return normalize_decimal_zero(claim.decimal_value)
    return normalize_decimal_zero(Decimal(str(claim.value)))


def compute_verified_delta(
    quote_a: str,
    quote_b: str,
    *,
    query: str | None = None,
    meta_a: Any = None,
    meta_b: Any = None,
) -> dict[str, Any] | None:
    """Compute exact Decimal difference (B minus A) ONLY when certainty, value kind, metric,
    scope/segment, supported currency, unit, scale, denominator, company, period, and time basis
    are all verified compatible.

    Precision & serialization contract:
      - Raw operands and `delta = dec_b - dec_a` are computed in EXACT Decimal without rounding
        and serialized losslessly in `value_a_exact`, `value_b_exact`, and `delta_exact`.
      - Derived `relative_percent_change` uses `ROUND_HALF_UP` to 2 decimal places ONLY when
        currency claim has strictly positive base (`dec_a > 0`), stored in both
        `relative_percent_change_exact` and float `relative_percent_change`.
      - Float fields (`value_a`, `value_b`, `delta`) are retained for backward compatibility only;
        rendering and independent verification MUST read the exact string fields.
    """
    ma = _meta_to_dict(meta_a)
    mb = _meta_to_dict(meta_b)

    claim_a, _err_a = select_primary_claim(quote_a, query=query, meta=ma, require_exact_scalar=True)
    claim_b, _err_b = select_primary_claim(quote_b, query=query, meta=mb, require_exact_scalar=True)
    if claim_a is None or claim_b is None:
        return None

    ok, _reason = verify_claims_compatible(claim_a, claim_b, meta_a=ma, meta_b=mb)
    if not ok:
        return None

    dec_a = _claim_decimal(claim_a)
    dec_b = _claim_decimal(claim_b)
    # Exact Decimal subtraction: NEVER quantize away significant fractional digits!
    dec_delta = normalize_decimal_zero(dec_b - dec_a)

    delta_unit = "percentage_points" if claim_a.unit == "PERCENT" else claim_a.unit_key

    result: dict[str, Any] = {
        "value_a": decimal_to_float(dec_a),
        "value_b": decimal_to_float(dec_b),
        "value_a_exact": format_exact_decimal(dec_a),
        "value_b_exact": format_exact_decimal(dec_b),
        "unit": claim_a.unit_key,
        "currency": claim_a.currency,
        "scale": claim_a.scale,
        "denominator": claim_a.denominator,
        "percent_kind": claim_a.percent_kind,
        "value_kind": claim_a.value_kind,
        "certainty_kind": claim_a.certainty_kind,
        "metric": claim_a.metric_id,
        "segment": claim_a.segment,
        "scope_kind": claim_a.scope_kind,
        "consolidated_scope": claim_a.consolidated_scope,
        "time_basis": claim_a.time_basis,
        "delta": decimal_to_float(dec_delta),
        "delta_exact": format_exact_decimal(dec_delta),
        "delta_unit": delta_unit,
        "direction": "period_b_minus_period_a",
    }
    if ma and ma.get("fiscal_period"):
        result["period_a"] = ma["fiscal_period"]
    if mb and mb.get("fiscal_period"):
        result["period_b"] = mb["fiscal_period"]

    if claim_a.currency is not None and dec_a > Decimal("0"):
        rel_pct = round_decimal_financial(((dec_b - dec_a) / dec_a) * Decimal("100"), places=2)
        result["relative_percent_change"] = decimal_to_float(rel_pct)
        result["relative_percent_change_exact"] = format_exact_decimal(rel_pct)

    return result
