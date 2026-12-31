"""Backward-compatible facade for Phase 3 RAG financial parsing, claims, and verified comparisons."""
from __future__ import annotations

from .financial_claims import (
    FinancialClaim,
    METRIC_SPEC_BY_ID,
    METRIC_SPECS,
    MetricSpec,
    ScopeQualifier,
    extract_financial_claims,
    infer_query_metric,
    infer_query_scope,
    infer_query_scope_kind,
    is_quantitative_query,
)
from .financial_comparison import (
    compute_verified_delta,
    select_primary_claim,
    verify_claims_compatible,
)
from .financial_numbers import (
    MalformedNumericToken,
    ParsedQuantity,
    SCALE_MAP,
    SCALE_MULTIPLIERS,
    SUPPORTED_ARITHMETIC_CURRENCIES,
    decimal_to_float,
    format_exact_decimal,
    normalize_decimal_zero,
    round_decimal_financial,
    scan_financial_quantities,
    validate_and_parse_numeric_token,
)

__all__ = [
    "FinancialClaim",
    "METRIC_SPECS",
    "METRIC_SPEC_BY_ID",
    "MalformedNumericToken",
    "MetricSpec",
    "ParsedQuantity",
    "SCALE_MAP",
    "SCALE_MULTIPLIERS",
    "SUPPORTED_ARITHMETIC_CURRENCIES",
    "ScopeQualifier",
    "compute_verified_delta",
    "decimal_to_float",
    "extract_financial_claims",
    "format_exact_decimal",
    "infer_query_metric",
    "infer_query_scope",
    "infer_query_scope_kind",
    "is_quantitative_query",
    "normalize_decimal_zero",
    "round_decimal_financial",
    "scan_financial_quantities",
    "select_primary_claim",
    "validate_and_parse_numeric_token",
    "verify_claims_compatible",
]
