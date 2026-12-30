"""Deterministic exact-Decimal renderer for StructuredAnswer (`phase3b-answer-v1`)."""
from __future__ import annotations

from decimal import Decimal

from .answer_contract import EvidenceRef, StructuredAnswer, StructuredComparison
from .financial_numbers import format_exact_decimal

ADVICE_DISCLAIMER = "Extractive filing evidence only. Not investment advice."


def format_evidence_ref_source_line(ref: EvidenceRef) -> str:
    page_part = f", page {ref.page}" if ref.page is not None else ""
    anchor_part = f"#{ref.anchor}" if ref.anchor else ""
    return (
        f"[{ref.chunk_id}] {ref.ticker} {ref.form} "
        f"{ref.fiscal_period} (period_end={ref.period_end}, filed={ref.filing_date}) | "
        f"{ref.section} > {ref.subheading}{page_part} | "
        f"{ref.source_url}{anchor_part}"
    )


def render_verified_difference_line(comp: StructuredComparison) -> str:
    """Render canonical Verified difference line strictly from exact Decimal strings (NEVER float/:g!)."""
    delta_str = format_exact_decimal(Decimal(comp.delta_exact), signed=True)
    op_a_str = format_exact_decimal(Decimal(comp.operand_a.exact_value), signed=False)
    op_b_str = format_exact_decimal(Decimal(comp.operand_b.exact_value), signed=False)
    return (
        f"- Verified difference ({comp.period_b} minus {comp.period_a}): "
        f"{delta_str} {comp.delta_unit} "
        f"({op_a_str} -> {op_b_str} {comp.operand_a.unit_key})"
    )


def render_structured_answer(structured: StructuredAnswer) -> str:
    """Deterministically render user-facing answer strictly from a StructuredAnswer object.

    Guarantees:
      - Introduces zero unbacked claims or numbers outside `structured`.
      - Preserves full exact Decimal precision for all financial operands and deltas.
      - Maintains canonical backward-compatible formatting for CLI and evaluator consumers.
    """
    if structured.status in {"refused", "clarify"} or structured.answer_type in {"refusal", "clarification"}:
        if structured.message:
            return structured.message
        if structured.status == "clarify":
            return f"Clarification needed ({structured.refusal_reason or 'ambiguous_query'})."
        return f"Refused ({structured.refusal_reason or 'insufficient_evidence'})."

    if structured.answer_type == "two_period_comparison":
        if len(structured.evidence_refs) < 2:
            raise ValueError("two_period_comparison requires at least two evidence_refs to render.")
        ref_a, ref_b = structured.evidence_refs[0], structured.evidence_refs[1]
        period_a = structured.comparison.period_a if structured.comparison else ref_a.fiscal_period
        period_b = structured.comparison.period_b if structured.comparison else ref_b.fiscal_period
        lines = [
            f"Comparison ({period_a} vs {period_b}):",
            f'- {period_a}: "{ref_a.quote}"',
            f"  Source: {format_evidence_ref_source_line(ref_a)}",
            f'- {period_b}: "{ref_b.quote}"',
            f"  Source: {format_evidence_ref_source_line(ref_b)}",
        ]
        if structured.comparison is not None:
            lines.append(render_verified_difference_line(structured.comparison))
        lines.append(ADVICE_DISCLAIMER)
        return "\n".join(lines)

    if structured.answer_type in {"single_factual", "extractive_evidence"}:
        if not structured.evidence_refs:
            raise ValueError(f"{structured.answer_type} requires at least one evidence_ref to render.")
        ref = structured.evidence_refs[0]
        lines = [
            f"Evidence ({ref.ticker} {ref.form} {ref.fiscal_period}):",
            f'"{ref.quote}"',
            f"Source: {format_evidence_ref_source_line(ref)}",
            ADVICE_DISCLAIMER,
        ]
        return "\n".join(lines)

    raise ValueError(f"Unsupported structured answer_type: {structured.answer_type!r}")
