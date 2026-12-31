"""Typed versioned structured answer contract (`phase3b-answer-v1`) for Phase 3B RAG."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from decimal import Decimal
from typing import Any

from .financial_claims import FinancialClaim
from .financial_numbers import format_exact_decimal, normalize_decimal_zero
from .models import Citation

ANSWER_SCHEMA_VERSION = "phase3b-answer-v1"

VALID_ANSWER_STATUSES: frozenset[str] = frozenset({"answered", "refused", "clarify"})
VALID_ANSWER_TYPES: frozenset[str] = frozenset({
    "single_factual",
    "two_period_comparison",
    "extractive_evidence",
    "clarification",
    "refusal",
})
VALID_VERIFICATION_STATES: frozenset[str] = frozenset({
    "verified",
    "unverified",
    "refused",
    "clarification_required",
})


@dataclass(frozen=True)
class EvidenceRef:
    chunk_id: str
    ticker: str
    form: str
    fiscal_period: str
    period_end: str
    filing_date: str
    section: str
    subheading: str
    anchor: str | None
    page: int | None
    source_url: str
    citation_url: str
    quote: str
    source_span: tuple[int, int] | None = None

    @classmethod
    def from_citation(cls, cit: Citation, *, source_span: tuple[int, int] | None = None) -> "EvidenceRef":
        return cls(
            chunk_id=cit.chunk_id,
            ticker=cit.ticker,
            form=cit.form,
            fiscal_period=cit.fiscal_period,
            period_end=cit.period_end,
            filing_date=cit.filing_date,
            section=cit.section,
            subheading=cit.subheading,
            anchor=cit.anchor,
            page=cit.page,
            source_url=cit.source_url,
            citation_url=cit.citation_url,
            quote=cit.quote,
            source_span=source_span,
        )

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        if self.source_span is not None:
            d["source_span"] = [int(self.source_span[0]), int(self.source_span[1])]
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "EvidenceRef":
        span_raw = data.get("source_span")
        span = (int(span_raw[0]), int(span_raw[1])) if isinstance(span_raw, (list, tuple)) and len(span_raw) == 2 else None
        return cls(
            chunk_id=str(data["chunk_id"]),
            ticker=str(data["ticker"]),
            form=str(data["form"]),
            fiscal_period=str(data["fiscal_period"]),
            period_end=str(data["period_end"]),
            filing_date=str(data["filing_date"]),
            section=str(data["section"]),
            subheading=str(data["subheading"]),
            anchor=str(data["anchor"]) if data.get("anchor") else None,
            page=int(data["page"]) if data.get("page") is not None else None,
            source_url=str(data["source_url"]),
            citation_url=str(data["citation_url"]),
            quote=str(data["quote"]),
            source_span=span,
        )


@dataclass(frozen=True)
class StructuredClaim:
    company: str
    fiscal_period: str
    form: str
    metric_id: str | None
    segment: str | None
    business_segment: str | None
    product_category: str | None
    geographic_scope: str | None
    consolidated_scope: str
    exact_value: str  # Canonical exact Decimal string (no scientific notation, no float rounding)
    currency: str | None
    unit: str
    scale: str
    unit_key: str
    denominator: str | None
    sign: str
    polarity: str | None
    value_kind: str
    certainty_kind: str
    percent_kind: str | None
    time_basis: str | None
    source_chunk_id: str
    source_span: tuple[int, int]
    exact_quote: str
    verification_state: str = "verified"

    @classmethod
    def from_financial_claim(
        cls,
        claim: FinancialClaim,
        citation: Citation,
    ) -> "StructuredClaim":
        dec_val = (
            normalize_decimal_zero(claim.decimal_value)
            if claim.decimal_value is not None
            else normalize_decimal_zero(Decimal(str(claim.value)))
        )
        return cls(
            company=citation.ticker,
            fiscal_period=citation.fiscal_period,
            form=citation.form,
            metric_id=claim.metric_id,
            segment=claim.segment,
            business_segment=claim.business_segment,
            product_category=claim.product_category,
            geographic_scope=claim.geographic_scope,
            consolidated_scope=claim.consolidated_scope,
            exact_value=format_exact_decimal(dec_val),
            currency=claim.currency,
            unit=claim.unit,
            scale=claim.scale,
            unit_key=claim.unit_key,
            denominator=claim.denominator,
            sign=claim.numeric_sign,
            polarity=claim.linguistic_direction,
            value_kind=claim.value_kind,
            certainty_kind=claim.certainty_kind,
            percent_kind=claim.percent_kind,
            time_basis=claim.time_basis,
            source_chunk_id=citation.chunk_id,
            source_span=(int(claim.start), int(claim.end)),
            exact_quote=citation.quote,
            verification_state=claim.verification_state,
        )

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["source_span"] = [int(self.source_span[0]), int(self.source_span[1])]
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "StructuredClaim":
        span_raw = data.get("source_span") or (0, 0)
        return cls(
            company=str(data["company"]),
            fiscal_period=str(data["fiscal_period"]),
            form=str(data["form"]),
            metric_id=str(data["metric_id"]) if data.get("metric_id") is not None else None,
            segment=str(data["segment"]) if data.get("segment") is not None else None,
            business_segment=str(data["business_segment"]) if data.get("business_segment") is not None else None,
            product_category=str(data["product_category"]) if data.get("product_category") is not None else None,
            geographic_scope=str(data["geographic_scope"]) if data.get("geographic_scope") is not None else None,
            consolidated_scope=str(data.get("consolidated_scope", "unspecified")),
            exact_value=str(data["exact_value"]),
            currency=str(data["currency"]) if data.get("currency") is not None else None,
            unit=str(data["unit"]),
            scale=str(data["scale"]),
            unit_key=str(data["unit_key"]),
            denominator=str(data["denominator"]) if data.get("denominator") is not None else None,
            sign=str(data.get("sign", "unsigned")),
            polarity=str(data["polarity"]) if data.get("polarity") is not None else None,
            value_kind=str(data.get("value_kind", "flow_over_period")),
            certainty_kind=str(data.get("certainty_kind", "exact_scalar")),
            percent_kind=str(data["percent_kind"]) if data.get("percent_kind") is not None else None,
            time_basis=str(data["time_basis"]) if data.get("time_basis") is not None else None,
            source_chunk_id=str(data["source_chunk_id"]),
            source_span=(int(span_raw[0]), int(span_raw[1])),
            exact_quote=str(data["exact_quote"]),
            verification_state=str(data.get("verification_state", "verified")),
        )


@dataclass(frozen=True)
class StructuredComparison:
    period_a: str
    period_b: str
    operand_a: StructuredClaim
    operand_b: StructuredClaim
    delta_exact: str
    delta_unit: str
    delta_direction: str = "period_b_minus_period_a"
    relative_change_pct_exact: str | None = None
    verification_state: str = "verified"

    def to_dict(self) -> dict[str, Any]:
        return {
            "period_a": self.period_a,
            "period_b": self.period_b,
            "operand_a": self.operand_a.to_dict(),
            "operand_b": self.operand_b.to_dict(),
            "delta_exact": self.delta_exact,
            "delta_unit": self.delta_unit,
            "delta_direction": self.delta_direction,
            "relative_change_pct_exact": self.relative_change_pct_exact,
            "verification_state": self.verification_state,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "StructuredComparison":
        return cls(
            period_a=str(data["period_a"]),
            period_b=str(data["period_b"]),
            operand_a=StructuredClaim.from_dict(data["operand_a"]),
            operand_b=StructuredClaim.from_dict(data["operand_b"]),
            delta_exact=str(data["delta_exact"]),
            delta_unit=str(data["delta_unit"]),
            delta_direction=str(data.get("delta_direction", "period_b_minus_period_a")),
            relative_change_pct_exact=(
                str(data["relative_change_pct_exact"])
                if data.get("relative_change_pct_exact") is not None
                else None
            ),
            verification_state=str(data.get("verification_state", "verified")),
        )


@dataclass(frozen=True)
class StructuredAnswer:
    schema_version: str
    status: str  # "answered" | "refused" | "clarify"
    answer_type: str  # "single_factual" | "two_period_comparison" | "extractive_evidence" | "clarification" | "refusal"
    company: str | None
    fiscal_periods: tuple[str, ...]
    forms: tuple[str, ...]
    claims: tuple[StructuredClaim, ...]
    comparison: StructuredComparison | None
    evidence_refs: tuple[EvidenceRef, ...]
    refusal_reason: str | None = None
    message: str | None = None
    verification_state: str = "verified"

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "status": self.status,
            "answer_type": self.answer_type,
            "company": self.company,
            "fiscal_periods": list(self.fiscal_periods),
            "forms": list(self.forms),
            "claims": [c.to_dict() for c in self.claims],
            "comparison": self.comparison.to_dict() if self.comparison is not None else None,
            "evidence_refs": [e.to_dict() for e in self.evidence_refs],
            "refusal_reason": self.refusal_reason,
            "message": self.message,
            "verification_state": self.verification_state,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "StructuredAnswer":
        comp_raw = data.get("comparison")
        return cls(
            schema_version=str(data["schema_version"]),
            status=str(data["status"]),
            answer_type=str(data["answer_type"]),
            company=str(data["company"]) if data.get("company") is not None else None,
            fiscal_periods=tuple(str(p) for p in (data.get("fiscal_periods") or ())),
            forms=tuple(str(f) for f in (data.get("forms") or ())),
            claims=tuple(StructuredClaim.from_dict(c) for c in (data.get("claims") or ())),
            comparison=StructuredComparison.from_dict(comp_raw) if isinstance(comp_raw, dict) else None,
            evidence_refs=tuple(EvidenceRef.from_dict(e) for e in (data.get("evidence_refs") or ())),
            refusal_reason=str(data["refusal_reason"]) if data.get("refusal_reason") is not None else None,
            message=str(data["message"]) if data.get("message") is not None else None,
            verification_state=str(data.get("verification_state", "unverified")),
        )
