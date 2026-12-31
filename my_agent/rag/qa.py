from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from .hybrid import hybrid_search
from .rerank import POOL, Reranker, rerank
import re
import time
from typing import Any

from .answer_contract import (
    ANSWER_SCHEMA_VERSION,
    EvidenceRef,
    StructuredAnswer,
    StructuredClaim,
    StructuredComparison,
)
from .answer_renderer import ADVICE_DISCLAIMER, render_structured_answer
from .bm25 import tokenize_bm25
from .citations import build_citation, validate_citations
from .dense import DenseEncoder
from .filters import filter_chunks, is_comparison_query, resolve_query_scope
from .index import RagIndex
from .metrics_verify import (
    compute_verified_delta,
    is_quantitative_query,
    select_primary_claim,
    verify_claims_compatible,
)
from .models import Citation, QAResponse, QueryFilter, RetrievedHit

_ADVICE_DISCLAIMER = ADVICE_DISCLAIMER

_GENERIC_TERMS = {
    "what", "was", "were", "how", "did", "does", "do", "the", "and", "for", "with", "from",
    "that", "this", "during", "ended", "quarter", "fiscal", "year", "three", "months", "six", "nine",
    "compare", "between", "change", "difference", "versus", "vs", "report", "filing",
    "10-k", "10-q", "form", "company", "inc", "corp", "corporation",
    "of", "in", "on", "as", "at", "to", "by", "its", "it", "be", "or", "an", "is", "are",
    "many", "much", "has", "have", "had", "will", "would", "can", "could", "their", "our",
    "january", "february", "march", "april", "may", "june", "july", "august", "september",
    "october", "november", "december", "first", "second", "third", "fourth", "per",
    "aapl", "apple", "msft", "microsoft", "nvda", "nvidia",
    "q1", "q2", "q3", "q4",
    "là", "gì", "của", "trong", "và", "bao", "nhiêu", "so", "sánh", "giữa", "kỳ",
    "quý", "năm", "tài", "chính", "báo", "cáo", "cho", "biết", "thay", "đổi", "như",
    "thế", "nào", "tại", "về", "theo", "có", "không", "được", "ngày", "tháng", "từ",
    "đã", "tổng", "cộng", "khoảng", "tỷ", "triệu", "usd", "cuối",
}

_PERIOD_CODE_RE = re.compile(r"^(?:fy)?20\d{2}(?:-q[1-4])?$", re.IGNORECASE)


@dataclass(frozen=True)
class QAConfig:
    top_k: int = 5
    bm25_min_score: float = 3.0
    dense_min_score: float = 0.78
    bm25_min_content_overlap: int = 1
    dense_min_content_overlap: int = 0
    max_quote_chars: int = 420
    enable_verified_delta: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "QAConfig":
        return cls(
            top_k=int(data.get("top_k", 5)),
            bm25_min_score=float(data.get("bm25_min_score", 3.0)),
            dense_min_score=float(data.get("dense_min_score", 0.78)),
            bm25_min_content_overlap=int(data.get("bm25_min_content_overlap", 1)),
            dense_min_content_overlap=int(data.get("dense_min_content_overlap", 0)),
            max_quote_chars=int(data.get("max_quote_chars", 420)),
            enable_verified_delta=bool(data.get("enable_verified_delta", True)),
        )


def _content_terms(query: str) -> set[str]:
    return {
        t
        for t in tokenize_bm25(query)
        if len(t) > 1
        and t not in _GENERIC_TERMS
        and not _PERIOD_CODE_RE.fullmatch(t)
        and not re.fullmatch(r"\d{1,4}", t)
    }


def _hit_qualifies(
    hit: RetrievedHit,
    query: str,
    retriever: str,
    config: QAConfig,
) -> bool:
    if retriever in {"hybrid", "hybrid_ce", "hybrid_bge"}:
        # RRF establishes rank only. Require lexical support even on the dense path.
        lexical = hit.bm25_score is not None and hit.bm25_score >= config.bm25_min_score
        semantic = hit.dense_score is not None and hit.dense_score >= config.dense_min_score
        terms = _content_terms(query)
        overlap = terms.intersection(tokenize_bm25(f"{hit.chunk.subheading} {hit.chunk.text}"))
        return (lexical or semantic) and len(overlap) >= config.bm25_min_content_overlap
    min_score = config.bm25_min_score if retriever == "bm25" else config.dense_min_score
    if hit.score < min_score:
        return False
    min_overlap = (
        config.bm25_min_content_overlap if retriever == "bm25" else config.dense_min_content_overlap
    )
    if min_overlap > 0:
        q_terms = _content_terms(query)
        if q_terms:
            doc_terms = set(tokenize_bm25(f"{hit.chunk.subheading} {hit.chunk.text}"))
            if len(q_terms & doc_terms) < min_overlap:
                return False
    return True


def _retrieve(
    index: RagIndex,
    query: str,
    query_filter: QueryFilter,
    *,
    retriever: str,
    top_k: int,
    dense_encoder: DenseEncoder | None,
    reranker: Reranker | None = None,
) -> list[RetrievedHit]:
    if retriever == "bm25":
        return index.bm25.search(query, query_filter=query_filter, top_k=top_k)
    if retriever in {"hybrid", "hybrid_ce", "hybrid_bge"}:
        if dense_encoder is None:
            raise ValueError("Hybrid requires a dense encoder")
        size = max(POOL, top_k) if retriever in {"hybrid_ce", "hybrid_bge"} else top_k
        hits, _ = hybrid_search(index, dense_encoder, query, query_filter=query_filter, top_k=size)
        if retriever == "hybrid":
            return hits
        if reranker is None:
            raise ValueError(f"{retriever} requires a reranker")
        return rerank(query, hits, reranker, top_k)
    if retriever == "dense":
        if index.dense is None or dense_encoder is None:
            raise ValueError("Dense retrieval requested, but dense index or encoder is not available.")
        return index.dense.search(query, dense_encoder, query_filter=query_filter, top_k=top_k)
    raise ValueError(f"Unsupported retriever: {retriever!r}")


def _build_non_answer_response(
    *,
    started: float,
    status: str,
    reason: str | None,
    message: str,
    query_filter: QueryFilter,
    retriever: str,
    retrieved_hits: list[dict[str, Any]] | None = None,
    comparison: dict[str, Any] | None = None,
    validation_errors: list[str] | None = None,
) -> QAResponse:
    structured = StructuredAnswer(
        schema_version=ANSWER_SCHEMA_VERSION,
        status=status,
        answer_type="clarification" if status == "clarify" else "refusal",
        company=query_filter.ticker,
        fiscal_periods=query_filter.periods,
        forms=(query_filter.form,) if query_filter.form else (),
        claims=(),
        comparison=None,
        evidence_refs=(),
        refusal_reason=reason,
        message=message,
        verification_state="clarification_required" if status == "clarify" else "refused",
    )
    rendered = render_structured_answer(structured)
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    return QAResponse(
        status=status,
        reason=reason,
        answer=rendered,
        citations=[],
        retrieved_hits=retrieved_hits or [],
        comparison=comparison,
        retriever=retriever,
        filters_applied=query_filter.to_dict(),
        latency_ms=elapsed_ms,
        validation_errors=validation_errors or [],
        schema_version=ANSWER_SCHEMA_VERSION,
        structured_answer=structured.to_dict(),
    )


def _finalize_with_validation(
    *,
    started: float,
    citations: list[Citation],
    structured: StructuredAnswer,
    hits: list[RetrievedHit],
    index: RagIndex,
    query_filter: QueryFilter,
    retriever: str,
    comparison: dict[str, Any] | None = None,
) -> QAResponse:
    allowed_ids = {h.chunk_id for h in hits}
    errors = validate_citations(
        citations,
        index.chunk_by_id,
        query_filter,
        allowed_chunk_ids=allowed_ids,
    )
    if errors:
        return _build_non_answer_response(
            started=started,
            status="refused",
            reason="citation_validation_failed",
            message="Refused: generated citations failed verification against the frozen filing snapshot.",
            query_filter=query_filter,
            retriever=retriever,
            retrieved_hits=[h.to_dict() for h in hits],
            comparison=None,
            validation_errors=errors,
        )
    rendered = render_structured_answer(structured)
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    return QAResponse(
        status="answered",
        reason=None,
        answer=rendered,
        citations=citations,
        retrieved_hits=[h.to_dict() for h in hits],
        comparison=comparison,
        retriever=retriever,
        filters_applied=query_filter.to_dict(),
        latency_ms=elapsed_ms,
        validation_errors=[],
        schema_version=ANSWER_SCHEMA_VERSION,
        structured_answer=structured.to_dict(),
    )


def answer_query(
    index: RagIndex,
    query: str,
    *,
    query_filter: QueryFilter | None = None,
    retriever: str = "bm25",
    dense_encoder: DenseEncoder | None = None,
    reranker: Reranker | None = None,
    config: QAConfig | None = None,
) -> QAResponse:
    """Run metadata-filtered retrieval, structured claim/arithmetic verification, deterministic rendering,
    and citation validation. `latency_ms` reflects the full end-to-end runtime duration on every return path."""
    started = time.perf_counter()
    cfg = config or QAConfig()
    raw_qf = (query_filter or QueryFilter()).normalized()

    # Step 1: Resolve query constraints BEFORE retrieval.
    try:
        scope = resolve_query_scope(query, raw_qf, index.chunks)
    except ValueError as exc:
        return _build_non_answer_response(
            started=started,
            status="refused",
            reason="invalid_filter",
            message=f"Refused: {exc}",
            query_filter=raw_qf,
            retriever=retriever,
        )

    eff_qf = scope.effective_filter
    if scope.status is not None:
        return _build_non_answer_response(
            started=started,
            status=scope.status,
            reason=scope.reason,
            message=scope.message or "Refused or clarification needed: query metadata scope could not be resolved.",
            query_filter=eff_qf,
            retriever=retriever,
        )

    eligible_all = filter_chunks(index.chunks, eff_qf)

    # Step 2: Explicit two-period comparisons (never truncate 3+ periods; both sides strictly required).
    compare_mode = is_comparison_query(query, eff_qf)
    if len(eff_qf.periods) > 2:
        eligible_period_set = {c.fiscal_period.upper() for c in eligible_all}
        missing = [p for p in eff_qf.periods if p.upper() not in eligible_period_set]
        return _build_non_answer_response(
            started=started,
            status="clarify",
            reason="unsupported_multi_period_comparison",
            message=(
                f"Clarification needed: verified comparisons support exactly two periods, "
                f"but {len(eff_qf.periods)} periods were requested ({', '.join(eff_qf.periods)}). "
                "Please specify two periods to compare."
            ),
            query_filter=eff_qf,
            retriever=retriever,
            comparison={
                "periods": list(eff_qf.periods),
                "missing_periods": missing,
            },
        )
    if compare_mode and len(eff_qf.periods) == 2:
        period_a, period_b = eff_qf.periods[0], eff_qf.periods[1]
        if period_a.upper() == period_b.upper():
            return _build_non_answer_response(
                started=started,
                status="refused",
                reason="invalid_comparison_periods",
                message=f"Refused: comparison requires two distinct periods, received duplicate period {period_a}.",
                query_filter=eff_qf,
                retriever=retriever,
            )

        side_hits: dict[str, list[RetrievedHit]] = {}
        side_qualifying: dict[str, RetrievedHit | None] = {}
        combined_hits: list[RetrievedHit] = []
        missing_sides: list[str] = []

        for period in (period_a, period_b):
            side_filter = QueryFilter(
                ticker=eff_qf.ticker,
                form=eff_qf.form,
                period=period,
                periods=(period,),
                as_of=eff_qf.as_of,
                as_of_inclusive=eff_qf.as_of_inclusive,
                as_of_operator=eff_qf.as_of_operator,
            )
            hits = _retrieve(
                index,
                query,
                side_filter,
                retriever=retriever,
                top_k=cfg.top_k,
                dense_encoder=dense_encoder,
                reranker=reranker,
            )
            side_hits[period] = hits
            combined_hits.extend(hits)
            qual = next((h for h in hits if _hit_qualifies(h, query, retriever, cfg)), None)
            side_qualifying[period] = qual
            if qual is None:
                missing_sides.append(period)

        dedup: dict[str, RetrievedHit] = {}
        for h in combined_hits:
            if h.chunk_id not in dedup or h.score > dedup[h.chunk_id].score:
                dedup[h.chunk_id] = h
        merged_sorted = sorted(dedup.values(), key=lambda h: (-round(h.score, 12), h.chunk_id))
        merged_hits = [
            replace(h, rank=i)
            for i, h in enumerate(merged_sorted[: max(cfg.top_k, 6)], start=1)
        ]

        if missing_sides:
            return _build_non_answer_response(
                started=started,
                status="refused",
                reason="missing_comparison_side",
                message=(
                    "Refused: comparison requires verifiable evidence for both periods, "
                    f"but evidence is missing or unavailable under the active filters for: {', '.join(missing_sides)}."
                ),
                query_filter=eff_qf,
                retriever=retriever,
                retrieved_hits=[h.to_dict() for h in merged_hits],
                comparison={
                    "periods": [period_a, period_b],
                    "missing_periods": missing_sides,
                },
            )

        hit_a = side_qualifying[period_a]
        hit_b = side_qualifying[period_b]
        assert hit_a is not None and hit_b is not None
        cit_a = build_citation(hit_a.chunk, query, max_chars=cfg.max_quote_chars)
        cit_b = build_citation(hit_b.chunk, query, max_chars=cfg.max_quote_chars)

        delta: dict[str, Any] | None = None
        claim_a = None
        claim_b = None
        if is_quantitative_query(query):
            claim_a, err_a = select_primary_claim(cit_a.quote, query=query, meta=hit_a.chunk, require_exact_scalar=True)
            claim_b, err_b = select_primary_claim(cit_b.quote, query=query, meta=hit_b.chunk, require_exact_scalar=True)

            missing_quant_sides: list[str] = []
            verification_errors: dict[str, str] = {}
            if claim_a is None:
                missing_quant_sides.append(period_a)
                verification_errors[period_a] = err_a or "missing_quantitative_claim"
            if claim_b is None:
                missing_quant_sides.append(period_b)
                verification_errors[period_b] = err_b or "missing_quantitative_claim"

            if missing_quant_sides:
                return _build_non_answer_response(
                    started=started,
                    status="refused",
                    reason="insufficient_comparison_evidence",
                    message=(
                        "Refused: quantitative comparison requires verifiable exact numeric evidence matching the requested "
                        f"metric for both periods, but retrieved evidence lacked a verifiable value for: "
                        f"{', '.join(missing_quant_sides)} ({verification_errors})."
                    ),
                    query_filter=eff_qf,
                    retriever=retriever,
                    retrieved_hits=[h.to_dict() for h in merged_hits],
                    comparison={
                        "periods": [period_a, period_b],
                        "missing_periods": missing_quant_sides,
                        "verification_errors": verification_errors,
                    },
                )

            assert claim_a is not None and claim_b is not None
            compatible, compat_err = verify_claims_compatible(
                claim_a,
                claim_b,
                meta_a=hit_a.chunk.to_dict(),
                meta_b=hit_b.chunk.to_dict(),
            )
            if not compatible:
                return _build_non_answer_response(
                    started=started,
                    status="refused",
                    reason="incompatible_comparison_metrics",
                    message=(
                        "Refused: retrieved passages for the two periods do not expose compatible financial metrics, "
                        f"units, scales, value kinds, or time bases ({compat_err})."
                    ),
                    query_filter=eff_qf,
                    retriever=retriever,
                    retrieved_hits=[h.to_dict() for h in merged_hits],
                    comparison={
                        "periods": [period_a, period_b],
                        "missing_periods": [],
                        "compatibility_error": compat_err,
                    },
                )

            if cfg.enable_verified_delta:
                delta = compute_verified_delta(
                    cit_a.quote,
                    cit_b.quote,
                    query=query,
                    meta_a=hit_a.chunk,
                    meta_b=hit_b.chunk,
                )
        elif cfg.enable_verified_delta:
            claim_a, _ = select_primary_claim(cit_a.quote, query=query, meta=hit_a.chunk, require_exact_scalar=True)
            claim_b, _ = select_primary_claim(cit_b.quote, query=query, meta=hit_b.chunk, require_exact_scalar=True)
            delta = compute_verified_delta(
                cit_a.quote,
                cit_b.quote,
                query=query,
                meta_a=hit_a.chunk,
                meta_b=hit_b.chunk,
            )

        sc_a = StructuredClaim.from_financial_claim(claim_a, cit_a) if claim_a is not None else None
        sc_b = StructuredClaim.from_financial_claim(claim_b, cit_b) if claim_b is not None else None
        ev_refs = (
            EvidenceRef.from_citation(cit_a, source_span=sc_a.source_span if sc_a else None),
            EvidenceRef.from_citation(cit_b, source_span=sc_b.source_span if sc_b else None),
        )
        structured_comp: StructuredComparison | None = None
        if delta is not None and sc_a is not None and sc_b is not None:
            structured_comp = StructuredComparison(
                period_a=period_a,
                period_b=period_b,
                operand_a=sc_a,
                operand_b=sc_b,
                delta_exact=str(delta["delta_exact"]),
                delta_unit=str(delta["delta_unit"]),
                delta_direction=str(delta.get("direction", "period_b_minus_period_a")),
                relative_change_pct_exact=(
                    str(delta["relative_percent_change_exact"])
                    if delta.get("relative_percent_change_exact") is not None
                    else None
                ),
                verification_state="verified",
            )
        claims_tuple = tuple(c for c in (sc_a, sc_b) if c is not None)
        forms_tuple = tuple(dict.fromkeys([cit_a.form, cit_b.form]))
        structured = StructuredAnswer(
            schema_version=ANSWER_SCHEMA_VERSION,
            status="answered",
            answer_type="two_period_comparison",
            company=cit_a.ticker,
            fiscal_periods=(period_a, period_b),
            forms=forms_tuple,
            claims=claims_tuple,
            comparison=structured_comp,
            evidence_refs=ev_refs,
            refusal_reason=None,
            message=None,
            verification_state="verified" if structured_comp is not None else "unverified",
        )

        return _finalize_with_validation(
            started=started,
            citations=[cit_a, cit_b],
            structured=structured,
            hits=[hit_a, hit_b, *merged_hits],
            index=index,
            query_filter=eff_qf,
            retriever=retriever,
            comparison={
                "periods": [period_a, period_b],
                "missing_periods": [],
                "verified_delta": delta,
            },
        )

    if compare_mode and len(eff_qf.periods) < 2:
        distinct_periods = sorted({c.fiscal_period for c in eligible_all})
        if len(distinct_periods) < 2:
            return _build_non_answer_response(
                started=started,
                status="refused",
                reason="missing_comparison_side",
                message=(
                    "Refused: two-period comparison requires filings from two eligible periods, "
                    f"but only {len(distinct_periods)} eligible period(s) matched the active filters."
                ),
                query_filter=eff_qf,
                retriever=retriever,
            )
        return _build_non_answer_response(
            started=started,
            status="clarify",
            reason="ambiguous_comparison_periods",
            message=(
                "Clarification needed: comparison requires two explicit periods "
                f"(available: {', '.join(distinct_periods)}). Please pass two --period filters."
            ),
            query_filter=eff_qf,
            retriever=retriever,
        )

    # Step 3: Single-fact retrieval under strict hard metadata filters.
    if not eligible_all:
        reason = "no_matching_documents"
        if eff_qf.as_of:
            without_as_of = QueryFilter(
                ticker=eff_qf.ticker,
                form=eff_qf.form,
                period=eff_qf.period,
                periods=eff_qf.periods,
                as_of=None,
                as_of_inclusive=True,
                as_of_operator=None,
            )
            if filter_chunks(index.chunks, without_as_of):
                reason = "after_as_of"
        return _build_non_answer_response(
            started=started,
            status="refused",
            reason=reason,
            message=(
                "Refused: no filings in the snapshot satisfy the requested metadata/as_of filters "
                f"({eff_qf.to_dict()})."
            ),
            query_filter=eff_qf,
            retriever=retriever,
        )

    hits = _retrieve(
        index,
        query,
        eff_qf,
        retriever=retriever,
        top_k=cfg.top_k,
        dense_encoder=dense_encoder,
        reranker=reranker,
    )

    qualifying = [h for h in hits if _hit_qualifies(h, query, retriever, cfg)]
    if not qualifying:
        return _build_non_answer_response(
            started=started,
            status="refused",
            reason="insufficient_evidence",
            message=(
                "Refused: retrieved filing passages did not meet the evidence threshold "
                "for a verifiable extractive answer."
            ),
            query_filter=eff_qf,
            retriever=retriever,
            retrieved_hits=[h.to_dict() for h in hits],
        )

    top_hit = qualifying[0]
    citation = build_citation(top_hit.chunk, query, max_chars=cfg.max_quote_chars)
    primary_claim, _claim_err = select_primary_claim(
        citation.quote,
        query=query,
        meta=top_hit.chunk,
        require_exact_scalar=False,
    )
    if primary_claim is not None and not primary_claim.is_ambiguous:
        sc = StructuredClaim.from_financial_claim(primary_claim, citation)
        ev_ref = EvidenceRef.from_citation(citation, source_span=sc.source_span)
        structured = StructuredAnswer(
            schema_version=ANSWER_SCHEMA_VERSION,
            status="answered",
            answer_type="single_factual",
            company=citation.ticker,
            fiscal_periods=(citation.fiscal_period,),
            forms=(citation.form,),
            claims=(sc,),
            comparison=None,
            evidence_refs=(ev_ref,),
            refusal_reason=None,
            message=None,
            verification_state="verified" if sc.verification_state == "verified" else "unverified",
        )
    else:
        ev_ref = EvidenceRef.from_citation(citation, source_span=None)
        structured = StructuredAnswer(
            schema_version=ANSWER_SCHEMA_VERSION,
            status="answered",
            answer_type="extractive_evidence",
            company=citation.ticker,
            fiscal_periods=(citation.fiscal_period,),
            forms=(citation.form,),
            claims=(),
            comparison=None,
            evidence_refs=(ev_ref,),
            refusal_reason=None,
            message=None,
            verification_state="unverified",
        )

    return _finalize_with_validation(
        started=started,
        citations=[citation],
        structured=structured,
        hits=hits,
        index=index,
        query_filter=eff_qf,
        retriever=retriever,
    )
