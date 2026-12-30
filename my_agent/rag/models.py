from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class FilingSpec:
    doc_id: str
    ticker: str
    company_name: str
    cik: str
    accession_number: str
    form: str
    fiscal_period: str
    period_end: str
    filing_date: str
    source_url: str
    local_filename: str
    included_sections: tuple[str, ...] = ("MD&A",)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["included_sections"] = list(self.included_sections)
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "FilingSpec":
        return cls(
            doc_id=str(data["doc_id"]),
            ticker=str(data["ticker"]).upper(),
            company_name=str(data["company_name"]),
            cik=str(data["cik"]),
            accession_number=str(data["accession_number"]),
            form=str(data["form"]).upper(),
            fiscal_period=str(data["fiscal_period"]),
            period_end=str(data["period_end"]),
            filing_date=str(data["filing_date"]),
            source_url=str(data["source_url"]),
            local_filename=str(data["local_filename"]),
            included_sections=tuple(data.get("included_sections") or ("MD&A",)),
        )


@dataclass(frozen=True)
class ManifestDocument:
    doc_id: str
    ticker: str
    company_name: str
    cik: str
    accession_number: str
    form: str
    fiscal_period: str
    period_end: str
    filing_date: str
    source_url: str
    local_filename: str
    included_sections: tuple[str, ...]
    content_sha256: str
    byte_size: int
    parsed_sha256: str
    chunk_count: int
    table_policy: str
    parser_version: str
    fetched_at: str

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["included_sections"] = list(self.included_sections)
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ManifestDocument":
        return cls(
            doc_id=str(data["doc_id"]),
            ticker=str(data["ticker"]).upper(),
            company_name=str(data["company_name"]),
            cik=str(data["cik"]),
            accession_number=str(data["accession_number"]),
            form=str(data["form"]).upper(),
            fiscal_period=str(data["fiscal_period"]),
            period_end=str(data["period_end"]),
            filing_date=str(data["filing_date"]),
            source_url=str(data["source_url"]),
            local_filename=str(data["local_filename"]),
            included_sections=tuple(data.get("included_sections") or ()),
            content_sha256=str(data["content_sha256"]),
            byte_size=int(data["byte_size"]),
            parsed_sha256=str(data["parsed_sha256"]),
            chunk_count=int(data["chunk_count"]),
            table_policy=str(data["table_policy"]),
            parser_version=str(data["parser_version"]),
            fetched_at=str(data["fetched_at"]),
        )


@dataclass(frozen=True)
class CorpusManifest:
    manifest_version: str
    parser_version: str
    table_policy: str
    corpus_sha256: str
    documents: tuple[ManifestDocument, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "manifest_version": self.manifest_version,
            "parser_version": self.parser_version,
            "table_policy": self.table_policy,
            "corpus_sha256": self.corpus_sha256,
            "documents": [doc.to_dict() for doc in self.documents],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CorpusManifest":
        return cls(
            manifest_version=str(data["manifest_version"]),
            parser_version=str(data["parser_version"]),
            table_policy=str(data["table_policy"]),
            corpus_sha256=str(data["corpus_sha256"]),
            documents=tuple(ManifestDocument.from_dict(d) for d in data["documents"]),
        )


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    ticker: str
    company_name: str
    cik: str
    accession_number: str
    form: str
    fiscal_period: str
    period_end: str
    filing_date: str
    source_url: str
    section: str
    subheading: str
    anchor: str | None
    ordinal: int
    page: int | None
    text: str
    char_len: int

    @property
    def citation_url(self) -> str:
        if self.anchor:
            return f"{self.source_url}#{self.anchor}"
        return self.source_url

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Chunk":
        return cls(
            chunk_id=str(data["chunk_id"]),
            doc_id=str(data["doc_id"]),
            ticker=str(data["ticker"]).upper(),
            company_name=str(data["company_name"]),
            cik=str(data["cik"]),
            accession_number=str(data["accession_number"]),
            form=str(data["form"]).upper(),
            fiscal_period=str(data["fiscal_period"]),
            period_end=str(data["period_end"]),
            filing_date=str(data["filing_date"]),
            source_url=str(data["source_url"]),
            section=str(data["section"]),
            subheading=str(data["subheading"]),
            anchor=str(data["anchor"]) if data.get("anchor") else None,
            ordinal=int(data["ordinal"]),
            page=int(data["page"]) if data.get("page") is not None else None,
            text=str(data["text"]),
            char_len=int(data.get("char_len", len(str(data["text"])))),
        )


@dataclass(frozen=True)
class QueryFilter:
    ticker: str | None = None
    form: str | None = None
    period: str | None = None
    periods: tuple[str, ...] = ()
    as_of: str | None = None
    as_of_inclusive: bool = True
    as_of_operator: str | None = None

    def normalized(self) -> "QueryFilter":
        ticker = self.ticker.strip().upper() if self.ticker and self.ticker.strip() else None
        form = self.form.strip().upper() if self.form and self.form.strip() else None
        period = self.period.strip() if self.period and self.period.strip() else None
        periods = tuple(p.strip() for p in self.periods if p and p.strip())
        if period and period not in periods:
            if not periods:
                periods = (period,)
            else:
                periods = (period, *periods)
        as_of = self.as_of.strip() if self.as_of and self.as_of.strip() else None
        if as_of:
            if self.as_of_operator is not None:
                op = self.as_of_operator.strip()
                if op not in {"<=", "<", "=="}:
                    raise ValueError(f"Unsupported as_of_operator: {self.as_of_operator!r}")
                as_of_operator: str | None = op
                as_of_inclusive = op != "<"
            else:
                as_of_inclusive = bool(self.as_of_inclusive)
                as_of_operator = "<=" if as_of_inclusive else "<"
        else:
            as_of_inclusive = True
            as_of_operator = None
        return QueryFilter(
            ticker=ticker,
            form=form,
            period=period,
            periods=periods,
            as_of=as_of,
            as_of_inclusive=as_of_inclusive,
            as_of_operator=as_of_operator,
        )

    def to_dict(self) -> dict[str, Any]:
        norm = self.normalized()
        out: dict[str, Any] = {
            "ticker": norm.ticker,
            "form": norm.form,
            "period": norm.period,
            "periods": list(norm.periods),
            "as_of": norm.as_of,
        }
        if norm.as_of is not None:
            out["as_of_inclusive"] = norm.as_of_inclusive
            out["as_of_operator"] = norm.as_of_operator
        return out


@dataclass(frozen=True)
class RetrievedHit:
    chunk_id: str
    score: float
    rank: int
    chunk: Chunk
    bm25_score: float | None = None
    dense_score: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "score": round(float(self.score), 6),
            **({"bm25_score": self.bm25_score, "dense_score": self.dense_score}
               if self.bm25_score is not None or self.dense_score is not None else {}),
            "rank": self.rank,
            "doc_id": self.chunk.doc_id,
            "ticker": self.chunk.ticker,
            "form": self.chunk.form,
            "fiscal_period": self.chunk.fiscal_period,
            "period_end": self.chunk.period_end,
            "filing_date": self.chunk.filing_date,
            "section": self.chunk.section,
            "subheading": self.chunk.subheading,
            "anchor": self.chunk.anchor,
        }


@dataclass(frozen=True)
class Citation:
    chunk_id: str
    ticker: str
    form: str
    fiscal_period: str
    period_end: str
    filing_date: str
    source_url: str
    citation_url: str
    section: str
    subheading: str
    anchor: str | None
    page: int | None
    quote: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class QAResponse:
    status: str  # "answered" | "refused" | "clarify"
    reason: str | None
    answer: str
    citations: list[Citation] = field(default_factory=list)
    retrieved_hits: list[dict[str, Any]] = field(default_factory=list)
    comparison: dict[str, Any] | None = None
    retriever: str = "bm25"
    filters_applied: dict[str, Any] = field(default_factory=dict)
    latency_ms: float = 0.0
    validation_errors: list[str] = field(default_factory=list)
    schema_version: str = "phase3b-answer-v1"
    structured_answer: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "status": self.status,
            "reason": self.reason,
            "answer": self.answer,
            "structured_answer": self.structured_answer,
            "citations": [c.to_dict() for c in self.citations],
            "retrieved_hits": self.retrieved_hits,
            "comparison": self.comparison,
            "retriever": self.retriever,
            "filters_applied": self.filters_applied,
            "latency_ms": round(float(self.latency_ms), 3),
            "validation_errors": self.validation_errors,
        }
