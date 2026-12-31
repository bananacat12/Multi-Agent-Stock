"""Optional local PostgreSQL + pgvector backend for exact cosine RAG retrieval."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import time
from typing import Any, Callable, Sequence

import numpy as np

from .dense import (
    DEFAULT_E5_MAX_SEQ_LENGTH, E5_PASSAGE_PREFIX, E5_QUERY_PREFIX,
    DenseEncoder, normalize_cosine_vectors, validate_encoder_config,
)
from .models import Chunk, QueryFilter, RetrievedHit
from .temporal_scope import parse_iso_date

SQL_INIT_PATH = Path(__file__).resolve().parent / "sql" / "pgvector_init.sql"

_AS_OF_SQL_OP: dict[str, str] = {
    "<=": "<=",
    "<": "<",
    "==": "=",
}


class PgVectorIntegrityError(ValueError):
    """Raised when collection provenance, vector dimensions, or chunk integrity checks fail."""


@dataclass(frozen=True)
class CollectionSpec:
    corpus_sha256: str
    embedding_model: str
    embedding_revision: str
    embedding_dim: int
    parser_version: str
    index_version: str
    normalize_embeddings: bool = True
    query_prefix: str = E5_QUERY_PREFIX
    passage_prefix: str = E5_PASSAGE_PREFIX
    max_seq_length: int = DEFAULT_E5_MAX_SEQ_LENGTH

    def encoder_config(self) -> dict[str, Any]:
        return {
            "model_name": self.embedding_model,
            "revision": self.embedding_revision,
            "normalize_embeddings": self.normalize_embeddings,
            "query_prefix": self.query_prefix,
            "passage_prefix": self.passage_prefix,
            "max_seq_length": self.max_seq_length,
        }

    def validate_encoder(self, encoder: DenseEncoder) -> None:
        try:
            validate_encoder_config(encoder, self.encoder_config(), dimension=self.embedding_dim)
        except ValueError as exc:
            raise PgVectorIntegrityError(str(exc)) from exc

    def __post_init__(self) -> None:
        if not self.corpus_sha256 or not self.corpus_sha256.strip():
            raise PgVectorIntegrityError("corpus_sha256 must be non-empty")
        if not self.embedding_model or not self.embedding_model.strip():
            raise PgVectorIntegrityError("embedding_model must be non-empty")
        if not self.embedding_revision or not self.embedding_revision.strip():
            raise PgVectorIntegrityError("embedding_revision must be non-empty")
        if type(self.embedding_dim) is not int or self.embedding_dim <= 0:
            raise PgVectorIntegrityError("embedding_dim must be positive")
        if type(self.normalize_embeddings) is not bool or type(self.max_seq_length) is not int or self.max_seq_length <= 0:
            raise PgVectorIntegrityError("Invalid embedding normalization or sequence length configuration")
        if not isinstance(self.query_prefix, str) or not isinstance(self.passage_prefix, str):
            raise PgVectorIntegrityError("Embedding prefixes must be strings")
        if not self.parser_version or not self.parser_version.strip():
            raise PgVectorIntegrityError("parser_version must be non-empty")
        if not self.index_version or not self.index_version.strip():
            raise PgVectorIntegrityError("index_version must be non-empty")

    @property
    def collection_id(self) -> str:
        payload = "|".join(
            [
                self.corpus_sha256.strip(),
                self.embedding_model.strip(),
                self.embedding_revision.strip(),
                self.parser_version.strip(),
                self.index_version.strip(),
            ]
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]

    def to_dict(self) -> dict[str, Any]:
        return {
            "collection_id": self.collection_id,
            "corpus_sha256": self.corpus_sha256,
            "embedding_model": self.embedding_model,
            "embedding_revision": self.embedding_revision,
            "embedding_dim": int(self.embedding_dim),
            "parser_version": self.parser_version,
            "index_version": self.index_version,
            "encoder_config": self.encoder_config(),
        }


@dataclass(frozen=True)
class IngestResult:
    collection_id: str
    rows_upserted: int
    total_rows_in_collection: int
    embedding_dim: int
    duration_ms: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "collection_id": self.collection_id,
            "rows_upserted": self.rows_upserted,
            "total_rows_in_collection": self.total_rows_in_collection,
            "embedding_dim": self.embedding_dim,
            "duration_ms": round(self.duration_ms, 3),
        }


def _vector_to_pg_literal(vec: np.ndarray) -> str:
    arr = np.asarray(vec, dtype=np.float32)
    if arr.ndim != 1 or arr.size == 0:
        raise PgVectorIntegrityError(f"Expected 1-D non-empty vector, got shape {arr.shape}")
    if not np.isfinite(arr).all():
        raise PgVectorIntegrityError("Vector contains NaN or infinite values")
    return "[" + ",".join(f"{float(v):.9g}" for v in arr) + "]"


def validated_vectors(vectors: np.ndarray, *, ndim: int, dimension: int) -> np.ndarray:
    try:
        return normalize_cosine_vectors(vectors, ndim=ndim, dimension=dimension)
    except (ValueError, TypeError, OverflowError) as exc:
        raise PgVectorIntegrityError(str(exc)) from exc


def build_exact_cosine_query(
    collection_id: str,
    query_vec_literal: str,
    query_filter: QueryFilter | None,
    top_k: int,
) -> tuple[str, list[Any]]:
    """Build strictly parameterized exact cosine SQL with hard metadata filters BEFORE LIMIT."""
    if top_k <= 0:
        raise ValueError("top_k must be positive")
    qf = (query_filter or QueryFilter()).normalized()
    where_clauses = ["c.collection_id = %s"]
    where_params: list[Any] = [collection_id]

    if qf.ticker:
        where_clauses.append("UPPER(c.ticker) = %s")
        where_params.append(qf.ticker.upper())

    if qf.form:
        where_clauses.append("UPPER(c.form) = %s")
        where_params.append(qf.form.upper())

    if qf.periods:
        lowered_periods = [p.strip().lower() for p in qf.periods if p and p.strip()]
        if lowered_periods:
            where_clauses.append(
                "(LOWER(c.fiscal_period) = ANY(%s) OR TO_CHAR(c.period_end, 'YYYY-MM-DD') = ANY(%s))"
            )
            where_params.append(lowered_periods)
            where_params.append(lowered_periods)

    if qf.as_of:
        parse_iso_date(qf.as_of, "as_of")
        sql_op = _AS_OF_SQL_OP.get(qf.as_of_operator or "<=")
        if sql_op is None:
            raise PgVectorIntegrityError(f"Unsupported as_of_operator: {qf.as_of_operator!r}")
        where_clauses.append(f"c.filing_date {sql_op} %s::date")
        where_params.append(qf.as_of)

    sql = (
        "SELECT "
        "c.chunk_id, c.doc_id, c.ticker, c.company_name, c.cik, c.accession_number, "
        "c.form, c.fiscal_period, TO_CHAR(c.period_end, 'YYYY-MM-DD') AS period_end, "
        "TO_CHAR(c.filing_date, 'YYYY-MM-DD') AS filing_date, c.source_url, c.section, "
        "c.subheading, c.anchor, c.ordinal, c.page, c.chunk_text, c.char_len, "
        "(1.0 - (c.embedding <=> %s::vector)) AS cosine_similarity "
        "FROM rag_chunks c "
        f"WHERE {' AND '.join(where_clauses)} "
        "ORDER BY ROUND((1.0 - (c.embedding <=> %s::vector))::numeric, 12) DESC, c.chunk_id COLLATE \"C\" ASC "
        "LIMIT %s"
    )
    params: list[Any] = [query_vec_literal, *where_params, query_vec_literal, int(top_k)]
    return sql, params


class PgVectorStore:
    """PostgreSQL + pgvector exact cosine store with provenance validation and SQL pre-filtering."""

    def __init__(
        self,
        dsn: str | None = None,
        *,
        connect_fn: Callable[[], Any] | None = None,
    ) -> None:
        if not dsn and connect_fn is None:
            raise ValueError("PgVectorStore requires an explicit local dsn or connect_fn")
        self._dsn = dsn
        self._connect_fn = connect_fn

    def _connect(self) -> Any:
        if self._connect_fn is not None:
            return self._connect_fn()
        import psycopg2

        return psycopg2.connect(self._dsn)

    def ensure_schema(self, sql_path: Path = SQL_INIT_PATH) -> None:
        ddl = sql_path.read_text(encoding="utf-8")
        conn = self._connect()
        try:
            with conn:
                with conn.cursor() as cur:
                    cur.execute(ddl)
        finally:
            conn.close()

    def _validate_collection_row(self, cur: Any, spec: CollectionSpec, *, lock: bool = False) -> None:
        cur.execute(
            "SELECT corpus_sha256, embedding_model, embedding_revision, embedding_dim, "
            "parser_version, index_version, encoder_options "
            "FROM rag_collections WHERE collection_id = %s" + (" FOR UPDATE" if lock else ""),
            (spec.collection_id,),
        )
        row = cur.fetchone()
        if row is None and lock:
            raise PgVectorIntegrityError(f"Collection identity conflict for {spec.collection_id}")
        if row is None:
            raise PgVectorIntegrityError(
                f"Collection {spec.collection_id} not found for corpus={spec.corpus_sha256[:12]} "
                f"model={spec.embedding_model}@{spec.embedding_revision}"
            )
        self._check_collection_metadata(spec, row)

    @staticmethod
    def _check_collection_metadata(spec: CollectionSpec, row: Any) -> None:
        expected = (
            spec.corpus_sha256,
            spec.embedding_model,
            spec.embedding_revision,
            int(spec.embedding_dim),
            spec.parser_version,
            spec.index_version,
            PgVectorStore._encoder_options(spec),
        )
        if row is None or tuple(row) != expected:
            raise PgVectorIntegrityError(
                f"Collection metadata mismatch for {spec.collection_id}: stored={row}, requested={expected}"
            )

    @staticmethod
    def _encoder_options(spec: CollectionSpec) -> dict[str, Any]:
        return {
            "normalize_embeddings": spec.normalize_embeddings,
            "query_prefix": spec.query_prefix,
            "passage_prefix": spec.passage_prefix,
            "max_seq_length": spec.max_seq_length,
        }

    def validate_collection(self, spec: CollectionSpec) -> dict[str, Any]:
        conn = self._connect()
        try:
            with conn.cursor() as cur:
                self._validate_collection_row(cur, spec)
                cur.execute(
                    "SELECT COUNT(*) FROM rag_chunks WHERE collection_id = %s",
                    (spec.collection_id,),
                )
                count = int(cur.fetchone()[0])
            return {**spec.to_dict(), "chunk_count": count}
        finally:
            conn.close()

    def count_chunks(self, collection_id: str) -> int:
        conn = self._connect()
        try:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT COUNT(*) FROM rag_chunks WHERE collection_id = %s",
                    (collection_id,),
                )
                return int(cur.fetchone()[0])
        finally:
            conn.close()

    def ingest_chunks(
        self,
        spec: CollectionSpec,
        chunks: Sequence[Chunk],
        embeddings: np.ndarray,
        *,
        full_snapshot: bool = False,
    ) -> IngestResult:
        """Upsert incrementally, or ingest and verify an immutable full ID set.

        Full ingest refuses unexpected existing IDs. It never deletes chunks
        to reconcile inconsistent input for a previously identified corpus.
        Incremental writes can extend that set. A subsequent full ingest
        must contain the extended set or use a different collection identity.
        The connection uses READ COMMITTED for visibility after a competing insert.
        """
        t0 = time.perf_counter()
        try:
            arr = np.asarray(embeddings)
        except (ValueError, TypeError) as exc:
            raise PgVectorIntegrityError("Invalid embeddings matrix") from exc
        if arr.ndim != 2:
            raise PgVectorIntegrityError(f"Expected 2-D embeddings matrix, got shape {arr.shape}")
        if arr.shape[0] != len(chunks):
            raise PgVectorIntegrityError(
                f"Embeddings row count ({arr.shape[0]}) does not match chunks ({len(chunks)})"
            )
        if arr.shape[1] != int(spec.embedding_dim):
            raise PgVectorIntegrityError(
                f"Embedding dimension mismatch: expected {spec.embedding_dim}, got {arr.shape[1]}"
            )
        if full_snapshot and not chunks:
            raise PgVectorIntegrityError("Full snapshot cannot be empty")

        chunk_ids = [c.chunk_id for c in chunks]
        if len(set(chunk_ids)) != len(chunk_ids):
            raise PgVectorIntegrityError("Duplicate chunk_id detected in ingestion batch")

        norm_arr = validated_vectors(arr, ndim=2, dimension=spec.embedding_dim)
        conn = self._connect()
        try:
            with conn:
                with conn.cursor() as cur:
                    cur.execute("SET TRANSACTION ISOLATION LEVEL READ COMMITTED")
                    cur.execute(
                        "INSERT INTO rag_collections ("
                        "collection_id, corpus_sha256, embedding_model, embedding_revision, "
                        "embedding_dim, parser_version, index_version, encoder_options"
                        ") VALUES (%s, %s, %s, %s, %s, %s, %s, %s::jsonb) "
                        "ON CONFLICT DO NOTHING",
                        (
                            spec.collection_id,
                            spec.corpus_sha256,
                            spec.embedding_model,
                            spec.embedding_revision,
                            int(spec.embedding_dim),
                            spec.parser_version,
                            spec.index_version,
                            json.dumps(self._encoder_options(spec)),
                        ),
                    )
                    # A separate statement sees the concurrent winner under READ COMMITTED.
                    # Hold its row lock through metadata validation and all chunk writes.
                    self._validate_collection_row(cur, spec, lock=True)
                    cur.execute(
                        "UPDATE rag_collections SET updated_at = NOW() WHERE collection_id = %s",
                        (spec.collection_id,),
                    )
                    if full_snapshot:
                        cur.execute("SELECT chunk_id FROM rag_chunks WHERE collection_id = %s", (spec.collection_id,))
                        existing_ids = {row[0] for row in cur.fetchall()}
                        if existing_ids and existing_ids != set(chunk_ids):
                            raise PgVectorIntegrityError("Existing full snapshot chunk IDs differ from input")
                    upsert_sql = (
                        "INSERT INTO rag_chunks ("
                        "collection_id, chunk_id, doc_id, ticker, company_name, cik, "
                        "accession_number, form, fiscal_period, period_end, filing_date, "
                        "section, subheading, anchor, ordinal, page, source_url, "
                        "chunk_text, char_len, embedding"
                        ") VALUES ("
                        "%s, %s, %s, %s, %s, %s, %s, %s, %s, %s::date, %s::date, "
                        "%s, %s, %s, %s, %s, %s, %s, %s, %s::vector"
                        ") ON CONFLICT (collection_id, chunk_id) DO UPDATE SET "
                        "doc_id = EXCLUDED.doc_id, "
                        "ticker = EXCLUDED.ticker, "
                        "company_name = EXCLUDED.company_name, "
                        "cik = EXCLUDED.cik, "
                        "accession_number = EXCLUDED.accession_number, "
                        "form = EXCLUDED.form, "
                        "fiscal_period = EXCLUDED.fiscal_period, "
                        "period_end = EXCLUDED.period_end, "
                        "filing_date = EXCLUDED.filing_date, "
                        "section = EXCLUDED.section, "
                        "subheading = EXCLUDED.subheading, "
                        "anchor = EXCLUDED.anchor, "
                        "ordinal = EXCLUDED.ordinal, "
                        "page = EXCLUDED.page, "
                        "source_url = EXCLUDED.source_url, "
                        "chunk_text = EXCLUDED.chunk_text, "
                        "char_len = EXCLUDED.char_len, "
                        "embedding = EXCLUDED.embedding"
                    )
                    for chunk, vec in zip(chunks, norm_arr):
                        parse_iso_date(chunk.period_end, "period_end")
                        parse_iso_date(chunk.filing_date, "filing_date")
                        cur.execute(
                            upsert_sql,
                            (
                                spec.collection_id,
                                chunk.chunk_id,
                                chunk.doc_id,
                                chunk.ticker.upper(),
                                chunk.company_name,
                                chunk.cik,
                                chunk.accession_number,
                                chunk.form.upper(),
                                chunk.fiscal_period,
                                chunk.period_end,
                                chunk.filing_date,
                                chunk.section,
                                chunk.subheading,
                                chunk.anchor,
                                int(chunk.ordinal),
                                chunk.page,
                                chunk.source_url,
                                chunk.text,
                                int(chunk.char_len),
                                _vector_to_pg_literal(vec),
                            ),
                        )
                    if full_snapshot:
                        cur.execute(
                            "SELECT chunk_id FROM rag_chunks WHERE collection_id = %s",
                            (spec.collection_id,),
                        )
                        persisted_ids = [row[0] for row in cur.fetchall()]
                        total_rows = len(persisted_ids)
                        if total_rows != len(chunk_ids) or set(persisted_ids) != set(chunk_ids):
                            raise PgVectorIntegrityError("Stored full snapshot chunk IDs differ from input")
                    else:
                        cur.execute(
                            "SELECT COUNT(*) FROM rag_chunks WHERE collection_id = %s",
                            (spec.collection_id,),
                        )
                        total_rows = int(cur.fetchone()[0])
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return IngestResult(
                collection_id=spec.collection_id,
                rows_upserted=len(chunks),
                total_rows_in_collection=total_rows,
                embedding_dim=int(spec.embedding_dim),
                duration_ms=elapsed_ms,
            )
        finally:
            conn.close()

    def search_vector_timed(
        self,
        spec: CollectionSpec,
        query_vec: np.ndarray,
        *,
        query_filter: QueryFilter | None = None,
        top_k: int = 5,
        timings: dict[str, float] | None = None,
    ) -> tuple[list[RetrievedHit], float]:
        """Exact cosine search with hard SQL pre-filters, returning (hits, db_only_ms)."""
        if top_k <= 0:
            return [], 0.0
        q_norm = validated_vectors(query_vec, ndim=1, dimension=spec.embedding_dim)
        q_lit = _vector_to_pg_literal(q_norm)
        sql, params = build_exact_cosine_query(spec.collection_id, q_lit, query_filter, top_k)

        started = time.perf_counter()
        conn = self._connect()
        if timings is not None:
            timings["connection_ms"] = (time.perf_counter() - started) * 1000
        try:
            with conn.cursor() as cur:
                self._validate_collection_row(cur, spec)
                t0 = time.perf_counter()
                cur.execute(sql, params)
                rows = cur.fetchall()
                db_ms = (time.perf_counter() - t0) * 1000.0
        finally:
            conn.close()

        hits: list[RetrievedHit] = []
        for rank, row in enumerate(rows, start=1):
            chunk = Chunk(
                chunk_id=str(row[0]),
                doc_id=str(row[1]),
                ticker=str(row[2]).upper(),
                company_name=str(row[3]),
                cik=str(row[4]),
                accession_number=str(row[5]),
                form=str(row[6]).upper(),
                fiscal_period=str(row[7]),
                period_end=str(row[8]),
                filing_date=str(row[9]),
                source_url=str(row[10]),
                section=str(row[11]),
                subheading=str(row[12]),
                anchor=str(row[13]) if row[13] is not None else None,
                ordinal=int(row[14]),
                page=int(row[15]) if row[15] is not None else None,
                text=str(row[16]),
                char_len=int(row[17]),
            )
            score = round(float(row[18]), 12)
            if not math.isfinite(score):
                raise PgVectorIntegrityError("Non-finite PostgreSQL cosine score")
            hits.append(RetrievedHit(chunk_id=chunk.chunk_id, score=score, rank=rank, chunk=chunk))
        return hits, db_ms

    def search_vector(
        self,
        spec: CollectionSpec,
        query_vec: np.ndarray,
        *,
        query_filter: QueryFilter | None = None,
        top_k: int = 5,
    ) -> list[RetrievedHit]:
        hits, _ = self.search_vector_timed(spec, query_vec, query_filter=query_filter, top_k=top_k)
        return hits

    def search(
        self,
        spec: CollectionSpec,
        query: str,
        encoder: DenseEncoder,
        *,
        query_filter: QueryFilter | None = None,
        top_k: int = 5,
    ) -> list[RetrievedHit]:
        spec.validate_encoder(encoder)
        q_vec = encoder.encode_query(query)
        return self.search_vector(spec, q_vec, query_filter=query_filter, top_k=top_k)
