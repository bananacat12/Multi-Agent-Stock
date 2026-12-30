from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Protocol, Sequence

import numpy as np

from .filters import filter_chunks
from .models import Chunk, QueryFilter, RetrievedHit

DEFAULT_E5_MODEL = "intfloat/multilingual-e5-small"
DEFAULT_E5_REVISION = "614241f622f53c4eeff9890bdc4f31cfecc418b3"
E5_QUERY_PREFIX = "query: "
E5_PASSAGE_PREFIX = "passage: "
DEFAULT_E5_MAX_SEQ_LENGTH = 512


class TruncationError(ValueError):
    """Raised when on_truncate='error' and one or more chunks exceed encoder max_seq_length."""


@dataclass(frozen=True)
class TruncationEntry:
    chunk_id: str
    token_count: int
    max_seq_length: int
    overflow_tokens: int


@dataclass(frozen=True)
class TruncationReport:
    model_name: str
    revision: str
    max_seq_length: int
    total_chunks: int
    truncated_count: int
    max_observed_tokens: int
    truncated_chunks: tuple[TruncationEntry, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_name": self.model_name,
            "revision": self.revision,
            "max_seq_length": self.max_seq_length,
            "total_chunks": self.total_chunks,
            "truncated_count": self.truncated_count,
            "max_observed_tokens": self.max_observed_tokens,
            "truncated_chunks": [asdict(e) for e in self.truncated_chunks],
        }


class DenseEncoder(Protocol):
    model_name: str
    revision: str
    max_seq_length: int
    embedding_dim: int
    query_prefix: str
    passage_prefix: str

    def count_tokens(self, text: str) -> int:
        ...

    def encode_passages(self, texts: Sequence[str]) -> np.ndarray:
        ...

    def encode_query(self, text: str) -> np.ndarray:
        ...

    def config(self) -> dict[str, Any]:
        ...


def format_passage_text(chunk: Chunk) -> str:
    if chunk.subheading:
        return f"{chunk.subheading}\n{chunk.text}"
    return chunk.text


def _l2_normalize(matrix: np.ndarray) -> np.ndarray:
    arr = np.asarray(matrix, dtype=np.float32)
    if arr.ndim == 1:
        norm = float(np.linalg.norm(arr))
        return arr / norm if norm > 0.0 else arr
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    safe = np.where(norms > 0.0, norms, 1.0)
    return arr / safe


EMBEDDING_COMPATIBILITY_KEYS = (
    "model_name", "revision", "normalize_embeddings", "query_prefix", "passage_prefix", "max_seq_length",
)


def validate_encoder_config(
    encoder: DenseEncoder, expected: dict[str, Any] | None = None, *, dimension: int | None = None,
) -> dict[str, Any]:
    config_fn = getattr(encoder, "config", None)
    config = config_fn() if callable(config_fn) else None
    if not isinstance(config, dict):
        raise ValueError("Missing encoder provenance")
    field_types = (str, str, bool, str, str, int)
    for key, field_type in zip(EMBEDDING_COMPATIBILITY_KEYS, field_types):
        value = config.get(key)
        if type(value) is not field_type or (expected is not None and type(expected.get(key)) is not field_type):
            raise ValueError(f"Missing or invalid encoder provenance for {key}")
        actual = getattr(encoder, key, None)
        if key == "normalize_embeddings" and not hasattr(encoder, key):
            actual = value
        if actual is None:
            raise ValueError(f"Missing encoder provenance attribute for {key}")
        if type(actual) is not field_type or actual != value or (expected is not None and expected[key] != value):
            raise ValueError(f"Encoder provenance mismatch for {key}")
    if not config["model_name"].strip() or not config["revision"].strip() or config["max_seq_length"] <= 0:
        raise ValueError("Invalid encoder model, revision or maximum sequence length")
    declared_dimension = getattr(encoder, "embedding_dim", None)
    if isinstance(declared_dimension, (bool, np.bool_)) or not isinstance(declared_dimension, (int, np.integer)):
        raise ValueError("Invalid declared embedding dimension")
    if declared_dimension <= 0 or (dimension is not None and declared_dimension != dimension):
        raise ValueError("Encoder embedding dimension mismatch")
    if "embedding_dim" in config and (
        type(config["embedding_dim"]) is not int or config["embedding_dim"] != declared_dimension
    ):
        raise ValueError("Encoder provenance mismatch for embedding_dim")
    return config


def normalize_cosine_vectors(
    vectors: np.ndarray, *, ndim: int, dimension: int | None = None,
) -> np.ndarray:
    """Validate float32 cosine inputs, then check the resulting unit vectors."""
    if dimension is not None and (
        isinstance(dimension, (bool, np.bool_)) or not isinstance(dimension, (int, np.integer)) or dimension < 1
    ):
        raise ValueError("Invalid embedding dimension")
    with np.errstate(over="ignore", invalid="ignore", under="ignore", divide="ignore"):
        raw = np.asarray(vectors)
        if raw.dtype.kind not in "fiu":
            raise ValueError("Embedding values must be real numbers")
        arr = np.asarray(raw, dtype=np.float32)
        if arr.ndim != ndim:
            raise ValueError(f"Expected {ndim}-D embedding input, got shape {arr.shape}")
        if arr.shape[-1] == 0 or (dimension is not None and arr.shape[-1] != dimension):
            raise ValueError(f"Embedding dimension mismatch: expected {dimension}, got shape {arr.shape}")
        if not np.isfinite(arr).all():
            raise ValueError("Embedding contains NaN or infinite values")
        norms = np.linalg.norm(arr, axis=-1)
        if not np.isfinite(norms).all() or np.any(norms == 0):
            raise ValueError("Embedding has zero or non-finite norm")
        normalized = _l2_normalize(arr)
        normalized_norms = np.linalg.norm(normalized, axis=-1)
        if not np.isfinite(normalized).all() or not np.allclose(normalized_norms, 1.0, rtol=1e-5, atol=0):
            raise ValueError("Invalid embedding normalization result")
    return normalized


def audit_truncation(
    chunks: Sequence[Chunk],
    encoder: DenseEncoder,
    *,
    on_truncate: str = "report",
) -> TruncationReport:
    """Inspect every passage's token length before indexing and report or reject truncations."""
    if on_truncate not in {"report", "error"}:
        raise ValueError(f"Unsupported on_truncate policy: {on_truncate!r}")
    truncated: list[TruncationEntry] = []
    max_observed = 0
    for chunk in chunks:
        prefixed = f"{encoder.passage_prefix}{format_passage_text(chunk)}"
        tok_count = int(encoder.count_tokens(prefixed))
        if tok_count > max_observed:
            max_observed = tok_count
        if tok_count > encoder.max_seq_length:
            truncated.append(
                TruncationEntry(
                    chunk_id=chunk.chunk_id,
                    token_count=tok_count,
                    max_seq_length=encoder.max_seq_length,
                    overflow_tokens=tok_count - encoder.max_seq_length,
                )
            )
    report = TruncationReport(
        model_name=encoder.model_name,
        revision=encoder.revision,
        max_seq_length=encoder.max_seq_length,
        total_chunks=len(chunks),
        truncated_count=len(truncated),
        max_observed_tokens=max_observed,
        truncated_chunks=tuple(truncated),
    )
    if on_truncate == "error" and truncated:
        ids = ", ".join(e.chunk_id for e in truncated[:5])
        raise TruncationError(
            f"{len(truncated)} chunks exceed max_seq_length={encoder.max_seq_length}: {ids}"
        )
    return report


class E5DenseEncoder:
    """CPU dense encoder for intfloat/multilingual-e5-small with pinned HF revision."""

    def __init__(
        self,
        model_name: str = DEFAULT_E5_MODEL,
        revision: str = DEFAULT_E5_REVISION,
        *,
        batch_size: int = 32,
        local_files_only: bool = False,
        max_seq_length: int = DEFAULT_E5_MAX_SEQ_LENGTH,
    ) -> None:
        # Lazy import so offline tests and Render backend do not require torch/transformers.
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self.revision = revision
        self.batch_size = int(batch_size)
        self.query_prefix = E5_QUERY_PREFIX
        self.passage_prefix = E5_PASSAGE_PREFIX
        self.device = "cpu"
        self.local_files_only = bool(local_files_only)

        self._model = SentenceTransformer(
            model_name,
            device="cpu",
            revision=revision,
            local_files_only=local_files_only,
        )
        self._model.max_seq_length = int(max_seq_length)
        self.max_seq_length = int(self._model.max_seq_length)
        self._tokenizer = self._model.tokenizer
        self.embedding_dim = self._model.get_sentence_embedding_dimension()

    def count_tokens(self, text: str) -> int:
        encoded = self._tokenizer(text, add_special_tokens=True, truncation=False)
        return len(encoded["input_ids"])

    def encode_passages(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        prefixed = [f"{self.passage_prefix}{t}" for t in texts]
        vectors = self._model.encode(
            prefixed,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return normalize_cosine_vectors(vectors, ndim=2)

    def encode_query(self, text: str) -> np.ndarray:
        prefixed = f"{self.query_prefix}{text}"
        vec = self._model.encode(
            [prefixed],
            batch_size=1,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )[0]
        return normalize_cosine_vectors(vec, ndim=1)

    def config(self) -> dict[str, Any]:
        return {
            "algorithm": "dense_cosine",
            "model_name": self.model_name,
            "revision": self.revision,
            "device": self.device,
            "max_seq_length": self.max_seq_length,
            "query_prefix": self.query_prefix,
            "passage_prefix": self.passage_prefix,
            "normalize_embeddings": True,
            "tie_break": "ascending_chunk_id",
        }


class DenseIndex:
    """In-memory dense cosine index with deterministic chunk_id tie-breaking."""

    def __init__(
        self,
        chunks: list[Chunk],
        embeddings: np.ndarray,
        encoder_config: dict[str, Any],
    ) -> None:
        arr = np.asarray(embeddings)
        if arr.ndim != 2:
            raise ValueError(f"Expected 2-D dense embeddings, got shape {arr.shape}")
        if len(chunks) != arr.shape[0]:
            raise ValueError(
                f"Dense embeddings row count ({arr.shape[0]}) does not match chunks ({len(chunks)})."
            )
        self.chunks = list(chunks)
        self.embeddings = normalize_cosine_vectors(arr, ndim=2, dimension=encoder_config.get("embedding_dim"))
        self.encoder_config = dict(encoder_config)
        self._chunk_pos = {c.chunk_id: i for i, c in enumerate(self.chunks)}

    @classmethod
    def build(
        cls,
        chunks: list[Chunk],
        encoder: DenseEncoder,
        *,
        on_truncate: str = "report",
    ) -> tuple["DenseIndex", TruncationReport]:
        config = validate_encoder_config(encoder)
        dimension = int(encoder.embedding_dim)
        report = audit_truncation(chunks, encoder, on_truncate=on_truncate)
        texts = [format_passage_text(c) for c in chunks]
        embeddings = encoder.encode_passages(texts)
        return cls(chunks, embeddings, {**config, "embedding_dim": dimension}), report

    def search_vector(
        self,
        query_vec: np.ndarray,
        *,
        query_filter: QueryFilter | None = None,
        top_k: int = 5,
    ) -> list[RetrievedHit]:
        if top_k <= 0 or self.embeddings.size == 0:
            return []
        q = normalize_cosine_vectors(query_vec, ndim=1, dimension=self.embeddings.shape[1])
        qf = (query_filter or QueryFilter()).normalized()
        eligible = filter_chunks(self.chunks, qf)
        if not eligible:
            return []
        indices = [self._chunk_pos[c.chunk_id] for c in eligible]
        sub_matrix = self.embeddings[indices]
        scores = sub_matrix @ q
        if not np.isfinite(scores).all():
            raise ValueError("Non-finite dense cosine score")

        # Round to 12 decimals before tie-breaking so float noise does not scramble exact ties.
        scored = [
            (round(float(score), 12), chunk.chunk_id, chunk)
            for chunk, score in zip(eligible, scores)
        ]
        scored.sort(key=lambda item: (-item[0], item[1]))
        return [
            RetrievedHit(chunk_id=cid, score=score, rank=rank, chunk=chunk)
            for rank, (score, cid, chunk) in enumerate(scored[:top_k], start=1)
        ]

    def search(
        self,
        query: str,
        encoder: DenseEncoder,
        *,
        query_filter: QueryFilter | None = None,
        top_k: int = 5,
    ) -> list[RetrievedHit]:
        validate_encoder_config(encoder, self.encoder_config, dimension=self.embeddings.shape[1])
        query_vec = encoder.encode_query(query)
        return self.search_vector(query_vec, query_filter=query_filter, top_k=top_k)
