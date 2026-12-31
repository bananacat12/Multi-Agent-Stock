"""Rank fusion over the two existing, metadata-filtered indexes."""
from dataclasses import dataclass
from time import perf_counter

from .dense import DenseEncoder
from .index import RagIndex
from .models import QueryFilter, RetrievedHit


@dataclass(frozen=True)
class RRFConfig:
    candidate_k: int = 20
    k_rrf: int = 60


def fuse(bm25: list[RetrievedHit], dense: list[RetrievedHit], *, top_k: int, k_rrf: int = 60):
    if k_rrf < 0 or top_k < 0:
        raise ValueError("Ranks and limits must be nonnegative")
    scores = {}
    chunks = {}
    for hits in (bm25, dense):
        seen = set()
        for rank, hit in enumerate(hits, 1):
            key = hit.chunk_id
            if key in seen or (key in chunks and chunks[key] != hit.chunk):
                raise ValueError(f"Duplicate or inconsistent chunk {key}")
            seen.add(key)
            chunks[key] = hit.chunk
            scores[key] = scores.get(key, 0.0) + 1 / (k_rrf + rank)
    scores = {key: round(score, 12) for key, score in scores.items()}
    keys = sorted(scores, key=lambda key: (-scores[key], key))[:top_k]
    lexical = {h.chunk_id: h.score for h in bm25}
    semantic = {h.chunk_id: h.score for h in dense}
    return [RetrievedHit(key, scores[key], rank, chunks[key], lexical.get(key), semantic.get(key))
            for rank, key in enumerate(keys, 1)]


def hybrid_search(index: RagIndex, encoder: DenseEncoder, query: str, *,
                  query_filter: QueryFilter, top_k: int, config: RRFConfig = RRFConfig()):
    if index.dense is None or config.candidate_k < max(20, top_k):
        raise ValueError("Hybrid requires a dense index and candidate_k >= max(20, top_k)")
    scope = query_filter.normalized()
    lexical = index.bm25.search(query, query_filter=scope, top_k=config.candidate_k)
    semantic = index.dense.search(query, encoder, query_filter=scope, top_k=config.candidate_k)
    start = perf_counter()
    hits = fuse(lexical, semantic, top_k=top_k, k_rrf=config.k_rrf)
    return hits, (perf_counter() - start) * 1000
