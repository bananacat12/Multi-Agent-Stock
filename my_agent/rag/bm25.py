from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from typing import Any

from .filters import filter_chunks
from .models import Chunk, QueryFilter, RetrievedHit

BM25_TOKENIZER_NAME = "unicode_nfkc_lower_word_v1"
DEFAULT_BM25_K1 = 1.5
DEFAULT_BM25_B = 0.75

# Matches alphanumeric tokens including decimals/percentages/hyphens like 10-q, 2026, 39.5%, $95.4
_TOKEN_RE = re.compile(r"[^\W_]+(?:[.\-][^\W_]+)*%?", re.UNICODE)


def tokenize_bm25(text: str) -> list[str]:
    """Deterministic lexical tokenizer documented in the benchmark manifest."""
    normalized = unicodedata.normalize("NFKC", text).lower()
    raw_tokens = _TOKEN_RE.findall(normalized)
    tokens: list[str] = []
    for tok in raw_tokens:
        cleaned = tok.strip(".-")
        if cleaned:
            tokens.append(cleaned)
    return tokens


class BM25Index:
    """Pure-Python BM25Okapi index with deterministic chunk_id tie-breaking."""

    def __init__(
        self,
        chunks: list[Chunk],
        *,
        k1: float = DEFAULT_BM25_K1,
        b: float = DEFAULT_BM25_B,
        doc_term_freqs: list[dict[str, int]] | None = None,
        doc_lengths: list[int] | None = None,
        df: dict[str, int] | None = None,
        avgdl: float | None = None,
    ) -> None:
        self.chunks = list(chunks)
        self.k1 = float(k1)
        self.b = float(b)
        self.tokenizer_name = BM25_TOKENIZER_NAME
        self._chunk_pos = {c.chunk_id: i for i, c in enumerate(self.chunks)}

        if doc_term_freqs is not None and doc_lengths is not None and df is not None and avgdl is not None:
            self.doc_term_freqs = doc_term_freqs
            self.doc_lengths = doc_lengths
            self.df = df
            self.avgdl = float(avgdl)
        else:
            self.doc_term_freqs = []
            self.doc_lengths = []
            df_counter: Counter[str] = Counter()
            for chunk in self.chunks:
                # Index heading + body text together so section/subheading terms are searchable.
                full_text = f"{chunk.subheading}\n{chunk.text}" if chunk.subheading else chunk.text
                tokens = tokenize_bm25(full_text)
                tf = Counter(tokens)
                self.doc_term_freqs.append(dict(tf))
                self.doc_lengths.append(len(tokens))
                for term in tf:
                    df_counter[term] += 1
            self.df = dict(df_counter)
            self.avgdl = (sum(self.doc_lengths) / len(self.doc_lengths)) if self.doc_lengths else 0.0

        self.num_docs = len(self.chunks)

    def _idf(self, term: str) -> float:
        n_q = self.df.get(term, 0)
        if n_q == 0 or self.num_docs == 0:
            return 0.0
        # Standard BM25+ / Robertson-Sparck Jones smooth IDF (always > 0 for in-corpus terms).
        return math.log(1.0 + (self.num_docs - n_q + 0.5) / (n_q + 0.5))

    def score_document(self, query_tokens: list[str], doc_idx: int) -> float:
        if not query_tokens or self.avgdl <= 0.0:
            return 0.0
        tf_map = self.doc_term_freqs[doc_idx]
        dl = self.doc_lengths[doc_idx]
        denom_base = self.k1 * (1.0 - self.b + self.b * (dl / self.avgdl))
        score = 0.0
        for term in query_tokens:
            tf = tf_map.get(term, 0)
            if tf <= 0:
                continue
            idf = self._idf(term)
            score += idf * ((tf * (self.k1 + 1.0)) / (tf + denom_base))
        return score

    def search(
        self,
        query: str,
        *,
        query_filter: QueryFilter | None = None,
        top_k: int = 5,
    ) -> list[RetrievedHit]:
        qf = (query_filter or QueryFilter()).normalized()
        eligible = filter_chunks(self.chunks, qf)
        if not eligible or top_k <= 0:
            return []
        query_tokens = tokenize_bm25(query)
        if not query_tokens:
            return []

        scored: list[tuple[float, str, Chunk]] = []
        for chunk in eligible:
            idx = self._chunk_pos[chunk.chunk_id]
            s = self.score_document(query_tokens, idx)
            if s > 0.0:
                scored.append((round(s, 12), chunk.chunk_id, chunk))

        # Deterministic tie-break: higher score first, then ascending chunk_id.
        scored.sort(key=lambda item: (-item[0], item[1]))
        return [
            RetrievedHit(chunk_id=cid, score=score, rank=rank, chunk=chunk)
            for rank, (score, cid, chunk) in enumerate(scored[:top_k], start=1)
        ]

    def config(self) -> dict[str, Any]:
        return {
            "algorithm": "bm25_okapi",
            "tokenizer": self.tokenizer_name,
            "k1": self.k1,
            "b": self.b,
            "tie_break": "ascending_chunk_id",
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "config": self.config(),
            "avgdl": self.avgdl,
            "df": self.df,
            "doc_lengths": self.doc_lengths,
            "doc_term_freqs": self.doc_term_freqs,
        }

    @classmethod
    def from_dict(cls, chunks: list[Chunk], data: dict[str, Any]) -> "BM25Index":
        cfg = data.get("config") or {}
        if len(data["doc_lengths"]) != len(chunks) or len(data["doc_term_freqs"]) != len(chunks):
            raise ValueError("BM25 index length does not match chunks length.")
        return cls(
            chunks,
            k1=float(cfg.get("k1", DEFAULT_BM25_K1)),
            b=float(cfg.get("b", DEFAULT_BM25_B)),
            doc_term_freqs=data["doc_term_freqs"],
            doc_lengths=data["doc_lengths"],
            df=data["df"],
            avgdl=float(data["avgdl"]),
        )
