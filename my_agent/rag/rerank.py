"""CPU cross-encoder reranking of prefiltered Hybrid RRF candidates."""
from __future__ import annotations

from dataclasses import replace
from math import isfinite
import time
from typing import Any, Protocol

from .models import RetrievedHit

MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
REVISION = "c5ee24cb16019beea0893ab7796b1df96625c6b8"
BGE_MODEL = "BAAI/bge-reranker-large"
BGE_REVISION = "55611d7bca2a7133960a6d3b71e083071bbfc312"
POOL = 10
MAX_LENGTH = 512
BGE_MAX_LENGTH = 512
DEFAULT_BATCH_SIZE = 16


class Reranker(Protocol):
    def score(self, query: str, passages: list[str]) -> list[float]: ...


class CrossEncoderReranker:
    """Shared CPU cross-encoder adapter with pinned revision, offline cache, batching, and truncation telemetry."""

    def __init__(
        self,
        model_name: str,
        revision: str,
        *,
        max_length: int = MAX_LENGTH,
        local_files_only: bool = True,
        batch_size: int = DEFAULT_BATCH_SIZE,
    ):
        if max_length <= 0:
            raise ValueError("max_length must be positive")
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.model_name = model_name
        self.revision = revision
        self.max_length = max_length
        self.local_files_only = local_files_only
        self.batch_size = batch_size
        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name, revision=revision, local_files_only=local_files_only
        )
        self.model = (
            AutoModelForSequenceClassification.from_pretrained(
                model_name,
                revision=revision,
                local_files_only=local_files_only,
                use_safetensors=True,
            )
            .cpu()
            .eval()
        )
        self.reset_stats()

    def reset_stats(self) -> None:
        self._total_calls = 0
        self._total_pairs = 0
        self._truncated_pairs = 0
        self._max_observed_tokens = 0
        self._call_latencies_ms: list[float] = []

    def get_stats(self) -> dict[str, Any]:
        return {
            "model": self.model_name,
            "revision": self.revision,
            "max_length": self.max_length,
            "batch_size": self.batch_size,
            "device": "cpu",
            "total_calls": self._total_calls,
            "total_pairs": self._total_pairs,
            "truncated_pairs": self._truncated_pairs,
            "max_observed_tokens": self._max_observed_tokens,
            "total_rerank_ms": round(sum(self._call_latencies_ms), 3),
            "call_latencies_ms": [round(v, 3) for v in self._call_latencies_ms],
        }

    def _audit_truncation(self, query: str, passages: list[str]) -> None:
        encoded = self.tokenizer(
            [query] * len(passages),
            passages,
            truncation=False,
            padding=False,
            add_special_tokens=True,
        )
        for ids in encoded["input_ids"]:
            n_tok = len(ids)
            if n_tok > self._max_observed_tokens:
                self._max_observed_tokens = n_tok
            if n_tok > self.max_length:
                self._truncated_pairs += 1

    def score(self, query: str, passages: list[str]) -> list[float]:
        if not passages:
            return []
        t0 = time.perf_counter()
        self._audit_truncation(query, passages)
        scores: list[float] = []
        with self.torch.inference_mode():
            for start in range(0, len(passages), self.batch_size):
                chunk = passages[start : start + self.batch_size]
                batch = self.tokenizer(
                    [query] * len(chunk),
                    chunk,
                    padding=True,
                    truncation="longest_first",
                    max_length=self.max_length,
                    return_tensors="pt",
                )
                logits = self.model(**batch).logits
                if logits.ndim > 1 and logits.shape[-1] == 1:
                    logits = logits.squeeze(-1)
                batch_scores = [float(x) for x in logits.reshape(-1).tolist()]
                scores.extend(batch_scores)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self._total_calls += 1
        self._total_pairs += len(passages)
        self._call_latencies_ms.append(elapsed_ms)
        if len(scores) != len(passages) or not all(isfinite(s) for s in scores):
            raise ValueError("Expected one finite cross-encoder score per candidate")
        return scores


class MiniLMReranker(CrossEncoderReranker):
    def __init__(
        self,
        *,
        model_name: str = MODEL,
        revision: str = REVISION,
        max_length: int = MAX_LENGTH,
        local_files_only: bool = True,
        batch_size: int = DEFAULT_BATCH_SIZE,
    ):
        super().__init__(
            model_name=model_name,
            revision=revision,
            max_length=max_length,
            local_files_only=local_files_only,
            batch_size=batch_size,
        )


class BGEReranker(CrossEncoderReranker):
    def __init__(
        self,
        *,
        model_name: str = BGE_MODEL,
        revision: str = BGE_REVISION,
        max_length: int = BGE_MAX_LENGTH,
        local_files_only: bool = True,
        batch_size: int = DEFAULT_BATCH_SIZE,
    ):
        super().__init__(
            model_name=model_name,
            revision=revision,
            max_length=max_length,
            local_files_only=local_files_only,
            batch_size=batch_size,
        )


def rerank(query: str, hits: list[RetrievedHit], scorer: Reranker, top_k: int) -> list[RetrievedHit]:
    if not hits or top_k <= 0:
        return []
    scores = scorer.score(query, [h.chunk.text for h in hits])
    if len(scores) != len(hits) or not all(isfinite(s) for s in scores):
        raise ValueError("Expected one finite cross-encoder score per candidate")
    pairs = sorted(zip(scores, hits), key=lambda pair: (-pair[0], pair[1].rank, pair[1].chunk_id))
    return [replace(hit, rank=i, score=score) for i, (score, hit) in enumerate(pairs[:top_k], 1)]
