"""Offline, per-process adapter for the approved SEC index."""
from __future__ import annotations

import asyncio
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from decimal import localcontext
import hashlib
import json
import os
from pathlib import Path
import re
import threading
import time

from ..orchestration.filings_request import FilingsError
from .index import RagIndex, load_rag_index
from .models import QueryFilter
from .parser import PARSER_VERSION, TABLE_POLICY
from .public_contract import COMPARISON_CONTEXT, publish_answer
from .qa import QAConfig, answer_query

HASH = re.compile(r"[0-9a-f]{64}")
REQUIRED_FILES = {"chunks.jsonl", "bm25.json"}
OPTIONAL_FILES = {"dense_embeddings.npy", "truncation_report.json"}


@dataclass(frozen=True)
class ApprovedIndex:
    index: RagIndex
    snapshot_id: str


def load_approved_index(directory: Path, expected_hash: str) -> ApprovedIndex:
    directory = directory.resolve(strict=True)

    def artifact(name: str) -> Path:
        path = directory / name
        if path.resolve(strict=True).parent != directory or path.is_symlink() or not path.is_file():
            raise ValueError("Index component must be a regular file inside the index directory")
        return path

    manifest_path = artifact("index_manifest.json")
    if manifest_path.stat().st_size > 65536:
        raise ValueError("Index manifest exceeds the supported size")
    content = manifest_path.read_bytes()
    if not HASH.fullmatch(expected_hash) or hashlib.sha256(content).hexdigest() != expected_hash:
        raise ValueError("Index manifest did not match the approved hash")
    manifest = json.loads(content)
    if (manifest["index_version"] != "phase3-local-v1" or manifest["parser_version"] != PARSER_VERSION
            or manifest["table_policy"] != TABLE_POLICY or not HASH.fullmatch(manifest["corpus_sha256"])):
        raise ValueError("Unsupported index manifest")
    files = manifest["files"]
    if (not isinstance(files, dict) or not REQUIRED_FILES <= files.keys()
            or files.keys() - REQUIRED_FILES - OPTIONAL_FILES
            or bool(manifest["dense_config"]) != ("dense_embeddings.npy" in files)):
        raise ValueError("Invalid index component list")
    for name, digest in files.items():
        artifact(name)
        if not HASH.fullmatch(digest):
            raise ValueError("Invalid index component digest")
    index = load_rag_index(directory, verify_hashes=True)
    if index.manifest != manifest or not index.chunks or len(index.chunk_by_id) != len(index.chunks):
        raise ValueError("Invalid index content")
    if index.bm25.config() != manifest["bm25_config"]:
        raise ValueError("Invalid BM25 configuration")
    return ApprovedIndex(index, expected_hash)


@dataclass(frozen=True)
class FilingsResult:
    reply: str
    filings: dict
    qa_ms: float
    queue_ms: float


class FilingsService:
    def __init__(self, *, workers: int = 2, timeout: float = 10):
        self.timeout = timeout
        self._executor = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="sec-filings")
        self._slots = threading.BoundedSemaphore(workers)
        self._load_lock = threading.Lock()
        self._loading: Future | None = None

    async def ready(self) -> ApprovedIndex:
        with self._load_lock:
            if self._loading is None:
                self._loading = self._executor.submit(
                    load_approved_index, Path(os.getenv("STOCK_RAG_INDEX_DIR", "")),
                    os.getenv("STOCK_RAG_INDEX_SHA256", "").strip().lower(),
                )
            loading = self._loading
        try:
            return await self._wait(loading)
        except Exception:
            raise FilingsError("filings_unavailable") from None

    async def _wait(self, future: Future):
        waiting = asyncio.wrap_future(future)
        try:
            return await asyncio.wait_for(asyncio.shield(waiting), self.timeout)
        except (TimeoutError, asyncio.CancelledError):
            # Consume any late exception without cancelling the running thread.
            waiting.add_done_callback(lambda completed: completed.exception() if not completed.cancelled() else None)
            raise

    async def answer(self, question: str, filters: dict) -> FilingsResult:
        index = await self.ready()
        if not self._slots.acquire(blocking=False):
            raise FilingsError("filings_busy")
        submitted = time.perf_counter()
        try:
            running = self._executor.submit(self._answer, index, question, filters, submitted)
        except Exception:
            self._slots.release()
            raise
        running.add_done_callback(lambda _: self._slots.release())
        try:
            return await self._wait(running)
        except TimeoutError:
            raise FilingsError("filings_timeout") from None
        except FilingsError:
            raise
        except Exception:
            raise FilingsError("filings_workflow_error") from None

    @staticmethod
    def _answer(approved: ApprovedIndex, question: str, filters: dict, submitted: float) -> FilingsResult:
        started = time.perf_counter()
        qf = QueryFilter(**{**filters, "periods": tuple(filters.get("periods", ()))})
        # The shared extractor and renderer use the active Decimal context.
        with localcontext(COMPARISON_CONTEXT):
            response = answer_query(approved.index, question, query_filter=qf, retriever="bm25", config=QAConfig())
        reply, filings = publish_answer(response, approved.index, approved.snapshot_id, qf, query=question)
        return FilingsResult(
            reply, filings, response.latency_ms, (started - submitted) * 1000,
        )


filings_service = FilingsService()
