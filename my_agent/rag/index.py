from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from .bm25 import BM25Index
from .dense import DenseEncoder, DenseIndex, TruncationReport
from .models import Chunk, CorpusManifest
from .parser import PARSER_VERSION, TABLE_POLICY


class IndexIntegrityError(ValueError):
    """Raised when an index directory fails SHA-256 or structural integrity verification."""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            h.update(block)
    return h.hexdigest()


@dataclass
class RagIndex:
    chunks: list[Chunk]
    bm25: BM25Index
    dense: DenseIndex | None
    manifest: dict[str, Any]
    truncation_report: dict[str, Any] | None = None

    @property
    def chunk_by_id(self) -> dict[str, Chunk]:
        return {c.chunk_id: c for c in self.chunks}


def build_rag_index(
    chunks: list[Chunk],
    corpus_manifest: CorpusManifest | None = None,
    *,
    dense_encoder: DenseEncoder | None = None,
    on_truncate: str = "report",
) -> RagIndex:
    if len({c.chunk_id for c in chunks}) != len(chunks):
        raise IndexIntegrityError("Duplicate chunk_id detected during index build.")
    bm25 = BM25Index(chunks)
    dense: DenseIndex | None = None
    truncation: TruncationReport | None = None
    if dense_encoder is not None:
        dense, truncation = DenseIndex.build(chunks, dense_encoder, on_truncate=on_truncate)

    index_manifest: dict[str, Any] = {
        "index_version": "phase3-local-v1",
        "parser_version": corpus_manifest.parser_version if corpus_manifest else PARSER_VERSION,
        "table_policy": corpus_manifest.table_policy if corpus_manifest else TABLE_POLICY,
        "corpus_sha256": corpus_manifest.corpus_sha256 if corpus_manifest else None,
        "chunk_count": len(chunks),
        "bm25_config": bm25.config(),
        "dense_config": dense.encoder_config if dense is not None else None,
        "files": {},
    }
    return RagIndex(
        chunks=list(chunks),
        bm25=bm25,
        dense=dense,
        manifest=index_manifest,
        truncation_report=truncation.to_dict() if truncation is not None else None,
    )


def save_rag_index(index: RagIndex, index_dir: Path) -> dict[str, Any]:
    index_dir.mkdir(parents=True, exist_ok=True)
    chunks_path = index_dir / "chunks.jsonl"
    bm25_path = index_dir / "bm25.json"
    dense_path = index_dir / "dense_embeddings.npy"
    trunc_path = index_dir / "truncation_report.json"
    manifest_path = index_dir / "index_manifest.json"

    with chunks_path.open("w", encoding="utf-8", newline="\n") as f:
        for chunk in index.chunks:
            f.write(json.dumps(chunk.to_dict(), sort_keys=True, ensure_ascii=False) + "\n")

    bm25_path.write_text(
        json.dumps(index.bm25.to_dict(), sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    files: dict[str, str] = {
        "chunks.jsonl": sha256_file(chunks_path),
        "bm25.json": sha256_file(bm25_path),
    }

    if index.dense is not None:
        np.save(dense_path, index.dense.embeddings)
        files["dense_embeddings.npy"] = sha256_file(dense_path)
    elif dense_path.exists():
        dense_path.unlink()

    if index.truncation_report is not None:
        trunc_path.write_text(
            json.dumps(index.truncation_report, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        files["truncation_report.json"] = sha256_file(trunc_path)
    elif trunc_path.exists():
        trunc_path.unlink()

    manifest = dict(index.manifest)
    manifest["files"] = files
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    index.manifest = manifest
    return manifest


def load_rag_index(index_dir: Path, *, verify_hashes: bool = True) -> RagIndex:
    manifest_path = index_dir / "index_manifest.json"
    if not manifest_path.exists():
        raise IndexIntegrityError(f"Missing index_manifest.json in {index_dir}")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise IndexIntegrityError(f"Malformed index_manifest.json: {exc}") from exc

    files = manifest.get("files")
    if not isinstance(files, dict) or "chunks.jsonl" not in files or "bm25.json" not in files:
        raise IndexIntegrityError("index_manifest.json missing required file hashes.")

    if verify_hashes:
        for rel_name, expected_hash in files.items():
            target = index_dir / rel_name
            if not target.exists():
                raise IndexIntegrityError(f"Missing indexed artifact: {rel_name}")
            actual_hash = sha256_file(target)
            if actual_hash != expected_hash:
                raise IndexIntegrityError(
                    f"Hash mismatch for {rel_name}: expected {expected_hash}, got {actual_hash}"
                )

    chunks_path = index_dir / "chunks.jsonl"
    chunks: list[Chunk] = []
    for line_no, raw_line in enumerate(chunks_path.read_text(encoding="utf-8").splitlines(), start=1):
        if not raw_line.strip():
            continue
        try:
            chunks.append(Chunk.from_dict(json.loads(raw_line)))
        except (ValueError, KeyError, TypeError) as exc:
            raise IndexIntegrityError(f"Malformed chunk at line {line_no}: {exc}") from exc

    if len(chunks) != int(manifest.get("chunk_count", -1)):
        raise IndexIntegrityError(
            f"Chunk count mismatch: manifest={manifest.get('chunk_count')}, actual={len(chunks)}"
        )

    bm25_data = json.loads((index_dir / "bm25.json").read_text(encoding="utf-8"))
    try:
        bm25 = BM25Index.from_dict(chunks, bm25_data)
    except (ValueError, KeyError, TypeError) as exc:
        raise IndexIntegrityError(f"Malformed BM25 index: {exc}") from exc

    dense: DenseIndex | None = None
    if "dense_embeddings.npy" in files:
        try:
            embeddings = np.load(index_dir / "dense_embeddings.npy", allow_pickle=False)
            dense = DenseIndex(chunks, embeddings, manifest.get("dense_config") or {})
        except Exception as exc:
            raise IndexIntegrityError(f"Malformed dense embeddings: {exc}") from exc

    truncation_report: dict[str, Any] | None = None
    if "truncation_report.json" in files:
        truncation_report = json.loads((index_dir / "truncation_report.json").read_text(encoding="utf-8"))

    return RagIndex(
        chunks=chunks,
        bm25=bm25,
        dense=dense,
        manifest=manifest,
        truncation_report=truncation_report,
    )
