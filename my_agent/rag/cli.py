from __future__ import annotations

from .rerank import BGEReranker, MiniLMReranker

import argparse
import json
from pathlib import Path
import time

from .dense import DEFAULT_E5_MODEL, DEFAULT_E5_REVISION, E5DenseEncoder
from .index import build_rag_index, load_rag_index, save_rag_index
from .models import QueryFilter
from .qa import QAConfig, answer_query
from .sec_ingest import (
    DEFAULT_SEC_USER_AGENT,
    create_sec_snapshot,
    fetch_sec_filings,
    parse_corpus_from_manifest,
    verify_snapshot,
)


def _cmd_fetch(args: argparse.Namespace) -> int:
    manifest = fetch_sec_filings(
        snapshot_dir=args.snapshot_dir,
        manifest_path=args.manifest,
        user_agent=args.user_agent,
        create_new_snapshot=bool(args.create_new_snapshot),
    )
    print(
        json.dumps(
            {
                "status": "created_snapshot" if args.create_new_snapshot else "fetched_verified",
                "documents": len(manifest.documents),
                "corpus_sha256": manifest.corpus_sha256,
                "manifest": str(args.manifest),
                "snapshot_dir": str(args.snapshot_dir),
            },
            indent=2,
        )
    )
    return 0


def _cmd_create_snapshot(args: argparse.Namespace) -> int:
    manifest = create_sec_snapshot(
        snapshot_dir=args.snapshot_dir,
        manifest_path=args.manifest,
        user_agent=args.user_agent,
    )
    print(
        json.dumps(
            {
                "status": "created_snapshot",
                "documents": len(manifest.documents),
                "corpus_sha256": manifest.corpus_sha256,
                "manifest": str(args.manifest),
                "snapshot_dir": str(args.snapshot_dir),
            },
            indent=2,
        )
    )
    return 0


def _cmd_verify(args: argparse.Namespace) -> int:
    manifest = verify_snapshot(args.manifest, args.snapshot_dir, verify_parsed=args.verify_parsed)
    print(
        json.dumps(
            {
                "status": "verified",
                "documents": len(manifest.documents),
                "corpus_sha256": manifest.corpus_sha256,
            },
            indent=2,
        )
    )
    return 0


def _cmd_index(args: argparse.Namespace) -> int:
    manifest = verify_snapshot(args.manifest, args.snapshot_dir)
    chunks = parse_corpus_from_manifest(manifest, args.snapshot_dir)

    t0 = time.perf_counter()
    dense_encoder = None
    if args.with_dense:
        dense_encoder = E5DenseEncoder(
            model_name=args.model,
            revision=args.revision,
            local_files_only=args.local_files_only,
        )
    index = build_rag_index(
        chunks,
        manifest,
        dense_encoder=dense_encoder,
        on_truncate=args.on_truncate,
    )
    saved = save_rag_index(index, args.index_dir)
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    print(
        json.dumps(
            {
                "status": "indexed",
                "chunk_count": len(chunks),
                "with_dense": bool(args.with_dense),
                "elapsed_ms": elapsed_ms,
                "truncation_count": (index.truncation_report or {}).get("truncated_count", 0),
                "index_dir": str(args.index_dir),
                "corpus_sha256": saved.get("corpus_sha256"),
            },
            indent=2,
        )
    )
    return 0


def _cmd_query(args: argparse.Namespace) -> int:
    index = load_rag_index(args.index_dir, verify_hashes=True)
    cfg = QAConfig.from_dict(json.loads(args.config.read_text(encoding="utf-8"))) if args.config else QAConfig()
    if args.top_k is not None:
        cfg = QAConfig(**{**cfg.to_dict(), "top_k": args.top_k})

    dense_encoder = None
    if args.retriever in {"dense", "hybrid", "hybrid_ce", "hybrid_bge"}:
        dense_cfg = index.manifest.get("dense_config") or {}
        dense_encoder = E5DenseEncoder(
            model_name=args.model or dense_cfg.get("model_name", DEFAULT_E5_MODEL),
            revision=args.revision or dense_cfg.get("revision", DEFAULT_E5_REVISION),
            local_files_only=args.local_files_only,
        )

    qf = QueryFilter(
        ticker=args.ticker,
        form=args.form,
        period=args.period[0] if args.period and len(args.period) == 1 else None,
        periods=tuple(args.period or ()),
        as_of=args.as_of,
    )
    reranker = None
    if args.retriever == "hybrid_ce":
        reranker = MiniLMReranker(local_files_only=args.local_files_only or True)
    elif args.retriever == "hybrid_bge":
        reranker = BGEReranker(local_files_only=args.local_files_only or True)
    response = answer_query(
        index,
        args.question,
        query_filter=qf,
        retriever=args.retriever,
        reranker=reranker,
        dense_encoder=dense_encoder,
        config=cfg,
    )
    if args.json:
        print(json.dumps(response.to_dict(), indent=2, ensure_ascii=False))
    else:
        print(f"Status: {response.status}" + (f" ({response.reason})" if response.reason else ""))
        print(response.answer)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m my_agent.rag.cli",
        description="Local Phase 3 RAG CLI for SEC filing ingestion, indexing, and cited extractive QA.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_fetch = sub.add_parser(
        "fetch",
        help="Download SEC EDGAR filings into staging and verify against an existing frozen manifest.",
    )
    p_fetch.add_argument("--snapshot-dir", type=Path, default=Path("reports/phase3-rag/snapshots"))
    p_fetch.add_argument("--manifest", type=Path, default=Path("eval/phase3_corpus_manifest.json"))
    p_fetch.add_argument("--user-agent", default=DEFAULT_SEC_USER_AGENT)
    p_fetch.add_argument(
        "--create-new-snapshot",
        action="store_true",
        help="Explicitly create a brand-new snapshot at fresh --manifest and --snapshot-dir paths (refuses to overwrite existing).",
    )
    p_fetch.set_defaults(func=_cmd_fetch)

    p_create = sub.add_parser(
        "create-snapshot",
        help="Create a new frozen SEC snapshot at fresh output paths without touching existing benchmark artifacts.",
    )
    p_create.add_argument("--snapshot-dir", type=Path, required=True)
    p_create.add_argument("--manifest", type=Path, required=True)
    p_create.add_argument("--user-agent", default=DEFAULT_SEC_USER_AGENT)
    p_create.set_defaults(func=_cmd_create_snapshot)

    p_verify = sub.add_parser("verify", help="Verify frozen local snapshots against manifest SHA-256.")
    p_verify.add_argument("--snapshot-dir", type=Path, default=Path("reports/phase3-rag/snapshots"))
    p_verify.add_argument("--manifest", type=Path, default=Path("eval/phase3_corpus_manifest.json"))
    p_verify.add_argument("--verify-parsed", action="store_true")
    p_verify.set_defaults(func=_cmd_verify)

    p_index = sub.add_parser("index", help="Parse frozen snapshots and build local BM25 (+ optional dense) index.")
    p_index.add_argument("--snapshot-dir", type=Path, default=Path("reports/phase3-rag/snapshots"))
    p_index.add_argument("--manifest", type=Path, default=Path("eval/phase3_corpus_manifest.json"))
    p_index.add_argument("--index-dir", type=Path, default=Path("reports/phase3-rag/index"))
    p_index.add_argument("--with-dense", action="store_true")
    p_index.add_argument("--model", default=DEFAULT_E5_MODEL)
    p_index.add_argument("--revision", default=DEFAULT_E5_REVISION)
    p_index.add_argument("--local-files-only", action="store_true")
    p_index.add_argument("--on-truncate", choices=("report", "error"), default="report")
    p_index.set_defaults(func=_cmd_index)

    p_query = sub.add_parser("query", help="Run metadata-filtered extractive QA with verifiable citations.")
    p_query.add_argument("--index-dir", type=Path, default=Path("reports/phase3-rag/index"))
    p_query.add_argument("--question", required=True)
    p_query.add_argument("--retriever", choices=("bm25", "dense", "hybrid", "hybrid_ce", "hybrid_bge"), default="bm25")
    p_query.add_argument("--ticker", default=None)
    p_query.add_argument("--form", default=None)
    p_query.add_argument("--period", action="append", default=None, help="Repeatable for two-period comparison.")
    p_query.add_argument("--as-of", default=None, help="ISO date YYYY-MM-DD (excludes filings with filing_date > as_of).")
    p_query.add_argument("--top-k", type=int, default=None)
    p_query.add_argument("--config", type=Path, default=None)
    p_query.add_argument("--model", default=None)
    p_query.add_argument("--revision", default=None)
    p_query.add_argument("--local-files-only", action="store_true")
    p_query.add_argument("--json", action="store_true")
    p_query.set_defaults(func=_cmd_query)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
