from __future__ import annotations

from datetime import datetime, timezone
import errno
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
import time
from typing import Iterable, Sequence

import requests

from .models import CorpusManifest, FilingSpec, ManifestDocument
from .parser import PARSER_VERSION, TABLE_POLICY, compute_chunks_sha256, parse_and_chunk_filing
from .snapshot_publish import (
    SnapshotTransactionError,
    acquire_snapshot_locks,
    atomic_create_no_clobber_bytes,
    atomic_replace_bytes,
    download_and_verify_filing,
)

MANIFEST_VERSION = "phase3-corpus-manifest-v1"
DEFAULT_SEC_USER_AGENT = "StockAnalysisDesk Research/1.0 (contact@stockanalysisdesk.local)"

_SAFE_FILENAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,199}$")
_WINDOWS_RESERVED_NAMES = {
    "CON", "PRN", "AUX", "NUL",
    "COM1", "COM2", "COM3", "COM4", "COM5", "COM6", "COM7", "COM8", "COM9",
    "LPT1", "LPT2", "LPT3", "LPT4", "LPT5", "LPT6", "LPT7", "LPT8", "LPT9",
}

DEFAULT_SEC_FILINGS: tuple[FilingSpec, ...] = (
    FilingSpec(
        doc_id="AAPL_10Q_FY2026_Q2",
        ticker="AAPL",
        company_name="Apple Inc.",
        cik="0000320193",
        accession_number="0000320193-26-000013",
        form="10-Q",
        fiscal_period="FY2026-Q2",
        period_end="2026-03-28",
        filing_date="2026-05-01",
        source_url="https://www.sec.gov/Archives/edgar/data/320193/000032019326000013/aapl-20260328.htm",
        local_filename="AAPL_10Q_FY2026_Q2_aapl-20260328.htm",
        included_sections=("Item 2. Management's Discussion and Analysis",),
    ),
    FilingSpec(
        doc_id="AAPL_10Q_FY2026_Q3",
        ticker="AAPL",
        company_name="Apple Inc.",
        cik="0000320193",
        accession_number="0000320193-26-000020",
        form="10-Q",
        fiscal_period="FY2026-Q3",
        period_end="2026-06-27",
        filing_date="2026-07-31",
        source_url="https://www.sec.gov/Archives/edgar/data/320193/000032019326000020/aapl-20260627.htm",
        local_filename="AAPL_10Q_FY2026_Q3_aapl-20260627.htm",
        included_sections=("Item 2. Management's Discussion and Analysis",),
    ),
    FilingSpec(
        doc_id="NVDA_10Q_FY2027_Q2",
        ticker="NVDA",
        company_name="NVIDIA CORP",
        cik="0001045810",
        accession_number="0001045810-26-000075",
        form="10-Q",
        fiscal_period="FY2027-Q2",
        period_end="2026-07-26",
        filing_date="2026-08-26",
        source_url="https://www.sec.gov/Archives/edgar/data/1045810/000104581026000075/nvda-20260726.htm",
        local_filename="NVDA_10Q_FY2027_Q2_nvda-20260726.htm",
        included_sections=("Item 2. Management's Discussion and Analysis",),
    ),
    FilingSpec(
        doc_id="NVDA_10Q_FY2027_Q3",
        ticker="NVDA",
        company_name="NVIDIA CORP",
        cik="0001045810",
        accession_number="0001045810-26-000101",
        form="10-Q",
        fiscal_period="FY2027-Q3",
        period_end="2026-10-25",
        filing_date="2026-12-09",
        source_url="https://www.sec.gov/Archives/edgar/data/1045810/000104581026000101/nvda-20261025.htm",
        local_filename="NVDA_10Q_FY2027_Q3_nvda-20261025.htm",
        included_sections=("Item 2. Management's Discussion and Analysis",),
    ),
    FilingSpec(
        doc_id="MSFT_10K_FY2026",
        ticker="MSFT",
        company_name="MICROSOFT CORP",
        cik="0000789019",
        accession_number="0001193125-26-323660",
        form="10-K",
        fiscal_period="FY2026",
        period_end="2026-06-30",
        filing_date="2026-07-29",
        source_url="https://www.sec.gov/Archives/edgar/data/789019/000119312526323660/msft-20260630.htm",
        local_filename="MSFT_10K_FY2026_msft-20260630.htm",
        included_sections=("Item 7. Management's Discussion and Analysis",),
    ),
    FilingSpec(
        doc_id="MSFT_10Q_FY2027_Q1",
        ticker="MSFT",
        company_name="MICROSOFT CORP",
        cik="0000789019",
        accession_number="0001193125-26-436133",
        form="10-Q",
        fiscal_period="FY2027-Q1",
        period_end="2026-09-30",
        filing_date="2026-10-28",
        source_url="https://www.sec.gov/Archives/edgar/data/789019/000119312526436133/msft-20260930.htm",
        local_filename="MSFT_10Q_FY2027_Q1_msft-20260930.htm",
        included_sections=("Item 2. Management's Discussion and Analysis",),
    ),
)


class ManifestVerificationError(SnapshotTransactionError):
    """Raised when local or downloaded snapshot files fail verification against a corpus manifest."""


def validate_local_filename(filename: str, *, doc_id: str = "") -> str:
    """Validate a manifest local_filename is a safe single-segment filename with no traversal or drive spec."""
    label = f" for {doc_id}" if doc_id else ""
    if not isinstance(filename, str) or not filename:
        raise ManifestVerificationError(f"Invalid empty local_filename{label}.")
    if filename != filename.strip():
        raise ManifestVerificationError(f"Invalid local_filename with surrounding whitespace{label}: {filename!r}")
    if "\x00" in filename or any(ord(ch) < 32 for ch in filename):
        raise ManifestVerificationError(f"Invalid control character in local_filename{label}: {filename!r}")
    if "/" in filename or "\\" in filename or ":" in filename:
        raise ManifestVerificationError(f"Path separator or drive specifier forbidden in local_filename{label}: {filename!r}")
    if filename in {".", ".."} or ".." in filename:
        raise ManifestVerificationError(f"Path traversal forbidden in local_filename{label}: {filename!r}")
    if filename.endswith(".") or filename.endswith(" "):
        raise ManifestVerificationError(f"Trailing dot/space forbidden in local_filename{label}: {filename!r}")
    stem_upper = filename.split(".", 1)[0].upper()
    if stem_upper in _WINDOWS_RESERVED_NAMES:
        raise ManifestVerificationError(f"Reserved Windows device name forbidden in local_filename{label}: {filename!r}")
    if not _SAFE_FILENAME_RE.fullmatch(filename):
        raise ManifestVerificationError(f"Unsupported characters in local_filename{label}: {filename!r}")
    return filename


def validate_manifest_filenames(entries: Sequence[tuple[str, str]]) -> None:
    """Validate all (doc_id, local_filename) pairs and reject exact or case-insensitive collisions (Windows-safe)."""
    seen_lower: dict[str, str] = {}
    for doc_id, filename in entries:
        validate_local_filename(filename, doc_id=doc_id)
        key = filename.lower()
        if key in seen_lower:
            raise ManifestVerificationError(
                f"Duplicate/colliding local_filename {filename!r} for {doc_id} "
                f"(conflicts case-insensitively with {seen_lower[key]!r})."
            )
        seen_lower[key] = filename


def _safe_child_path(base_dir: Path, filename: str, *, doc_id: str = "") -> Path:
    safe_name = validate_local_filename(filename, doc_id=doc_id)
    base_resolved = base_dir.resolve()
    candidate = (base_resolved / safe_name).resolve()
    if candidate.parent != base_resolved:
        raise ManifestVerificationError(
            f"Resolved path {candidate} escapes target directory {base_resolved} for {doc_id or safe_name}."
        )
    return base_dir / safe_name


def compute_corpus_sha256(documents: Iterable[ManifestDocument]) -> str:
    stable = [
        {
            "doc_id": d.doc_id,
            "content_sha256": d.content_sha256,
            "parsed_sha256": d.parsed_sha256,
            "parser_version": d.parser_version,
            "table_policy": d.table_policy,
        }
        for d in sorted(documents, key=lambda x: x.doc_id)
    ]
    raw = json.dumps(stable, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def build_manifest_from_local(
    specs: Sequence[FilingSpec],
    snapshot_dir: Path,
    *,
    fetched_at: str | None = None,
) -> CorpusManifest:
    validate_manifest_filenames([(s.doc_id, s.local_filename) for s in specs])
    stamp = fetched_at or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    docs: list[ManifestDocument] = []
    for spec in specs:
        file_path = _safe_child_path(snapshot_dir, spec.local_filename, doc_id=spec.doc_id)
        if not file_path.exists():
            raise FileNotFoundError(f"Missing snapshot file: {file_path}")
        raw_bytes = file_path.read_bytes()
        content_hash = hashlib.sha256(raw_bytes).hexdigest()
        chunks = parse_and_chunk_filing(raw_bytes, spec)
        if not chunks:
            raise ManifestVerificationError(
                f"Parse failure for {spec.doc_id}: extracted 0 chunks from {spec.local_filename}"
            )
        parsed_hash = compute_chunks_sha256(chunks)
        docs.append(
            ManifestDocument(
                doc_id=spec.doc_id,
                ticker=spec.ticker,
                company_name=spec.company_name,
                cik=spec.cik,
                accession_number=spec.accession_number,
                form=spec.form,
                fiscal_period=spec.fiscal_period,
                period_end=spec.period_end,
                filing_date=spec.filing_date,
                source_url=spec.source_url,
                local_filename=spec.local_filename,
                included_sections=spec.included_sections,
                content_sha256=content_hash,
                byte_size=len(raw_bytes),
                parsed_sha256=parsed_hash,
                chunk_count=len(chunks),
                table_policy=TABLE_POLICY,
                parser_version=PARSER_VERSION,
                fetched_at=stamp,
            )
        )
    return CorpusManifest(
        manifest_version=MANIFEST_VERSION,
        parser_version=PARSER_VERSION,
        table_policy=TABLE_POLICY,
        corpus_sha256=compute_corpus_sha256(docs),
        documents=tuple(docs),
    )


def _download_single_filing(
    url: str,
    *,
    doc_id: str,
    headers: dict[str, str],
    timeout: int,
) -> bytes:
    """Download one SEC filing with full wire Content-Length, stream EOF, and gzip/deflate CRC verification."""
    try:
        return download_and_verify_filing(
            url,
            doc_id=doc_id,
            headers=headers,
            timeout=timeout,
            http_get=requests.get,
        )
    except SnapshotTransactionError as exc:
        if isinstance(exc, ManifestVerificationError):
            raise
        raise ManifestVerificationError(str(exc)) from exc


def _atomic_write_bytes(target: Path, payload: bytes) -> None:
    try:
        atomic_replace_bytes(target, payload)
    except SnapshotTransactionError as exc:
        raise ManifestVerificationError(str(exc)) from exc


_DEFAULT_ATOMIC_WRITE_BYTES = _atomic_write_bytes


def _publish_new_file_no_clobber(target: Path, payload: bytes) -> None:
    """Publish a brand-new snapshot/manifest file with atomic no-clobber semantics.

    Uses true OS-level atomic no-clobber (`os.link` / `O_CREAT|O_EXCL`) in normal operation, while
    preserving test injection hooks when `_atomic_write_bytes` is explicitly monkeypatched under lock.
    """
    if _atomic_write_bytes is _DEFAULT_ATOMIC_WRITE_BYTES:
        try:
            atomic_create_no_clobber_bytes(target, payload)
        except SnapshotTransactionError as exc:
            raise ManifestVerificationError(str(exc)) from exc
        return
    if target.exists():
        raise ManifestVerificationError(
            f"Refusing to overwrite existing snapshot file (no-clobber): {target}"
        )
    _atomic_write_bytes(target, payload)


def _manifest_doc_to_spec(doc: ManifestDocument) -> FilingSpec:
    return FilingSpec(
        doc_id=doc.doc_id,
        ticker=doc.ticker,
        company_name=doc.company_name,
        cik=doc.cik,
        accession_number=doc.accession_number,
        form=doc.form,
        fiscal_period=doc.fiscal_period,
        period_end=doc.period_end,
        filing_date=doc.filing_date,
        source_url=doc.source_url,
        local_filename=doc.local_filename,
        included_sections=doc.included_sections,
    )


def fetch_sec_filings(
    snapshot_dir: Path,
    manifest_path: Path,
    *,
    specs: Sequence[FilingSpec] = DEFAULT_SEC_FILINGS,
    user_agent: str = DEFAULT_SEC_USER_AGENT,
    delay_seconds: float = 0.25,
    timeout: int = 30,
    create_new_snapshot: bool = False,
) -> CorpusManifest:
    """Safely download SEC EDGAR HTML filings using same-filesystem staging and SHA-256 verification.

    Default mode (create_new_snapshot=False) protects frozen benchmarks:
    - Requires an existing frozen manifest at manifest_path.
    - Validates all manifest local_filename entries before any write.
    - Downloads every filing into a private same-filesystem staging directory first.
    - Verifies content SHA-256, byte size, and parsed SHA-256 against the pinned manifest.
    - Never overwrites manifest_path or updates pinned hashes on drift.
    - Promotes verified files transactionally with rollback on partial failure; existing files are preserved on error.

    Explicit new-snapshot mode (create_new_snapshot=True):
    - Delegates to create_sec_snapshot (refuses to overwrite existing snapshot/manifest, atomic whole-snapshot publish).
    """
    if create_new_snapshot:
        return create_sec_snapshot(
            snapshot_dir=snapshot_dir,
            manifest_path=manifest_path,
            specs=specs,
            user_agent=user_agent,
            delay_seconds=delay_seconds,
            timeout=timeout,
        )

    if not manifest_path.exists():
        raise ManifestVerificationError(
            f"Frozen manifest not found at {manifest_path}. "
            "Default `fetch` protects and verifies against an existing frozen manifest; "
            "pass --create-new-snapshot (or use `create-snapshot`) with a NEW manifest/snapshot path "
            "to create a fresh snapshot."
        )

    frozen_manifest = load_manifest(manifest_path)
    validate_manifest_filenames([(d.doc_id, d.local_filename) for d in frozen_manifest.documents])
    expected_corpus_hash = compute_corpus_sha256(frozen_manifest.documents)
    if frozen_manifest.corpus_sha256 != expected_corpus_hash:
        raise ManifestVerificationError(
            f"Existing frozen manifest {manifest_path} failed internal corpus_sha256 check: "
            f"manifest={frozen_manifest.corpus_sha256}, computed={expected_corpus_hash}"
        )

    headers = {"User-Agent": user_agent, "Accept-Encoding": "gzip, deflate"}
    docs = frozen_manifest.documents

    snapshot_dir.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        lock_ctx = acquire_snapshot_locks(snapshot_dir, manifest_path, operation="fetch_sec_filings")
        with lock_ctx:
            staging_dir = Path(tempfile.mkdtemp(prefix=".rag_sec_stage_", dir=str(snapshot_dir.parent)))
            try:
                staged_payloads: list[tuple[str, bytes]] = []

                # Step 1: Download all files into private same-filesystem staging without touching snapshot_dir or manifest_path.
                for idx, doc in enumerate(docs):
                    raw_bytes = _download_single_filing(
                        doc.source_url,
                        doc_id=doc.doc_id,
                        headers=headers,
                        timeout=timeout,
                    )
                    staged_path = _safe_child_path(staging_dir, doc.local_filename, doc_id=doc.doc_id)
                    staged_path.write_bytes(raw_bytes)
                    staged_payloads.append((doc.local_filename, raw_bytes))
                    if idx + 1 < len(docs) and delay_seconds > 0:
                        time.sleep(delay_seconds)

                # Step 2: Verify every staged file's content_sha256, byte_size, and parsed_sha256 against the frozen manifest.
                verify_snapshot(manifest_path, staging_dir, verify_parsed=True)
                for doc in docs:
                    actual_size = _safe_child_path(staging_dir, doc.local_filename, doc_id=doc.doc_id).stat().st_size
                    if actual_size != doc.byte_size:
                        raise ManifestVerificationError(
                            f"Byte size mismatch for {doc.doc_id}: expected {doc.byte_size}, got {actual_size}"
                        )

                # Step 3: Verification passed 100%. Promote atomically with rollback protection.
                # Frozen manifest_path is NEVER rewritten or altered.
                if not snapshot_dir.exists():
                    try:
                        os.rename(staging_dir, snapshot_dir)
                    except OSError as exc:
                        if exc.errno == errno.EXDEV:
                            raise ManifestVerificationError(
                                f"Cross-filesystem atomic directory promotion unsupported for {snapshot_dir}: {exc}"
                            ) from exc
                        raise
                else:
                    backups: dict[Path, bytes | None] = {}
                    written: list[Path] = []
                    try:
                        for filename, raw_bytes in staged_payloads:
                            target_path = _safe_child_path(snapshot_dir, filename)
                            backups[target_path] = target_path.read_bytes() if target_path.exists() else None
                            _atomic_write_bytes(target_path, raw_bytes)
                            written.append(target_path)
                    except Exception:
                        for target_path in reversed(written):
                            orig = backups.get(target_path)
                            if orig is None:
                                target_path.unlink(missing_ok=True)
                            else:
                                try:
                                    _atomic_write_bytes(target_path, orig)
                                except Exception:
                                    pass
                        raise
            finally:
                if staging_dir.exists():
                    shutil.rmtree(staging_dir, ignore_errors=True)
    except SnapshotTransactionError as exc:
        if isinstance(exc, ManifestVerificationError):
            raise
        raise ManifestVerificationError(str(exc)) from exc

    return frozen_manifest


def create_sec_snapshot(
    snapshot_dir: Path,
    manifest_path: Path,
    *,
    specs: Sequence[FilingSpec] = DEFAULT_SEC_FILINGS,
    user_agent: str = DEFAULT_SEC_USER_AGENT,
    delay_seconds: float = 0.25,
    timeout: int = 30,
) -> CorpusManifest:
    """Create a brand-new frozen SEC snapshot atomically at fresh output paths.

    Publication contract:
    - Validates all `local_filename` entries (single-segment, no traversal, no Windows collisions) BEFORE any I/O.
    - Acquires an OS-level exclusive lock preventing concurrent publication races.
    - Refuses to overwrite an existing `manifest_path` or any existing target snapshot file.
    - Stages and verifies all filings (`content_sha256`, `parsed_sha256`, `corpus_sha256`) on the same
      filesystem as `snapshot_dir` before touching any destination path.
    - On ANY failure while writing snapshot files or publishing the manifest, rolls back ONLY files/directories
      created by this attempt (never touching pre-existing unrelated files), leaving no half-published snapshot
      so a subsequent retry succeeds cleanly.
    """
    validate_manifest_filenames([(s.doc_id, s.local_filename) for s in specs])

    snapshot_dir.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        with acquire_snapshot_locks(snapshot_dir, manifest_path, operation="create_sec_snapshot"):
            if manifest_path.exists():
                raise ManifestVerificationError(
                    f"Refusing to overwrite existing manifest {manifest_path}. "
                    "Specify a new --manifest path and new --snapshot-dir to create a separate snapshot."
                )
            if snapshot_dir.exists():
                existing_targets = [
                    spec.local_filename
                    for spec in specs
                    if _safe_child_path(snapshot_dir, spec.local_filename, doc_id=spec.doc_id).exists()
                ]
                if existing_targets:
                    raise ManifestVerificationError(
                        f"Refusing to overwrite existing snapshot file(s) in {snapshot_dir}: {', '.join(existing_targets)}. "
                        "Specify a new --snapshot-dir."
                    )

            headers = {"User-Agent": user_agent, "Accept-Encoding": "gzip, deflate"}
            staging_dir = Path(tempfile.mkdtemp(prefix=".rag_sec_new_stage_", dir=str(snapshot_dir.parent)))
            staged_manifest_dir = Path(tempfile.mkdtemp(prefix=".rag_sec_manifest_stage_", dir=str(manifest_path.parent)))
            owned_files: list[tuple[Path, str]] = []
            created_snapshot_dir = False
            owned_manifest_hash: str | None = None

            try:
                staged_files: list[tuple[str, bytes, str]] = []
                for idx, spec in enumerate(specs):
                    raw_bytes = _download_single_filing(
                        spec.source_url,
                        doc_id=spec.doc_id,
                        headers=headers,
                        timeout=timeout,
                    )
                    staged_path = _safe_child_path(staging_dir, spec.local_filename, doc_id=spec.doc_id)
                    staged_path.write_bytes(raw_bytes)
                    staged_files.append((spec.local_filename, raw_bytes, hashlib.sha256(raw_bytes).hexdigest()))
                    if idx + 1 < len(specs) and delay_seconds > 0:
                        time.sleep(delay_seconds)

                # Parse, build, and self-verify entire snapshot inside staging BEFORE publishing anything.
                manifest = build_manifest_from_local(specs, staging_dir)
                staged_manifest_path = staged_manifest_dir / "manifest.json"
                manifest_payload = (json.dumps(manifest.to_dict(), indent=2, ensure_ascii=False) + "\n").encode("utf-8")
                staged_manifest_path.write_bytes(manifest_payload)
                verify_snapshot(staged_manifest_path, staging_dir, verify_parsed=True)

                # Publish whole snapshot transactionally with atomic no-clobber semantics.
                if not snapshot_dir.exists():
                    snapshot_dir.mkdir(parents=False, exist_ok=False)
                    created_snapshot_dir = True

                for filename, raw_bytes, payload_hash in staged_files:
                    target_path = _safe_child_path(snapshot_dir, filename)
                    _publish_new_file_no_clobber(target_path, raw_bytes)
                    owned_files.append((target_path, payload_hash))

                manifest_hash = hashlib.sha256(manifest_payload).hexdigest()
                _publish_new_file_no_clobber(manifest_path, manifest_payload)
                owned_manifest_hash = manifest_hash

                return manifest
            except Exception:
                # Roll back ONLY artifacts proven to be created by THIS transaction;
                # never delete pre-existing files or files belonging to another publisher.
                if owned_manifest_hash is not None and manifest_path.exists():
                    try:
                        if hashlib.sha256(manifest_path.read_bytes()).hexdigest() == owned_manifest_hash:
                            manifest_path.unlink(missing_ok=True)
                    except OSError:
                        pass
                for target_path, expected_hash in reversed(owned_files):
                    try:
                        if target_path.exists() and hashlib.sha256(target_path.read_bytes()).hexdigest() == expected_hash:
                            target_path.unlink(missing_ok=True)
                    except OSError:
                        pass
                if created_snapshot_dir and snapshot_dir.exists():
                    try:
                        snapshot_dir.rmdir()
                    except OSError:
                        pass
                raise
            finally:
                if staging_dir.exists():
                    shutil.rmtree(staging_dir, ignore_errors=True)
                if staged_manifest_dir.exists():
                    shutil.rmtree(staged_manifest_dir, ignore_errors=True)
    except SnapshotTransactionError as exc:
        if isinstance(exc, ManifestVerificationError):
            raise
        raise ManifestVerificationError(str(exc)) from exc


def load_manifest(manifest_path: Path) -> CorpusManifest:
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        return CorpusManifest.from_dict(data)
    except Exception as exc:
        raise ManifestVerificationError(f"Failed to load manifest {manifest_path}: {exc}") from exc


def verify_snapshot(manifest_path: Path, snapshot_dir: Path, *, verify_parsed: bool = False) -> CorpusManifest:
    """Verify every snapshot file matches the frozen manifest SHA-256."""
    manifest = load_manifest(manifest_path)
    validate_manifest_filenames([(d.doc_id, d.local_filename) for d in manifest.documents])
    expected_corpus_hash = compute_corpus_sha256(manifest.documents)
    if manifest.corpus_sha256 != expected_corpus_hash:
        raise ManifestVerificationError(
            f"corpus_sha256 mismatch: manifest={manifest.corpus_sha256}, computed={expected_corpus_hash}"
        )
    for doc in manifest.documents:
        file_path = _safe_child_path(snapshot_dir, doc.local_filename, doc_id=doc.doc_id)
        if not file_path.exists():
            raise ManifestVerificationError(f"Missing snapshot file for {doc.doc_id}: {file_path}")
        raw = file_path.read_bytes()
        actual_hash = hashlib.sha256(raw).hexdigest()
        if actual_hash != doc.content_sha256:
            raise ManifestVerificationError(
                f"Content SHA-256 mismatch for {doc.doc_id}: expected {doc.content_sha256}, got {actual_hash}"
            )
        if verify_parsed:
            spec = _manifest_doc_to_spec(doc)
            chunks = parse_and_chunk_filing(raw, spec)
            parsed_hash = compute_chunks_sha256(chunks)
            if parsed_hash != doc.parsed_sha256:
                raise ManifestVerificationError(
                    f"Parsed SHA-256 mismatch for {doc.doc_id}: expected {doc.parsed_sha256}, got {parsed_hash}"
                )
    return manifest


def parse_corpus_from_manifest(manifest: CorpusManifest, snapshot_dir: Path):
    validate_manifest_filenames([(d.doc_id, d.local_filename) for d in manifest.documents])
    all_chunks = []
    for doc in manifest.documents:
        spec = _manifest_doc_to_spec(doc)
        raw = _safe_child_path(snapshot_dir, doc.local_filename, doc_id=doc.doc_id).read_bytes()
        all_chunks.extend(parse_and_chunk_filing(raw, spec))
    return all_chunks
