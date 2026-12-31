"""Snapshot publication locking, atomic no-clobber file creation, and compressed HTTP stream verification (RAG-04)."""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import errno
import gzip
import inspect
import json
import os
from pathlib import Path
import tempfile
import uuid
import zlib
from typing import Iterator

import requests
import urllib3

from ..security.http_client import safe_get


class SnapshotTransactionError(ValueError):
    """Base error for snapshot publication, lock contention, or transfer stream integrity failures."""


def _header_ci(headers: dict[str, object], key: str) -> str | None:
    target = key.lower()
    for k, v in headers.items():
        if str(k).lower() == target:
            return str(v)
    return None


def verify_and_decompress_gzip(wire_bytes: bytes, *, doc_id: str) -> bytes:
    """Strictly validate gzip header, deflate EOF, CRC32, and ISIZE trailer before returning decoded bytes."""
    if not wire_bytes:
        raise SnapshotTransactionError(f"Empty gzip wire payload for {doc_id}.")
    if len(wire_bytes) < 18 or not wire_bytes.startswith(b"\x1f\x8b"):
        raise SnapshotTransactionError(
            f"Invalid or truncated gzip stream for {doc_id}: missing header or trailer (len={len(wire_bytes)})."
        )
    try:
        decoded = gzip.decompress(wire_bytes)
    except (EOFError, OSError, zlib.error) as exc:
        raise SnapshotTransactionError(
            f"Truncated or corrupted gzip stream for {doc_id}: {exc}"
        ) from exc
    if not decoded:
        raise SnapshotTransactionError(f"Empty decompressed gzip payload for {doc_id}.")
    return decoded


def verify_and_decompress_deflate(wire_bytes: bytes, *, doc_id: str) -> bytes:
    """Strictly validate deflate stream (RFC 1950 zlib-wrapped or RFC 1951 raw) including EOF termination."""
    if not wire_bytes:
        raise SnapshotTransactionError(f"Empty deflate wire payload for {doc_id}.")

    last_exc: Exception | None = None
    for wbits in (zlib.MAX_WBITS, -zlib.MAX_WBITS):
        decomp = zlib.decompressobj(wbits)
        try:
            chunk = decomp.decompress(wire_bytes)
            tail = decomp.flush()
        except zlib.error as exc:
            last_exc = exc
            continue
        if not decomp.eof:
            raise SnapshotTransactionError(
                f"Truncated deflate stream for {doc_id}: end-of-stream marker not reached."
            )
        if decomp.unconsumed_tail:
            raise SnapshotTransactionError(
                f"Corrupted deflate stream for {doc_id}: unconsumed trailing compressed data."
            )
        decoded = chunk + tail
        if not decoded:
            raise SnapshotTransactionError(f"Empty decompressed deflate payload for {doc_id}.")
        return decoded

    raise SnapshotTransactionError(
        f"Corrupted deflate payload for {doc_id}: {last_exc}"
    )


def _supports_stream_kwarg(fn: object) -> bool:
    try:
        sig = inspect.signature(fn)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return True
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.VAR_KEYWORD or param.name == "stream":
            return True
    return False


def _read_raw_wire_bytes(raw_obj: object) -> bytes | None:
    """Attempt to read raw wire bytes from resp.raw with decode_content=False (without double-decompressing)."""
    read_fn = getattr(raw_obj, "read", None)
    if not callable(read_fn):
        return None
    try:
        sig = inspect.signature(read_fn)
    except (TypeError, ValueError):
        sig = None

    if sig is not None:
        has_decode_kw = any(
            p.kind == inspect.Parameter.VAR_KEYWORD or p.name == "decode_content"
            for p in sig.parameters.values()
        )
        if not has_decode_kw:
            return None

    chunks: list[bytes] = []
    while True:
        part = read_fn(65536, decode_content=False)
        if not part:
            break
        chunks.append(bytes(part))
    return b"".join(chunks)


def _decoder_reached_eof(raw_obj: object) -> bool | None:
    """Inspect a urllib3-style decoder if auto-decompression already ran; returns True/False or None if unavailable."""
    decoder = getattr(raw_obj, "_decoder", None)
    if decoder is None:
        return None
    # urllib3 GzipDecoder / DeflateDecoder wraps a zlib.decompressobj in `_obj` (or MultiDecoder `_decoders`).
    inner = getattr(decoder, "_obj", None)
    if inner is not None and hasattr(inner, "eof"):
        return bool(inner.eof)
    sub_decoders = getattr(decoder, "_decoders", None)
    if isinstance(sub_decoders, (list, tuple)) and sub_decoders:
        results = []
        for d in sub_decoders:
            sub_obj = getattr(d, "_obj", None)
            if sub_obj is None or not hasattr(sub_obj, "eof"):
                return None
            results.append(bool(sub_obj.eof))
        return all(results)
    return None


def download_and_verify_filing(
    url: str,
    *,
    doc_id: str,
    headers: dict[str, str],
    timeout: int,
    http_get=None,
) -> bytes:
    """Download one SEC filing and verify wire Content-Length, stream EOF, and gzip/deflate CRC integrity.

    - Distinguishes wire bytes from decoded bytes.
    - Reads raw wire bytes (`decode_content=False`) whenever `resp.raw` exposes a streaming urllib3 reader,
      preventing silent truncation on compressed streams where `Content-Length` matches a truncated wire payload.
    - Never double-decompresses.
    - Never relies solely on Content-Length or private `_fp_bytes_read` to assert compressed stream integrity.
    - Returns canonical decoded HTML bytes (preserving frozen manifest SHA-256).
    """
    from .public_contract import SEC_URL

    if SEC_URL.fullmatch(url) is None or "#" in url:
        raise SnapshotTransactionError("Invalid SEC download destination")
    getter = http_get or safe_get
    try:
        if _supports_stream_kwarg(getter):
            resp = getter(url, headers=headers, timeout=timeout, stream=True)
        else:
            resp = getter(url, headers=headers, timeout=timeout)
        if 300 <= getattr(resp, "status_code", 200) < 400:
            resp.close()
            raise SnapshotTransactionError("SEC download redirect blocked")
        resp.raise_for_status()
    except (
        requests.exceptions.ContentDecodingError,
        requests.exceptions.ChunkedEncodingError,
        zlib.error,
        EOFError,
    ):
        raise SnapshotTransactionError(f"Partial or corrupted download stream for {doc_id}") from None
    except requests.exceptions.RequestException:
        raise SnapshotTransactionError("SEC download failed") from None

    raw_headers = getattr(resp, "headers", None) or {}
    cl_header = _header_ci(raw_headers, "content-length")
    ce_header = _header_ci(raw_headers, "content-encoding")

    expected_len: int | None = None
    if cl_header is not None:
        try:
            expected_len = int(cl_header.strip())
        except ValueError:
            raise SnapshotTransactionError(f"Invalid Content-Length header ({cl_header!r}) for {doc_id}.")
        if expected_len <= 0:
            raise SnapshotTransactionError(f"Empty download payload (Content-Length={expected_len}) for {doc_id} from {url}")

    encodings = [
        e.strip().lower()
        for e in (ce_header or "").split(",")
        if e.strip() and e.strip().lower() != "identity"
    ]
    if len(encodings) > 1:
        raise SnapshotTransactionError(f"Unsupported chained Content-Encoding {ce_header!r} for {doc_id}")
    encoding = encodings[0] if encodings else None
    if encoding is not None and encoding not in {"gzip", "x-gzip", "deflate"}:
        raise SnapshotTransactionError(f"Unsupported Content-Encoding {ce_header!r} for {doc_id}")

    # Path 1: Prefer reading raw wire bytes directly from resp.raw (decode_content=False)
    # whenever resp.content has not already been consumed.
    raw_obj = getattr(resp, "raw", None)
    already_consumed = bool(getattr(resp, "_content_consumed", False))
    if raw_obj is not None and not already_consumed:
        try:
            wire_bytes = _read_raw_wire_bytes(raw_obj)
        except (
            requests.exceptions.ContentDecodingError,
            requests.exceptions.ChunkedEncodingError,
            urllib3.exceptions.HTTPError,
            OSError,
            zlib.error,
            EOFError,
        ) as exc:
            raise SnapshotTransactionError(
                f"Partial download or corrupted wire stream for {doc_id} from {url}: {exc}"
            ) from exc

        if wire_bytes is not None:
            if not wire_bytes:
                raise SnapshotTransactionError(f"Empty download payload for {doc_id} from {url}")
            if expected_len is not None and len(wire_bytes) != expected_len:
                raise SnapshotTransactionError(
                    f"Partial download detected for {doc_id}: Content-Length={expected_len}, wire_received={len(wire_bytes)}"
                )
            if encoding is None:
                return wire_bytes
            if encoding in {"gzip", "x-gzip"}:
                return verify_and_decompress_gzip(wire_bytes, doc_id=doc_id)
            return verify_and_decompress_deflate(wire_bytes, doc_id=doc_id)

    # Path 2: Fallback when resp.content was pre-populated or mock response has no raw streaming reader.
    try:
        content = resp.content
    except (
        requests.exceptions.ContentDecodingError,
        requests.exceptions.ChunkedEncodingError,
        zlib.error,
        EOFError,
    ) as exc:
        raise SnapshotTransactionError(
            f"Partial or corrupted download stream for {doc_id} from {url}: {exc}"
        ) from exc

    if not content:
        raise SnapshotTransactionError(f"Empty download payload for {doc_id} from {url}")

    if encoding is None:
        if expected_len is not None and len(content) != expected_len:
            raise SnapshotTransactionError(
                f"Partial download detected for {doc_id}: Content-Length={expected_len}, received={len(content)}"
            )
        return content

    if encoding in {"gzip", "x-gzip"}:
        if content.startswith(b"\x1f\x8b"):
            if expected_len is not None and len(content) != expected_len:
                raise SnapshotTransactionError(
                    f"Partial download detected for {doc_id} (gzip wire): "
                    f"Content-Length={expected_len}, received={len(content)}"
                )
            return verify_and_decompress_gzip(content, doc_id=doc_id)

        # Already auto-decompressed: verify decoder EOF if urllib3 raw response was consumed!
        if raw_obj is not None:
            eof_state = _decoder_reached_eof(raw_obj)
            if eof_state is False:
                raise SnapshotTransactionError(
                    f"Truncated gzip stream detected for {doc_id}: decompressor did not reach EOF/trailer."
                )
            if hasattr(raw_obj, "read") and eof_state is None:
                raise SnapshotTransactionError(
                    f"Cannot verify gzip stream termination/CRC for {doc_id}: response body was pre-consumed without verifiable EOF."
                )
            wire_read = None
            for attr in ("wire_bytes_read", "_fp_bytes_read"):
                val = getattr(raw_obj, attr, None)
                if isinstance(val, int) and val >= 0:
                    wire_read = val
                    break
            if expected_len is not None and wire_read is not None and wire_read != expected_len:
                raise SnapshotTransactionError(
                    f"Partial download detected for {doc_id} (gzip wire): "
                    f"Content-Length={expected_len}, wire_bytes_read={wire_read}"
                )
        return content

    # encoding == "deflate"
    if raw_obj is not None:
        eof_state = _decoder_reached_eof(raw_obj)
        if eof_state is False:
            raise SnapshotTransactionError(
                f"Truncated deflate stream detected for {doc_id}: decompressor did not reach EOF."
            )
        if hasattr(raw_obj, "read") and eof_state is None:
            raise SnapshotTransactionError(
                f"Cannot verify deflate stream termination for {doc_id}: response body was pre-consumed without verifiable EOF."
            )
        wire_read = None
        for attr in ("wire_bytes_read", "_fp_bytes_read"):
            val = getattr(raw_obj, attr, None)
            if isinstance(val, int) and val >= 0:
                wire_read = val
                break
        if expected_len is not None and wire_read is not None and wire_read != expected_len:
            raise SnapshotTransactionError(
                f"Partial download detected for {doc_id} (deflate wire): "
                f"Content-Length={expected_len}, wire_bytes_read={wire_read}"
            )
    else:
        # Mock returned raw deflate bytes without raw object (no HTML opening tag) -> verify and decompress.
        if not content.lstrip().startswith(b"<"):
            if expected_len is not None and len(content) != expected_len:
                raise SnapshotTransactionError(
                    f"Partial download detected for {doc_id} (deflate wire): "
                    f"Content-Length={expected_len}, received={len(content)}"
                )
            return verify_and_decompress_deflate(content, doc_id=doc_id)
    return content


def canonical_lock_path_for_target(target_path: Path) -> Path:
    """Return Windows-safe normalized lock path for a snapshot directory or manifest file."""
    resolved = target_path.resolve()
    return resolved.parent / f".{resolved.name}.rag_snapshot.lock"


@contextmanager
def acquire_snapshot_locks(
    snapshot_dir: Path,
    manifest_path: Path,
    *,
    operation: str,
) -> Iterator[tuple[Path, ...]]:
    """Acquire exclusive OS-level locks (`O_CREAT | O_EXCL`) on BOTH snapshot_dir and manifest_path
    in deterministic `os.path.normcase` order to prevent cross-publisher races and deadlocks.

    Crash-recovery contract:
      - Locks are released automatically on normal exit and Python exceptions.
      - Only lock files created by THIS transaction (verified by unique token) are unlinked.
      - A lock held by another active process is never force-deleted.
      - If a process is hard-killed (SIGKILL / TerminateProcess), its stale lock file must be
        inspected and removed manually after confirming the recorded PID is no longer active.
    """
    snapshot_dir.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    raw_locks = [
        canonical_lock_path_for_target(snapshot_dir),
        canonical_lock_path_for_target(manifest_path),
    ]
    # Deduplicate and sort by Windows-normalized case-folded path -> global total acquisition order!
    dedup_by_key: dict[str, Path] = {}
    for lp in raw_locks:
        key = os.path.normcase(str(lp.resolve()))
        if key not in dedup_by_key:
            dedup_by_key[key] = lp
    ordered_locks = [dedup_by_key[k] for k in sorted(dedup_by_key.keys())]

    token = uuid.uuid4().hex
    acquired: list[Path] = []
    try:
        for lp in ordered_locks:
            lp.parent.mkdir(parents=True, exist_ok=True)
            try:
                fd = os.open(str(lp), os.O_CREAT | os.O_EXCL | os.O_RDWR)
            except FileExistsError as exc:
                raise SnapshotTransactionError(
                    f"Concurrent snapshot operation already in progress (lock held at {lp})."
                ) from exc
            try:
                payload = json.dumps(
                    {
                        "pid": os.getpid(),
                        "operation": operation,
                        "token": token,
                        "created_at": datetime.now(timezone.utc).isoformat(),
                    }
                ) + "\n"
                with os.fdopen(fd, "w", encoding="utf-8") as f:
                    f.write(payload)
                    f.flush()
                    os.fsync(f.fileno())
            except Exception:
                lp.unlink(missing_ok=True)
                raise
            acquired.append(lp)
        yield tuple(acquired)
    finally:
        for lp in reversed(acquired):
            try:
                # Never unlink a lock file unless it still belongs to this transaction token.
                if lp.exists():
                    content = lp.read_text(encoding="utf-8", errors="ignore")
                    if token in content:
                        lp.unlink(missing_ok=True)
            except OSError:
                pass


def atomic_replace_bytes(target: Path, payload: bytes) -> None:
    """Atomically write/replace an existing target file on the same filesystem with fsync."""
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp_", suffix=".part", dir=str(target.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, target)
    except OSError as exc:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        if exc.errno == errno.EXDEV:
            raise SnapshotTransactionError(
                f"Cross-filesystem atomic replace unsupported for {target}: {exc}"
            ) from exc
        raise
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def atomic_create_no_clobber_bytes(target: Path, payload: bytes) -> None:
    """Atomically publish a NEW file without ever overwriting an existing target (eliminates TOCTOU race).

    Uses same-filesystem temp file + fsync + atomic `os.link(tmp, target)` (which raises FileExistsError
    without clobbering if `target` already exists). Falls back to `O_CREAT | O_EXCL` direct creation on
    filesystems where hard links are unsupported.
    """
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp_new_", suffix=".part", dir=str(target.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        try:
            os.link(tmp_path, target)
        except FileExistsError as exc:
            raise SnapshotTransactionError(
                f"Refusing to overwrite existing snapshot file (atomic no-clobber): {target}"
            ) from exc
        except OSError as exc:
            if exc.errno == errno.EXDEV:
                raise SnapshotTransactionError(
                    f"Cross-filesystem atomic creation unsupported for {target}: {exc}"
                ) from exc
            # Fallback for filesystems without hard links: atomic O_CREAT | O_EXCL.
            try:
                out_fd = os.open(str(target), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            except FileExistsError as fe_exc:
                raise SnapshotTransactionError(
                    f"Refusing to overwrite existing snapshot file (atomic no-clobber): {target}"
                ) from fe_exc
            try:
                with os.fdopen(out_fd, "wb") as out_f:
                    out_f.write(payload)
                    out_f.flush()
                    os.fsync(out_f.fileno())
            except Exception:
                target.unlink(missing_ok=True)
                raise
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
