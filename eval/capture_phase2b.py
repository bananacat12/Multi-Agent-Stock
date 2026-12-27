"""Capture Gemini responses per exported pilot request, with optional HTTP 503 retry."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import getpass
import json
import math
import os
from pathlib import Path
import sys
import time
from time import perf_counter
import warnings

from google import genai
from google.genai import errors, types

from eval import phase2

EARLY_STOP_HTTP_CODES = frozenset({400, 401, 402, 403, 404, 429})
DEFAULT_REQUEST_TIMEOUT_MS = 60_000
DEFAULT_RETRY_BACKOFF_MS = 1_000
DEFAULT_RETRY_CASE_TIMEOUT_MS = 90_000


@dataclass(frozen=True)
class RetryPolicy:
    max_503_retries: int = 0
    backoff_ms: int = 0
    request_timeout_ms: int = DEFAULT_REQUEST_TIMEOUT_MS
    case_timeout_ms: int = DEFAULT_REQUEST_TIMEOUT_MS
    sdk_retry_attempts: int = 1
    retry_http_codes: tuple[int, ...] = (503,)

    def __post_init__(self):
        if self.max_503_retries not in (0, 1):
            raise ValueError("max_503_retries must be 0 (baseline) or 1 (at most one HTTP 503 retry)")
        if self.sdk_retry_attempts != 1:
            raise ValueError("sdk_retry_attempts must remain 1 to avoid stacked SDK retries")
        if self.backoff_ms < 0:
            raise ValueError("backoff_ms must be >= 0")
        if self.request_timeout_ms <= 0:
            raise ValueError("request_timeout_ms must be > 0")
        if self.case_timeout_ms <= 0:
            raise ValueError("case_timeout_ms must be > 0")
        if self.max_503_retries > 0 and self.case_timeout_ms <= self.backoff_ms:
            raise ValueError("case_timeout_ms must be greater than backoff_ms when retry is enabled")

    @property
    def first_attempt_timeout_ms(self) -> int:
        return min(self.request_timeout_ms, self.case_timeout_ms)

    @classmethod
    def baseline(
        cls,
        *,
        request_timeout_ms: int = DEFAULT_REQUEST_TIMEOUT_MS,
        case_timeout_ms: int | None = None,
    ) -> "RetryPolicy":
        effective_case_timeout = request_timeout_ms if case_timeout_ms is None else case_timeout_ms
        return cls(
            max_503_retries=0,
            backoff_ms=0,
            request_timeout_ms=request_timeout_ms,
            case_timeout_ms=effective_case_timeout,
            sdk_retry_attempts=1,
            retry_http_codes=(503,),
        )

    @classmethod
    def retry_503(
        cls,
        *,
        backoff_ms: int = DEFAULT_RETRY_BACKOFF_MS,
        request_timeout_ms: int = DEFAULT_REQUEST_TIMEOUT_MS,
        case_timeout_ms: int = DEFAULT_RETRY_CASE_TIMEOUT_MS,
    ) -> "RetryPolicy":
        return cls(
            max_503_retries=1,
            backoff_ms=backoff_ms,
            request_timeout_ms=request_timeout_ms,
            case_timeout_ms=case_timeout_ms,
            sdk_retry_attempts=1,
            retry_http_codes=(503,),
        )

    def to_dict(self) -> dict:
        return {
            "enabled": self.max_503_retries > 0,
            "max_retries": self.max_503_retries,
            "retry_http_codes": list(self.retry_http_codes),
            "backoff_ms": self.backoff_ms if self.max_503_retries > 0 else 0,
            "request_timeout_ms": self.request_timeout_ms,
            "case_timeout_ms": self.case_timeout_ms,
            "first_attempt_timeout_ms": self.first_attempt_timeout_ms,
            "sdk_retry_attempts": self.sdk_retry_attempts,
            "timeout_scope": (
                "per_attempt_http_timeout_capped_by_remaining_case_budget; "
                "actual_case_latency_measured_wall_clock"
            ),
        }


def build_client_http_options(policy: RetryPolicy) -> types.HttpOptions:
    """Disable SDK-level retries and cap client HTTP timeout to first-attempt budget."""
    return types.HttpOptions(
        timeout=policy.first_attempt_timeout_ms,
        retry_options=types.HttpRetryOptions(attempts=policy.sdk_retry_attempts),
    )


def _extract_usage(response) -> dict | None:
    usage_metadata = getattr(response, "usage_metadata", None)
    if usage_metadata is None:
        return None
    if hasattr(usage_metadata, "model_dump"):
        dumped = usage_metadata.model_dump(mode="json", exclude_none=True)
        return dumped if dumped else None
    if isinstance(usage_metadata, dict):
        cleaned = {k: v for k, v in usage_metadata.items() if v is not None}
        return cleaned if cleaned else None
    return None


def _extract_response_http_code(response) -> int | None:
    http_resp = getattr(response, "sdk_http_response", None)
    status_code = getattr(http_resp, "status_code", None)
    return status_code if type(status_code) is int else None


def _effective_attempt_timeout_ms(request_timeout_ms: int, remaining_case_ms: float) -> int | None:
    budget_ms = int(math.floor(round(remaining_case_ms, 6)))
    if budget_ms <= 0:
        return None
    return min(request_timeout_ms, budget_ms)


def _attempt_config(base_config: dict, effective_timeout_ms: int, policy: RetryPolicy) -> dict:
    """Build per-attempt request config with explicit HTTP timeout and single SDK attempt."""
    return {
        **base_config,
        "http_options": types.HttpOptions(
            timeout=effective_timeout_ms,
            retry_options=types.HttpRetryOptions(attempts=policy.sdk_retry_attempts),
        ),
    }


def capture(
    client,
    model,
    manifest,
    *,
    retry_policy: RetryPolicy | None = None,
    clock=perf_counter,
    sleep_fn=time.sleep,
):
    policy = retry_policy if retry_policy is not None else RetryPolicy.baseline()
    rows = []
    for request in manifest["rows"]:
        case_started = clock()
        attempts = []
        retries_used = 0
        final_raw = None
        retry_skipped_reason = None
        backoff_before_ms = 0.0

        while True:
            attempt_num = len(attempts) + 1
            if attempt_num == 1:
                attempt_started = case_started
                effective_timeout_ms = policy.first_attempt_timeout_ms
            else:
                attempt_started = clock()
                elapsed_before_attempt_ms = (attempt_started - case_started) * 1000.0
                remaining_for_call_ms = policy.case_timeout_ms - elapsed_before_attempt_ms
                effective_timeout_ms = _effective_attempt_timeout_ms(
                    policy.request_timeout_ms, remaining_for_call_ms
                )
                if effective_timeout_ms is None:
                    retry_skipped_reason = "case_timeout_exceeded"
                    break
            call_config = _attempt_config(request["config"], effective_timeout_ms, policy)
            attempt = {
                "attempt": attempt_num,
                "provider_error": False,
                "http_code": None,
                "error_type": None,
                "model_version": None,
                "usage": None,
                "http_timeout_ms": effective_timeout_ms,
                "latency_ms": 0.0,
                "backoff_before_ms": backoff_before_ms,
            }
            try:
                response = client.models.generate_content(
                    model=model, contents=request["contents"], config=call_config,
                )
                final_raw = response.text
                attempt["model_version"] = getattr(response, "model_version", None)
                attempt["usage"] = _extract_usage(response)
                attempt["http_code"] = _extract_response_http_code(response)
            except Exception as exc:
                final_raw = None
                attempt["provider_error"] = True
                attempt["error_type"] = type(exc).__name__
                if isinstance(exc, errors.APIError) and type(exc.code) is int:
                    attempt["http_code"] = exc.code
            attempt["latency_ms"] = round((clock() - attempt_started) * 1000.0, 3)
            attempts.append(attempt)

            should_retry = (
                attempt["provider_error"]
                and attempt["http_code"] in policy.retry_http_codes
                and retries_used < policy.max_503_retries
            )
            if not should_retry:
                break

            elapsed_after_attempt_ms = (clock() - case_started) * 1000.0
            remaining_after_planned_backoff_ms = (
                policy.case_timeout_ms - elapsed_after_attempt_ms - policy.backoff_ms
            )
            if _effective_attempt_timeout_ms(policy.request_timeout_ms, remaining_after_planned_backoff_ms) is None:
                retry_skipped_reason = "case_timeout_exceeded"
                break

            backoff_started = clock()
            if policy.backoff_ms > 0:
                sleep_fn(policy.backoff_ms / 1000.0)
            backoff_before_ms = round((clock() - backoff_started) * 1000.0, 3)

            elapsed_after_backoff_ms = (clock() - case_started) * 1000.0
            remaining_after_backoff_ms = policy.case_timeout_ms - elapsed_after_backoff_ms
            if _effective_attempt_timeout_ms(policy.request_timeout_ms, remaining_after_backoff_ms) is None:
                retry_skipped_reason = "case_timeout_exceeded"
                break
            retries_used += 1

        total_latency_ms = round((clock() - case_started) * 1000.0, 3)
        last = attempts[-1]
        row = {
            "id": request["id"],
            "input_sha256": request["input_sha256"],
            "raw": final_raw,
            "provider_error": last["provider_error"],
            "model_version": last["model_version"],
            "usage": last["usage"],
            "latency_ms": total_latency_ms,
            "total_latency_ms": total_latency_ms,
            "attempt_count": len(attempts),
            "retried": len(attempts) > 1,
            "attempts": attempts,
        }
        if last["provider_error"]:
            row["error_type"] = last["error_type"]
            if last["http_code"] is not None:
                row["http_code"] = last["http_code"]
        if retry_skipped_reason is not None:
            row["retry_skipped_reason"] = retry_skipped_reason
        rows.append(row)
        if len(rows) == 1 and row.get("http_code") in EARLY_STOP_HTTP_CODES:
            print(f"Pilot stopped at the first request (HTTP {row['http_code']}).", flush=True)
            break
        print(f"{len(rows)}/{len(manifest['rows'])} requests captured", flush=True)
    return {
        "suite_sha256": manifest["suite_sha256"],
        "model": model,
        "retry_policy": policy.to_dict(),
        "rows": rows,
    }


def _policy_from_args(args, parser) -> RetryPolicy:
    try:
        if args.retry_backoff_ms < 0:
            raise ValueError("retry_backoff_ms must be >= 0")
        if args.retry_503:
            case_timeout = (
                args.case_timeout_ms
                if args.case_timeout_ms is not None
                else max(DEFAULT_RETRY_CASE_TIMEOUT_MS, args.request_timeout_ms + args.retry_backoff_ms)
            )
            return RetryPolicy.retry_503(
                backoff_ms=args.retry_backoff_ms,
                request_timeout_ms=args.request_timeout_ms,
                case_timeout_ms=case_timeout,
            )
        return RetryPolicy.baseline(
            request_timeout_ms=args.request_timeout_ms,
            case_timeout_ms=args.case_timeout_ms,
        )
    except ValueError as exc:
        parser.error(str(exc))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="gemini-2.5-flash")
    parser.add_argument("--capture", type=Path, default=Path("reports/phase2b-capture.json"))
    parser.add_argument(
        "--retry-503",
        action="store_true",
        help="Retry HTTP 503 at most once with explicit backoff and case timeout (default: off / 1 attempt per case).",
    )
    parser.add_argument(
        "--retry-backoff-ms",
        type=int,
        default=DEFAULT_RETRY_BACKOFF_MS,
        help="Backoff in milliseconds before the single HTTP 503 retry (used with --retry-503).",
    )
    parser.add_argument(
        "--request-timeout-ms",
        type=int,
        default=DEFAULT_REQUEST_TIMEOUT_MS,
        help="Per-attempt HTTP timeout cap in milliseconds passed via SDK HttpOptions.timeout.",
    )
    parser.add_argument(
        "--case-timeout-ms",
        type=int,
        default=None,
        help=(
            "Per-case time budget in milliseconds applied in both baseline and --retry-503 modes. "
            "Each attempt (including attempt 1) sets SDK HttpOptions.timeout = "
            "min(request_timeout_ms, remaining_case_budget_ms), and backoff is accounted for before retrying. "
            "This bounds the HTTP client timeout rather than forcibly killing blocked calls; "
            "actual wall-clock elapsed time is recorded in total_latency_ms."
        ),
    )
    args = parser.parse_args(argv)
    policy = _policy_from_args(args, parser)
    if args.capture.exists():
        parser.error("Capture already exists. Choose a fresh --capture path.")
    key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
    if not key and sys.stdin.isatty():
        with warnings.catch_warnings():
            warnings.simplefilter("error", getpass.GetPassWarning)
            try:
                key = getpass.getpass("Gemini API key (hidden): ").strip()
            except (getpass.GetPassWarning, EOFError):
                parser.error("Hidden input unavailable. Use GOOGLE_API_KEY or GEMINI_API_KEY.")
    if not key:
        parser.error("Set GOOGLE_API_KEY or GEMINI_API_KEY before capturing.")
    cases, profiles, digest = phase2.load_suite()
    manifest = phase2.pilot_manifest(cases, profiles, digest)
    args.capture.parent.mkdir(parents=True, exist_ok=True)
    mode_label = (
        f"retry-503 (max_retries=1, backoff={policy.backoff_ms}ms, "
        f"request_timeout={policy.request_timeout_ms}ms, case_timeout={policy.case_timeout_ms}ms, "
        f"first_attempt_timeout={policy.first_attempt_timeout_ms}ms)"
        if policy.max_503_retries
        else (
            f"baseline (1 attempt/case, request_timeout={policy.request_timeout_ms}ms, "
            f"case_timeout={policy.case_timeout_ms}ms, first_attempt_timeout={policy.first_attempt_timeout_ms}ms)"
        )
    )
    print(f"Capturing {len(manifest['rows'])} requests with {args.model} [{mode_label}]", flush=True)
    with args.capture.open("x", encoding="utf-8") as output:
        with genai.Client(
            api_key=key,
            vertexai=False,
            http_options=build_client_http_options(policy),
        ) as client:
            report = capture(client, args.model, manifest, retry_policy=policy)
        json.dump(report, output, ensure_ascii=False, indent=2)
        output.write("\n")
    return int(all(row["provider_error"] for row in report["rows"]))


if __name__ == "__main__":
    raise SystemExit(main())
