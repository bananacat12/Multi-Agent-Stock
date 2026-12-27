"""Generate offline performance reports from Phase 2B/2C capture files."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import date
import json
import math
from pathlib import Path
import re
from typing import Any
from urllib.parse import urlparse

from eval import phase2

PERCENTILE_METHOD = (
    "Linear interpolation (R-7 / NumPy linear / Excel PERCENTILE.INC): "
    "sắp xếp tăng dần x[0..n-1]; n=0 -> thiếu dữ liệu (null); n=1 -> x[0]; "
    "n>=2 -> pos=(p/100)*(n-1), lo=floor(pos), hi=ceil(pos), "
    "Q(p)=x[lo]+(pos-lo)*(x[hi]-x[lo])."
)

TOKEN_FIELDS = ("prompt_token_count", "candidates_token_count", "total_token_count")
OPTIONAL_TOKEN_FIELDS = (
    "thoughts_token_count",
    "cached_content_token_count",
    "tool_use_prompt_token_count",
)
EXPECTED_SCORE_SCOPE = "imported_capture_replay"
ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
MISSING_LABEL = "thiếu dữ liệu"


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _is_nonneg_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _is_valid_iso_date(value: Any) -> bool:
    if not isinstance(value, str):
        return False
    stripped = value.strip()
    if not ISO_DATE_RE.match(stripped):
        return False
    try:
        date.fromisoformat(stripped)
    except ValueError:
        return False
    return True


def _is_valid_source(value: Any) -> bool:
    if not isinstance(value, str):
        return False
    stripped = value.strip()
    if not stripped:
        return False
    lowered = stripped.lower()
    if lowered.startswith(("http://", "https://")):
        parsed = urlparse(stripped)
        return bool(parsed.netloc)
    return True


def percentile(values: list[float], p: float) -> float | None:
    """Compute percentile p in [0, 100] using R-7 linear interpolation."""
    if not (0 <= p <= 100):
        raise ValueError("Percentile p must be in [0, 100]")
    clean = sorted(float(v) for v in values if _is_number(v))
    n = len(clean)
    if n == 0:
        return None
    if n == 1:
        return round(clean[0], 3)
    pos = (p / 100.0) * (n - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    result = clean[lo] + (pos - lo) * (clean[hi] - clean[lo])
    return round(result, 3)


def summarize_latency(values: list[float]) -> dict[str, Any]:
    clean = sorted(float(v) for v in values if _is_number(v))
    n = len(clean)
    if n == 0:
        return {
            "count": 0,
            "min_ms": None,
            "p50_ms": None,
            "p95_ms": None,
            "max_ms": None,
            "mean_ms": None,
            "small_sample": True,
        }
    return {
        "count": n,
        "min_ms": round(clean[0], 3),
        "p50_ms": percentile(clean, 50),
        "p95_ms": percentile(clean, 95),
        "max_ms": round(clean[-1], 3),
        "mean_ms": round(sum(clean) / n, 3),
        "small_sample": n < 20,
    }


def _rate(numerator: int, denominator: int) -> float | None:
    if denominator <= 0:
        return None
    return round(numerator / denominator, 6)


def _normalize_row(row: dict[str, Any]) -> dict[str, Any]:
    raw_attempts = row.get("attempts")
    if isinstance(raw_attempts, list) and raw_attempts:
        attempts = [
            {
                "attempt": int(a.get("attempt", idx)),
                "provider_error": bool(a.get("provider_error", False)),
                "http_code": a.get("http_code") if type(a.get("http_code")) is int else None,
                "error_type": a.get("error_type"),
                "model_version": a.get("model_version"),
                "usage": a.get("usage") if isinstance(a.get("usage"), dict) and a.get("usage") else None,
                "http_timeout_ms": a.get("http_timeout_ms") if _is_nonneg_int(a.get("http_timeout_ms")) else None,
                "latency_ms": float(a["latency_ms"]) if _is_number(a.get("latency_ms")) else None,
                "backoff_before_ms": float(a["backoff_before_ms"]) if _is_number(a.get("backoff_before_ms")) else 0.0,
            }
            for idx, a in enumerate(raw_attempts, start=1)
        ]
    else:
        latency_val = float(row["latency_ms"]) if _is_number(row.get("latency_ms")) else None
        usage_val = row.get("usage") if isinstance(row.get("usage"), dict) and row.get("usage") else None
        attempts = [
            {
                "attempt": 1,
                "provider_error": bool(row.get("provider_error", False)),
                "http_code": row.get("http_code") if type(row.get("http_code")) is int else None,
                "error_type": row.get("error_type"),
                "model_version": row.get("model_version"),
                "usage": usage_val,
                "http_timeout_ms": None,
                "latency_ms": latency_val,
                "backoff_before_ms": 0.0,
            }
        ]

    total_latency = row.get("total_latency_ms")
    if not _is_number(total_latency):
        total_latency = row.get("latency_ms")
    total_latency_ms = float(total_latency) if _is_number(total_latency) else None

    final_provider_error = bool(row.get("provider_error", attempts[-1]["provider_error"]))
    final_usage = row.get("usage") if isinstance(row.get("usage"), dict) and row.get("usage") else None
    return {
        "id": row["id"],
        "raw": row.get("raw"),
        "provider_error": final_provider_error,
        "http_code": row.get("http_code") if type(row.get("http_code")) is int else attempts[-1]["http_code"],
        "error_type": row.get("error_type") if final_provider_error else None,
        "model_version": row.get("model_version"),
        "usage": final_usage,
        "total_latency_ms": total_latency_ms,
        "attempts": attempts,
        "attempt_count": len(attempts),
        "retried": len(attempts) > 1,
        "retry_skipped_reason": row.get("retry_skipped_reason"),
    }


def _http_error_bucket(http_code: int | None) -> str:
    return str(http_code) if type(http_code) is int else "non_http"


def _has_any_token_count(usage: Any) -> bool:
    return isinstance(usage, dict) and any(
        _is_nonneg_int(usage.get(field)) for field in (*TOKEN_FIELDS, *OPTIONAL_TOKEN_FIELDS)
    )


def _usage_status(usage: Any) -> str:
    if not _has_any_token_count(usage):
        return "missing"
    if all(_is_nonneg_int(usage.get(field)) for field in TOKEN_FIELDS):
        return "present"
    return "partial"


def _summarize_usage_items(items: list[dict[str, Any] | None], total_count: int) -> dict[str, Any]:
    present_dicts = [u for u in items if _has_any_token_count(u)]
    extra_fields = [
        field
        for field in OPTIONAL_TOKEN_FIELDS
        if any(_is_nonneg_int(u.get(field)) for u in present_dicts)
    ]
    fields_summary: dict[str, Any] = {}
    for field in (*TOKEN_FIELDS, *extra_fields):
        vals = [u[field] for u in present_dicts if _is_nonneg_int(u.get(field))]
        present = len(vals)
        missing = total_count - present
        fields_summary[field] = {
            "present_count": present,
            "missing_count": missing,
            "sum_observed": sum(vals) if present > 0 else None,
            "mean_observed": round(sum(vals) / present, 3) if present > 0 else None,
            "min_observed": min(vals) if present > 0 else None,
            "max_observed": max(vals) if present > 0 else None,
        }
    return {
        "total_items": total_count,
        "present_items": len(present_dicts),
        "missing_items": total_count - len(present_dicts),
        "complete": total_count > 0 and len(present_dicts) == total_count
        and all(fields_summary[f]["missing_count"] == 0 for f in TOKEN_FIELDS),
        "fields": fields_summary,
    }


def _optional_rate(pricing: dict[str, Any], key: str) -> tuple[bool, float | None]:
    if key not in pricing or pricing[key] is None:
        return True, None
    val = pricing[key]
    if not _is_number(val) or val < 0:
        return False, None
    return True, float(val)


def _evaluate_cost(
    model: str,
    attempt_usages: list[dict[str, Any] | None],
    pricing: dict[str, Any] | None,
) -> dict[str, Any]:
    if pricing is None:
        return {
            "calculated": False,
            "complete": False,
            "status": "not_calculated",
            "reason": f"Chưa có bảng giá xác thực (kèm nguồn và ngày áp dụng YYYY-MM-DD) cho model '{model}'.",
            "estimated_usd": None,
            "pricing": None,
        }
    if not isinstance(pricing, dict):
        return {
            "calculated": False,
            "complete": False,
            "status": "invalid_pricing",
            "reason": (
                "Bảng giá không hợp lệ (cần object JSON gồm model, input_per_1m_usd, "
                "output_per_1m_usd, source, effective_date theo YYYY-MM-DD)."
            ),
            "estimated_usd": None,
            "pricing": None,
        }
    pricing_model = pricing.get("model")
    if not isinstance(pricing_model, str) or not pricing_model.strip() or pricing_model.strip() != model:
        return {
            "calculated": False,
            "complete": False,
            "status": "model_mismatch",
            "reason": f"Bảng giá áp dụng cho '{pricing_model}', không khớp model capture '{model}'.",
            "estimated_usd": None,
            "pricing": None,
        }
    source = pricing.get("source")
    effective_date = pricing.get("effective_date")
    input_rate = pricing.get("input_per_1m_usd")
    output_rate = pricing.get("output_per_1m_usd")
    currency = pricing.get("currency", "USD")
    output_includes_thoughts = pricing.get("output_includes_thoughts", True)

    ok_cached, cached_input_rate = _optional_rate(pricing, "cached_input_per_1m_usd")
    ok_thoughts, explicit_thoughts_rate = _optional_rate(pricing, "thoughts_per_1m_usd")
    ok_tool_use, tool_use_rate = _optional_rate(pricing, "tool_use_prompt_per_1m_usd")

    if not _is_valid_source(source):
        return {
            "calculated": False,
            "complete": False,
            "status": "invalid_pricing",
            "reason": "Bảng giá thiếu hoặc sai định dạng nguồn (source).",
            "estimated_usd": None,
            "pricing": None,
        }
    if not _is_valid_iso_date(effective_date):
        return {
            "calculated": False,
            "complete": False,
            "status": "invalid_pricing",
            "reason": (
                f"Ngày áp dụng bảng giá (effective_date={effective_date!r}) không hợp lệ; "
                "cần ngày dương lịch chuẩn ISO YYYY-MM-DD."
            ),
            "estimated_usd": None,
            "pricing": None,
        }
    if (
        not _is_number(input_rate) or input_rate < 0
        or not _is_number(output_rate) or output_rate < 0
        or not ok_cached or not ok_thoughts or not ok_tool_use
        or type(output_includes_thoughts) is not bool
        or not isinstance(currency, str) or currency.strip().upper() != "USD"
    ):
        return {
            "calculated": False,
            "complete": False,
            "status": "invalid_pricing",
            "reason": "Bảng giá có đơn giá âm/không hợp lệ hoặc cấu hình currency/output_includes_thoughts sai.",
            "estimated_usd": None,
            "pricing": None,
        }

    effective_thoughts_rate = (
        explicit_thoughts_rate
        if explicit_thoughts_rate is not None
        else (float(output_rate) if output_includes_thoughts else None)
    )

    pricing_meta: dict[str, Any] = {
        "model": pricing_model.strip(),
        "currency": "USD",
        "input_per_1m_usd": float(input_rate),
        "cached_input_per_1m_usd": cached_input_rate,
        "output_per_1m_usd": float(output_rate),
        "thoughts_per_1m_usd": effective_thoughts_rate,
        "thoughts_billed_at_output_rate": explicit_thoughts_rate is None and output_includes_thoughts,
        "tool_use_prompt_per_1m_usd": tool_use_rate,
        "source": source.strip(),
        "effective_date": effective_date.strip(),
    }

    priced_attempts = 0
    missing_usage_attempts = 0
    invalid_usage_attempts = 0
    missing_total_token_attempts = 0
    unaccounted_token_attempts = 0

    total_prompt = 0
    total_cached_in = 0
    total_uncached_in = 0
    total_candidates = 0
    total_thoughts = 0
    total_tool_use = 0
    total_unaccounted = 0

    for u in attempt_usages:
        if not isinstance(u, dict) or not _has_any_token_count(u):
            missing_usage_attempts += 1
            continue
        prompt = u.get("prompt_token_count")
        candidates = u.get("candidates_token_count")
        if not _is_nonneg_int(prompt) or not _is_nonneg_int(candidates):
            missing_usage_attempts += 1
            continue

        raw_cached = u.get("cached_content_token_count")
        raw_thoughts = u.get("thoughts_token_count")
        raw_tool_use = u.get("tool_use_prompt_token_count")
        raw_total = u.get("total_token_count")
        if any(
            v is not None and not _is_nonneg_int(v)
            for v in (raw_cached, raw_thoughts, raw_tool_use, raw_total)
        ):
            invalid_usage_attempts += 1
            continue

        cached = raw_cached or 0
        thoughts = raw_thoughts or 0
        tool_use = raw_tool_use or 0

        # Gemini API's prompt_token_count includes cached_content_token_count.
        if cached > prompt:
            invalid_usage_attempts += 1
            continue

        known_total = prompt + candidates + thoughts + tool_use
        unaccounted = 0
        if raw_total is None:
            missing_total_token_attempts += 1
        else:
            if raw_total < known_total:
                invalid_usage_attempts += 1
                continue
            if raw_total > known_total:
                unaccounted = raw_total - known_total
                unaccounted_token_attempts += 1

        priced_attempts += 1
        total_prompt += prompt
        total_cached_in += cached
        total_uncached_in += prompt - cached
        total_candidates += candidates
        total_thoughts += thoughts
        total_tool_use += tool_use
        total_unaccounted += unaccounted

    tokens_breakdown = {
        "prompt_tokens_total": total_prompt,
        "uncached_input_tokens": total_uncached_in,
        "cached_input_tokens": total_cached_in,
        "candidates_output_tokens": total_candidates,
        "thoughts_output_tokens": total_thoughts,
        "billable_output_tokens": total_candidates + total_thoughts,
        "tool_use_prompt_tokens": total_tool_use,
        "unaccounted_tokens": total_unaccounted,
    }

    if priced_attempts == 0:
        if invalid_usage_attempts > 0 and missing_usage_attempts == 0:
            return {
                "calculated": False,
                "complete": False,
                "status": "invalid_usage",
                "reason": (
                    f"Dữ liệu token usage không nhất quán ở {invalid_usage_attempts}/{len(attempt_usages)} lượt "
                    "(ví dụ cached_content_token_count > prompt_token_count hoặc total_token_count nhỏ hơn tổng thành phần)."
                ),
                "priced_attempts": 0,
                "missing_usage_attempts": missing_usage_attempts,
                "invalid_usage_attempts": invalid_usage_attempts,
                "missing_total_token_attempts": 0,
                "tokens": tokens_breakdown,
                "estimated_usd": None,
                "pricing": pricing_meta,
            }
        return {
            "calculated": False,
            "complete": False,
            "status": "missing_usage",
            "reason": "Thiếu dữ liệu prompt_token_count và candidates_token_count để tính chi phí.",
            "priced_attempts": 0,
            "missing_usage_attempts": missing_usage_attempts,
            "invalid_usage_attempts": invalid_usage_attempts,
            "missing_total_token_attempts": 0,
            "tokens": tokens_breakdown,
            "estimated_usd": None,
            "pricing": pricing_meta,
        }

    missing_rate_fields: list[str] = []
    if total_cached_in > 0 and cached_input_rate is None:
        missing_rate_fields.append("cached_input_per_1m_usd")
    if total_thoughts > 0 and effective_thoughts_rate is None:
        missing_rate_fields.append("thoughts_per_1m_usd")
    if total_tool_use > 0 and tool_use_rate is None:
        missing_rate_fields.append("tool_use_prompt_per_1m_usd")

    if missing_rate_fields:
        return {
            "calculated": False,
            "complete": False,
            "status": "missing_rate",
            "reason": (
                "Thiếu đơn giá trong bảng giá cho loại token đã quan sát: "
                + ", ".join(missing_rate_fields)
                + ". Chi phí chưa được tính để tránh sai lệch hoặc đánh dấu complete sai."
            ),
            "missing_rate_fields": missing_rate_fields,
            "priced_attempts": priced_attempts,
            "missing_usage_attempts": missing_usage_attempts,
            "invalid_usage_attempts": invalid_usage_attempts,
            "missing_total_token_attempts": missing_total_token_attempts,
            "unaccounted_token_attempts": unaccounted_token_attempts,
            "tokens": tokens_breakdown,
            "estimated_usd": None,
            "pricing": pricing_meta,
        }

    uncached_input_usd = (total_uncached_in / 1_000_000.0) * float(input_rate)
    cached_input_usd = (
        (total_cached_in / 1_000_000.0) * float(cached_input_rate)
        if total_cached_in > 0 and cached_input_rate is not None
        else 0.0
    )
    input_usd = uncached_input_usd + cached_input_usd

    candidates_output_usd = (total_candidates / 1_000_000.0) * float(output_rate)
    thoughts_output_usd = (
        (total_thoughts / 1_000_000.0) * float(effective_thoughts_rate)
        if total_thoughts > 0 and effective_thoughts_rate is not None
        else 0.0
    )
    output_usd = candidates_output_usd + thoughts_output_usd

    tool_use_prompt_usd = (
        (total_tool_use / 1_000_000.0) * float(tool_use_rate)
        if total_tool_use > 0 and tool_use_rate is not None
        else 0.0
    )
    total_usd = input_usd + output_usd + tool_use_prompt_usd

    is_complete = (
        missing_usage_attempts == 0
        and invalid_usage_attempts == 0
        and missing_total_token_attempts == 0
        and total_unaccounted == 0
        and priced_attempts == len(attempt_usages)
    )
    if is_complete:
        status = "complete"
        priced_scope = (
            f"Toàn bộ {priced_attempts}/{len(attempt_usages)} lượt thử có đủ thành phần token tính phí "
            "và khớp total_token_count."
        )
        reason = priced_scope
    else:
        gaps: list[str] = []
        if missing_usage_attempts > 0:
            gaps.append(f"{missing_usage_attempts} lượt thiếu usage")
        if invalid_usage_attempts > 0:
            gaps.append(f"{invalid_usage_attempts} lượt usage không hợp lệ")
        if missing_total_token_attempts > 0:
            gaps.append(
                f"{missing_total_token_attempts} lượt thiếu total_token_count "
                "(chưa thể đối chiếu tổng các thành phần)"
            )
        if total_unaccounted > 0:
            gaps.append(
                f"{total_unaccounted} token trong total_token_count chưa được phân tách theo loại ở "
                f"{unaccounted_token_attempts} lượt"
            )
        status = (
            "partial_usage"
            if (
                missing_usage_attempts > 0
                or invalid_usage_attempts > 0
                or missing_total_token_attempts > 0
            )
            else "partial_unaccounted_tokens"
        )
        priced_scope = (
            f"Chỉ ước tính trên token đã quan sát của {priced_attempts}/{len(attempt_usages)} lượt thử "
            f"({'; '.join(gaps)})."
        )
        reason = priced_scope

    return {
        "calculated": True,
        "complete": is_complete,
        "status": status,
        "reason": reason,
        "priced_scope": priced_scope,
        "priced_attempts": priced_attempts,
        "missing_usage_attempts": missing_usage_attempts,
        "invalid_usage_attempts": invalid_usage_attempts,
        "missing_total_token_attempts": missing_total_token_attempts,
        "unaccounted_token_attempts": unaccounted_token_attempts,
        "partial_usage": not is_complete,
        "tokens": tokens_breakdown,
        "uncached_input_usd": round(uncached_input_usd, 8),
        "cached_input_usd": round(cached_input_usd, 8),
        "input_usd": round(input_usd, 8),
        "candidates_output_usd": round(candidates_output_usd, 8),
        "thoughts_output_usd": round(thoughts_output_usd, 8),
        "output_usd": round(output_usd, 8),
        "tool_use_prompt_usd": round(tool_use_prompt_usd, 8),
        "estimated_usd": round(total_usd, 8),
        "pricing": pricing_meta,
    }


def _verify_and_extract_score(
    capture_doc: dict[str, Any],
    rows: list[dict[str, Any]],
    cases_failed: int,
    score_doc: dict[str, Any],
) -> dict[str, Any]:
    if not isinstance(score_doc, dict):
        raise ValueError("Score report must be a JSON object")

    score_scope = score_doc.get("scope")
    if score_scope != EXPECTED_SCORE_SCOPE:
        raise ValueError(
            f"Score scope {score_scope!r} is not a capture replay "
            f"(expected {EXPECTED_SCORE_SCOPE!r}). Refuse to attach non-capture score."
        )

    capture_suite = capture_doc.get("suite_sha256")
    score_suite = score_doc.get("suite_sha256")
    if not isinstance(capture_suite, str) or not capture_suite.strip():
        raise ValueError("Capture suite_sha256 is required to verify score")
    if not isinstance(score_suite, str) or score_suite.strip() != capture_suite.strip():
        raise ValueError("Score suite_sha256 does not match capture suite_sha256")

    capture_model = capture_doc.get("model")
    score_model = score_doc.get("model")
    if not isinstance(capture_model, str) or not capture_model.strip():
        raise ValueError("Capture model is required to verify score")
    if not isinstance(score_model, str) or score_model.strip() != capture_model.strip():
        raise ValueError(
            f"Score model {score_model!r} does not match capture model {capture_model!r}"
        )

    score_rows = score_doc.get("rows")
    if not isinstance(score_rows, list) or not score_rows:
        raise ValueError("Score report rows must be a non-empty list")

    score_by_id: dict[str, dict[str, Any]] = {}
    for srow in score_rows:
        if not isinstance(srow, dict) or not isinstance(srow.get("id"), str) or not srow["id"].strip():
            raise ValueError("Each score row must have a non-empty string id")
        if srow["id"] in score_by_id:
            raise ValueError(f"Duplicate case id in score report: {srow['id']}")
        score_by_id[srow["id"]] = srow

    capture_ids = [row["id"] for row in rows]
    if len(set(capture_ids)) != len(capture_ids):
        raise ValueError("Duplicate case id in capture document")

    score_model_rows = [srow for srow in score_rows if srow.get("expected_model_call") is True]
    score_model_ids = [srow["id"] for srow in score_model_rows]
    if set(score_model_ids) != set(capture_ids) or len(score_model_ids) != len(capture_ids):
        missing = sorted(set(capture_ids) - set(score_model_ids))
        extra = sorted(set(score_model_ids) - set(capture_ids))
        raise ValueError(
            f"Score model-call case IDs do not match capture IDs "
            f"(missing_in_score={missing}, extra_in_score={extra})"
        )

    metrics = score_doc.get("metrics")
    if not isinstance(metrics, dict):
        raise ValueError("Score report metrics must be a JSON object")
    if metrics.get("cases") != len(score_rows):
        raise ValueError("Score metrics.cases does not match len(score.rows)")
    if metrics.get("model_cases") != len(capture_ids):
        raise ValueError("Score metrics.model_cases does not match capture case count")

    for row in rows:
        srow = score_by_id[row["id"]]
        if row["provider_error"]:
            if srow.get("mode") != "fallback" or srow.get("reason") != "provider_error":
                raise ValueError(
                    f"Score row '{row['id']}' contradicts capture provider_error=True "
                    f"(got mode={srow.get('mode')!r}, reason={srow.get('reason')!r})"
                )
        elif srow.get("reason") == "provider_error":
            raise ValueError(
                f"Score row '{row['id']}' reports provider_error but capture succeeded"
            )

    observed_model_fallbacks = sum(1 for srow in score_model_rows if srow.get("mode") == "fallback")
    if metrics.get("fallbacks_on_model_cases") != observed_model_fallbacks:
        raise ValueError("Score metrics.fallbacks_on_model_cases does not match score rows")

    expected_capture_sha = phase2.capture_sha256(capture_doc)
    score_capture_sha = score_doc.get("capture_sha256")
    if score_capture_sha is not None:
        if not isinstance(score_capture_sha, str) or score_capture_sha.strip() != expected_capture_sha:
            raise ValueError(
                "Score capture_sha256 does not match capture document "
                f"(score={score_capture_sha!r}, capture={expected_capture_sha!r})"
            )
        verification_method = "capture_sha256"
    else:
        try:
            replayed = phase2.score_capture_doc(capture_doc)
        except ValueError as exc:
            raise ValueError(
                "Legacy score lacks capture_sha256 and capture could not be verified by offline suite replay: "
                f"{exc}. Regenerate score from this capture with eval.phase2 --capture."
            ) from exc
        if replayed["metrics"] != metrics or replayed["rows"] != score_rows:
            raise ValueError(
                "Legacy score lacks capture_sha256 and does not match offline replay of this capture. "
                "Refuse to attach mismatched score; regenerate score with eval.phase2 --capture."
            )
        verification_method = "legacy_replay_verified"

    model_cases = int(metrics["model_cases"])
    model_fallbacks = int(metrics["fallbacks_on_model_cases"])
    reason_counts = Counter(
        r.get("reason") or "unknown"
        for r in score_rows
        if r.get("mode") == "fallback"
    )
    total_suite_cases = int(metrics["cases"])
    all_fallbacks = sum(reason_counts.values())
    return {
        "scorer_verified": True,
        "verification_method": verification_method,
        "score_scope": score_scope,
        "score_model": score_model.strip(),
        "score_capture_sha256": score_capture_sha.strip() if isinstance(score_capture_sha, str) else None,
        "provider_error_fallbacks": cases_failed,
        "provider_error_fallback_rate": _rate(cases_failed, len(rows)),
        "model_cases_total": model_cases,
        "model_cases_fallback_count": model_fallbacks,
        "model_cases_fallback_rate": _rate(model_fallbacks, model_cases),
        "suite_total_cases": total_suite_cases,
        "suite_total_fallbacks": all_fallbacks,
        "suite_fallback_rate": _rate(all_fallbacks, total_suite_cases),
        "suite_fallbacks_by_reason": dict(sorted(reason_counts.items())),
        "end_to_end_passed": metrics.get("passed"),
        "raw_verdict_ok": metrics.get("raw_verdict_ok"),
        "raw_schema_ok": metrics.get("raw_schema_ok"),
    }


def analyze_capture(
    capture_doc: dict[str, Any],
    *,
    score_doc: dict[str, Any] | None = None,
    pricing: dict[str, Any] | None = None,
) -> dict[str, Any]:
    model = str(capture_doc.get("model") or "")
    suite_sha256 = capture_doc.get("suite_sha256")
    raw_rows = capture_doc.get("rows", [])
    rows = [_normalize_row(r) for r in raw_rows]

    all_attempts = [(row["id"], attempt) for row in rows for attempt in row["attempts"]]
    cases_total = len(rows)
    cases_failed = sum(1 for row in rows if row["provider_error"])
    cases_succeeded = cases_total - cases_failed
    attempts_total = len(all_attempts)
    attempts_failed = sum(1 for _, a in all_attempts if a["provider_error"])
    attempts_succeeded = attempts_total - attempts_failed

    cases_retried = sum(1 for row in rows if row["retried"])
    cases_recovered_on_retry = sum(
        1 for row in rows if row["retried"] and row["attempts"][0]["provider_error"] and not row["provider_error"]
    )
    cases_failed_after_retry = sum(1 for row in rows if row["retried"] and row["provider_error"])
    cases_retry_skipped_timeout = sum(
        1 for row in rows if row.get("retry_skipped_reason") == "case_timeout_exceeded"
    )

    succ_attempt_latencies = [
        a["latency_ms"] for _, a in all_attempts if not a["provider_error"] and a["latency_ms"] is not None
    ]
    all_attempt_latencies = [a["latency_ms"] for _, a in all_attempts if a["latency_ms"] is not None]
    succ_case_latencies = [
        row["total_latency_ms"] for row in rows if not row["provider_error"] and row["total_latency_ms"] is not None
    ]
    all_case_latencies = [row["total_latency_ms"] for row in rows if row["total_latency_ms"] is not None]

    attempt_err_by_code: dict[str, list[str]] = defaultdict(list)
    for case_id, attempt in all_attempts:
        if attempt["provider_error"]:
            attempt_err_by_code[_http_error_bucket(attempt["http_code"])].append(case_id)

    first_attempt_err_by_code: dict[str, list[str]] = defaultdict(list)
    for row in rows:
        first = row["attempts"][0]
        if first["provider_error"]:
            first_attempt_err_by_code[_http_error_bucket(first["http_code"])].append(row["id"])

    final_err_by_code: dict[str, list[str]] = defaultdict(list)
    for row in rows:
        if row["provider_error"]:
            final_err_by_code[_http_error_bucket(row["http_code"])].append(row["id"])

    attempt_errors_summary = {
        code: {
            "count": len(ids),
            "rate_of_attempts": _rate(len(ids), attempts_total),
            "case_ids": sorted(set(ids)),
        }
        for code, ids in sorted(attempt_err_by_code.items())
    }
    first_attempt_errors_summary = {
        code: {
            "count": len(ids),
            "rate_of_cases": _rate(len(ids), cases_total),
            "case_ids": sorted(set(ids)),
        }
        for code, ids in sorted(first_attempt_err_by_code.items())
    }
    final_errors_summary = {
        code: {
            "count": len(ids),
            "rate_of_cases": _rate(len(ids), cases_total),
            "case_ids": sorted(set(ids)),
        }
        for code, ids in sorted(final_err_by_code.items())
    }

    fallback: dict[str, Any] = {
        "scorer_verified": False,
        "provider_error_fallbacks": cases_failed,
        "provider_error_fallback_rate": _rate(cases_failed, cases_total),
        "model_cases_total": cases_total,
        "model_cases_fallback_count": cases_failed,
        "model_cases_fallback_rate": _rate(cases_failed, cases_total),
        "note": "Ước tính từ cờ provider_error trong capture (chưa đối chiếu fallback do lỗi schema từ scorer).",
    }
    if score_doc is not None:
        fallback = _verify_and_extract_score(capture_doc, rows, cases_failed, score_doc)

    case_usages = [row["usage"] for row in rows]
    attempt_usages = [attempt["usage"] for _, attempt in all_attempts]
    missing_usage_case_ids = [row["id"] for row in rows if _usage_status(row["usage"]) != "present"]

    model_versions = sorted({
        v
        for v in (
            [row["model_version"] for row in rows]
            + [a["model_version"] for _, a in all_attempts]
        )
        if isinstance(v, str) and v.strip()
    })

    cost = _evaluate_cost(model, attempt_usages, pricing)

    per_case = []
    for row in rows:
        usage = row["usage"]
        prompt_tok = usage.get("prompt_token_count") if isinstance(usage, dict) and _is_nonneg_int(usage.get("prompt_token_count")) else None
        cand_tok = usage.get("candidates_token_count") if isinstance(usage, dict) and _is_nonneg_int(usage.get("candidates_token_count")) else None
        thoughts_tok = usage.get("thoughts_token_count") if isinstance(usage, dict) and _is_nonneg_int(usage.get("thoughts_token_count")) else None
        cached_tok = usage.get("cached_content_token_count") if isinstance(usage, dict) and _is_nonneg_int(usage.get("cached_content_token_count")) else None
        total_tok = usage.get("total_token_count") if isinstance(usage, dict) and _is_nonneg_int(usage.get("total_token_count")) else None
        billable_out = (cand_tok + (thoughts_tok or 0)) if cand_tok is not None else None
        per_case.append({
            "id": row["id"],
            "attempt_count": row["attempt_count"],
            "retried": row["retried"],
            "final_provider_error": row["provider_error"],
            "attempt_http_codes": [a["http_code"] for a in row["attempts"]],
            "attempt_errors": [a["provider_error"] for a in row["attempts"]],
            "attempt_http_timeouts_ms": [a["http_timeout_ms"] for a in row["attempts"]],
            "attempt_latencies_ms": [a["latency_ms"] for a in row["attempts"]],
            "backoff_ms": [a["backoff_before_ms"] for a in row["attempts"]],
            "total_latency_ms": row["total_latency_ms"],
            "usage_status": _usage_status(usage),
            "prompt_token_count": prompt_tok,
            "cached_content_token_count": cached_tok,
            "candidates_token_count": cand_tok,
            "thoughts_token_count": thoughts_tok,
            "billable_output_token_count": billable_out,
            "total_token_count": total_tok,
            "model_version": row["model_version"],
            "retry_skipped_reason": row["retry_skipped_reason"],
        })

    return {
        "meta": {
            "model": model,
            "model_versions_observed": model_versions,
            "suite_sha256": suite_sha256,
            "capture_sha256": phase2.capture_sha256(capture_doc),
            "retry_policy": capture_doc.get("retry_policy") or {
                "enabled": False,
                "max_retries": 0,
                "retry_http_codes": [503],
                "backoff_ms": 0,
                "sdk_retry_attempts": 1,
                "source": "legacy_single_attempt_capture",
            },
        },
        "percentile_method": PERCENTILE_METHOD,
        "samples": {
            "cases_total": cases_total,
            "cases_succeeded": cases_succeeded,
            "cases_failed": cases_failed,
            "attempts_total": attempts_total,
            "attempts_succeeded": attempts_succeeded,
            "attempts_failed": attempts_failed,
            "cases_retried": cases_retried,
            "cases_recovered_on_retry": cases_recovered_on_retry,
            "cases_failed_after_retry": cases_failed_after_retry,
            "cases_retry_skipped_timeout": cases_retry_skipped_timeout,
        },
        "latency": {
            "successful_attempts": summarize_latency(succ_attempt_latencies),
            "all_attempts": summarize_latency(all_attempt_latencies),
            "successful_cases_total": summarize_latency(succ_case_latencies),
            "all_cases_total": summarize_latency(all_case_latencies),
        },
        "errors": {
            "attempt_error_count": attempts_failed,
            "attempt_error_rate": _rate(attempts_failed, attempts_total),
            "attempt_errors_by_http_code": attempt_errors_summary,
            "first_attempt_error_count": sum(len(v) for v in first_attempt_err_by_code.values()),
            "first_attempt_error_rate": _rate(sum(len(v) for v in first_attempt_err_by_code.values()), cases_total),
            "first_attempt_errors_by_http_code": first_attempt_errors_summary,
            "final_error_count": cases_failed,
            "final_error_rate": _rate(cases_failed, cases_total),
            "final_errors_by_http_code": final_errors_summary,
        },
        "fallback": fallback,
        "token_usage": {
            "by_case_final": _summarize_usage_items(case_usages, cases_total),
            "by_all_attempts": _summarize_usage_items(attempt_usages, attempts_total),
            "missing_case_ids": missing_usage_case_ids,
        },
        "cost": cost,
        "per_case": per_case,
    }


def _fmt_ms(value: float | None) -> str:
    return MISSING_LABEL if value is None else f"{value:.3f}"


def _fmt_num(value: int | float | None) -> str:
    if value is None:
        return MISSING_LABEL
    if isinstance(value, int):
        return str(value)
    return f"{value:.3f}"


def _fmt_pct(rate: float | None, num: int, den: int) -> str:
    if rate is None or den <= 0:
        return f"{num}/{den} ({MISSING_LABEL})"
    return f"{num}/{den} ({rate * 100:.2f}%)"


def render_markdown(
    summary: dict[str, Any],
    *,
    capture_path: str | Path | None = None,
    score_path: str | Path | None = None,
) -> str:
    meta = summary["meta"]
    samples = summary["samples"]
    lat = summary["latency"]
    errors = summary["errors"]
    fallback = summary["fallback"]
    usage_case = summary["token_usage"]["by_case_final"]
    missing_ids = summary["token_usage"]["missing_case_ids"]
    cost = summary["cost"]

    lines = [
        "# Stock Analysis Desk · Báo cáo hiệu năng Phase 2C",
        "",
        "## Nguồn dữ liệu và cấu hình",
        "",
        f"- Model khai báo: `{meta['model'] or MISSING_LABEL}`",
        f"- Model version quan sát được: `{', '.join(meta['model_versions_observed']) if meta['model_versions_observed'] else MISSING_LABEL}`",
        f"- Suite SHA-256: `{meta['suite_sha256'] or MISSING_LABEL}`",
        f"- Capture SHA-256: `{meta.get('capture_sha256') or MISSING_LABEL}`",
    ]
    if capture_path is not None:
        lines.append(f"- Capture nguồn: `{capture_path}`")
    if score_path is not None:
        lines.append(f"- Score đối chiếu: `{score_path}`")
    if fallback.get("scorer_verified"):
        lines.append(
            f"- Xác thực score: `{fallback.get('verification_method')}` "
            f"(scope=`{fallback.get('score_scope')}`, model=`{fallback.get('score_model')}`)"
        )
    policy = meta["retry_policy"]
    policy_parts = [
        f"`enabled={policy.get('enabled')}`",
        f"`max_retries={policy.get('max_retries')}`",
        f"`retry_http_codes={policy.get('retry_http_codes')}`",
        f"`backoff_ms={policy.get('backoff_ms')}`",
        f"`sdk_retry_attempts={policy.get('sdk_retry_attempts')}`",
    ]
    if policy.get("request_timeout_ms") is not None:
        policy_parts.append(f"`request_timeout_ms={policy.get('request_timeout_ms')}`")
    if policy.get("case_timeout_ms") is not None:
        policy_parts.append(f"`case_timeout_ms={policy.get('case_timeout_ms')}`")
    if policy.get("first_attempt_timeout_ms") is not None:
        policy_parts.append(f"`first_attempt_timeout_ms={policy.get('first_attempt_timeout_ms')}`")
    lines.append(f"- Chính sách retry & timeout: {', '.join(policy_parts)}")
    if policy.get("timeout_scope"):
        lines.append(
            "- Phạm vi timeout HTTP & đo thời gian thực: mỗi attempt (kể cả attempt đầu) đặt "
            "`HttpOptions.timeout = min(request_timeout_ms, ngân sách còn lại của ca)`; "
            "đây là giới hạn timeout phía HTTP client (không cưỡng chế ngắt tiến trình), "
            "còn độ trễ báo cáo luôn đo theo thời gian thực (`perf_counter`) của từng attempt và toàn bộ ca."
        )
    lines.extend([
        "",
        "## Tổng quan số mẫu, lỗi và fallback",
        "",
        "| Chỉ số | Giá trị |",
        "|---|---|",
        f"| Tổng số ca gọi model | {samples['cases_total']} |",
        f"| Ca thành công / Ca lỗi cuối | {samples['cases_succeeded']} / {samples['cases_failed']} |",
        f"| Tổng số lượt thử (attempts) | {samples['attempts_total']} |",
        f"| Lượt thử thành công / Lượt thử lỗi | {samples['attempts_succeeded']} / {samples['attempts_failed']} |",
        f"| Ca có retry / Phục hồi sau retry / Vẫn lỗi sau retry | {samples['cases_retried']} / {samples['cases_recovered_on_retry']} / {samples['cases_failed_after_retry']} |",
        f"| Tỷ lệ lỗi theo lượt thử (all attempts) | {_fmt_pct(errors['attempt_error_rate'], errors['attempt_error_count'], samples['attempts_total'])} |",
        f"| Tỷ lệ lỗi ngay attempt đầu | {_fmt_pct(errors['first_attempt_error_rate'], errors['first_attempt_error_count'], samples['cases_total'])} |",
        f"| Tỷ lệ lỗi cuối cùng (sau retry nếu có) | {_fmt_pct(errors['final_error_rate'], errors['final_error_count'], samples['cases_total'])} |",
        f"| Tỷ lệ fallback trên các ca cần gọi model | {_fmt_pct(fallback['model_cases_fallback_rate'], fallback['model_cases_fallback_count'], fallback['model_cases_total'])} |",
    ])
    if fallback.get("scorer_verified"):
        reasons = ", ".join(
            f"`{reason}`={cnt}" for reason, cnt in fallback.get("suite_fallbacks_by_reason", {}).items()
        ) or "không có"
        lines.append(
            f"| Fallback toàn bộ suite ({fallback['suite_total_cases']} ca, gồm cả ca tool suy giảm) "
            f"| {_fmt_pct(fallback['suite_fallback_rate'], fallback['suite_total_fallbacks'], fallback['suite_total_cases'])} ({reasons}) |"
        )
        if fallback.get("end_to_end_passed") is not None:
            lines.append(
                f"| Điểm đối chiếu scorer (end-to-end / raw verdict) "
                f"| {fallback['end_to_end_passed']}/{fallback['suite_total_cases']} / {fallback['raw_verdict_ok']}/{fallback['model_cases_total']} |"
            )
    else:
        lines.append(f"| Ghi chú fallback | {fallback['note']} |")

    lines.extend([
        "",
        "## Phân bố lỗi theo mã HTTP",
        "",
        "### Theo toàn bộ lượt thử (giữ nguyên lỗi attempt đầu kể cả khi ca phục hồi sau retry)",
        "",
    ])
    if errors["attempt_errors_by_http_code"]:
        lines.extend([
            "| Mã HTTP | Số lượt lỗi | Tỷ lệ trên tổng lượt thử | Ca liên quan |",
            "|---|---:|---:|---|",
        ])
        for code, info in errors["attempt_errors_by_http_code"].items():
            lines.append(
                f"| `{code}` | {info['count']} | {_fmt_pct(info['rate_of_attempts'], info['count'], samples['attempts_total'])} | {', '.join(info['case_ids'])} |"
            )
    else:
        lines.append("- Không ghi nhận lỗi ở bất kỳ lượt thử nào.")

    lines.extend([
        "",
        "### Theo kết quả cuối cùng của từng ca",
        "",
    ])
    if errors["final_errors_by_http_code"]:
        lines.extend([
            "| Mã HTTP | Số ca lỗi cuối | Tỷ lệ trên tổng số ca | Ca liên quan |",
            "|---|---:|---:|---|",
        ])
        for code, info in errors["final_errors_by_http_code"].items():
            lines.append(
                f"| `{code}` | {info['count']} | {_fmt_pct(info['rate_of_cases'], info['count'], samples['cases_total'])} | {', '.join(info['case_ids'])} |"
            )
    else:
        lines.append("- Không còn ca nào lỗi ở kết quả cuối cùng.")

    lines.extend([
        "",
        "## Thống kê độ trễ (Latency, ms)",
        "",
        f"- Cách tính percentile: {summary['percentile_method']}",
        "- Lưu ý cỡ mẫu: khi `n < 20`, giá trị `p95` nhạy với giá trị lớn nhất (`max`); cần đọc kèm `n` và `max`.",
        "",
        "| Nhóm mẫu | Số mẫu (n) | Min (ms) | p50 (ms) | p95 (ms) | Max (ms) | Mean (ms) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    latency_rows = [
        ("Lượt gọi thành công (per-attempt)", lat["successful_attempts"]),
        ("Toàn bộ lượt thử (per-attempt, gồm cả lỗi)", lat["all_attempts"]),
        ("Tổng thời gian ca thành công (end-to-end, gồm backoff nếu retry)", lat["successful_cases_total"]),
        ("Tổng thời gian toàn bộ ca (end-to-end, gồm backoff và lỗi)", lat["all_cases_total"]),
    ]
    for label, stats in latency_rows:
        lines.append(
            f"| {label} | {stats['count']} | {_fmt_ms(stats['min_ms'])} | {_fmt_ms(stats['p50_ms'])} | "
            f"{_fmt_ms(stats['p95_ms'])} | {_fmt_ms(stats['max_ms'])} | {_fmt_ms(stats['mean_ms'])} |"
        )

    lines.extend([
        "",
        "## Token usage",
        "",
        f"- Ca có dữ liệu usage: {usage_case['present_items']}/{usage_case['total_items']}.",
        f"- Ca thiếu dữ liệu usage: {usage_case['missing_items']}/{usage_case['total_items']}"
        + (f" (`{', '.join(missing_ids)}` — {MISSING_LABEL})." if missing_ids else "."),
    ])
    if not usage_case["complete"]:
        lines.append(
            "- Các tổng/trung bình dưới đây chỉ tính trên nhóm mẫu có dữ liệu; các mẫu thiếu usage không được quy về `0`."
        )
    lines.extend([
        "",
        "| Trường token | Có dữ liệu | Thiếu dữ liệu | Tổng (quan sát được) | Trung bình (quan sát được) | Min | Max |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for field, info in usage_case["fields"].items():
        lines.append(
            f"| `{field}` | {info['present_count']} | {info['missing_count']} | "
            f"{_fmt_num(info['sum_observed'])} | {_fmt_num(info['mean_observed'])} | "
            f"{_fmt_num(info['min_observed'])} | {_fmt_num(info['max_observed'])} |"
        )

    lines.extend([
        "",
        "## Chi phí ước tính",
        "",
    ])
    if cost["calculated"]:
        pinfo = cost["pricing"]
        tok = cost["tokens"]
        rate_parts = [
            f"input không cache `${pinfo['input_per_1m_usd']}` / 1M",
            f"output `${pinfo['output_per_1m_usd']}` / 1M",
        ]
        if pinfo.get("cached_input_per_1m_usd") is not None:
            rate_parts.append(f"cached input `${pinfo['cached_input_per_1m_usd']}` / 1M")
        if pinfo.get("thoughts_per_1m_usd") is not None:
            suffix = " (theo giá output)" if pinfo.get("thoughts_billed_at_output_rate") else ""
            rate_parts.append(f"thinking `${pinfo['thoughts_per_1m_usd']}` / 1M{suffix}")
        if pinfo.get("tool_use_prompt_per_1m_usd") is not None:
            rate_parts.append(f"tool-use prompt `${pinfo['tool_use_prompt_per_1m_usd']}` / 1M")
        lines.extend([
            f"- Trạng thái: `{cost['status']}` (`complete={cost['complete']}`) — {cost['reason']}",
            f"- Bảng giá áp dụng cho `{pinfo['model']}`: {', '.join(rate_parts)}.",
            f"- Nguồn: {pinfo['source']} (ngày áp dụng: `{pinfo['effective_date']}`).",
            (
                f"- Token tính phí (không đếm trùng cached input): uncached input `{tok['uncached_input_tokens']}`, "
                f"cached input `{tok['cached_input_tokens']}` (tổng prompt `{tok['prompt_tokens_total']}`), "
                f"candidates output `{tok['candidates_output_tokens']}`, "
                f"thinking output `{tok['thoughts_output_tokens']}` "
                f"(tổng output tính phí `{tok['billable_output_tokens']}`)."
            ),
            (
                f"- Ước tính chi phí: uncached input `${cost['uncached_input_usd']:.8f}`, "
                f"cached input `${cost['cached_input_usd']:.8f}`, "
                f"candidates output `${cost['candidates_output_usd']:.8f}`, "
                f"thinking output `${cost['thoughts_output_usd']:.8f}`, "
                f"tổng `${cost['estimated_usd']:.8f}`."
            ),
        ])
    else:
        lines.extend([
            f"- Trạng thái: **không tính** (`{cost['status']}`, `complete=False`).",
            f"- Lý do: {cost['reason']}",
            "- Nguyên tắc: chỉ tính chi phí khi có bảng giá khớp chính xác model, nguồn, ngày chuẩn ISO `YYYY-MM-DD`, và đủ đơn giá cho mọi loại token đã quan sát.",
        ])

    lines.extend([
        "",
        "## Chi tiết từng ca",
        "",
        "| Case ID | Attempts | Mã HTTP từng attempt | Latency từng attempt (ms) | Tổng latency (ms) | Kết quả cuối | Prompt tokens | Output tokens | Total tokens |",
        "|---|---:|---|---|---:|---|---:|---:|---:|",
    ])
    for row in summary["per_case"]:
        http_str = ", ".join(
            str(code) if code is not None else ("err" if is_err else "ok")
            for code, is_err in zip(row["attempt_http_codes"], row["attempt_errors"])
        )
        lat_str = ", ".join(_fmt_ms(v) for v in row["attempt_latencies_ms"])
        outcome = "provider_error" if row["final_provider_error"] else ("ok (recovered)" if row["retried"] else "ok")
        if row["retry_skipped_reason"]:
            outcome += f" [{row['retry_skipped_reason']}]"
        lines.append(
            f"| `{row['id']}` | {row['attempt_count']} | {http_str} | {lat_str} | "
            f"{_fmt_ms(row['total_latency_ms'])} | {outcome} | "
            f"{_fmt_num(row['prompt_token_count'])} | {_fmt_num(row['candidates_token_count'])} | "
            f"{_fmt_num(row['total_token_count'])} |"
        )
    lines.append("")
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True, help="Input capture JSON path.")
    parser.add_argument("--score", type=Path, default=None, help="Optional Phase 2 scorer report JSON path.")
    parser.add_argument("--pricing", type=Path, default=None, help="Optional JSON pricing table matching capture model.")
    parser.add_argument("--out-md", type=Path, required=True, help="Fresh Markdown report output path.")
    parser.add_argument("--out-json", type=Path, default=None, help="Optional fresh JSON summary output path.")
    args = parser.parse_args(argv)

    if args.out_md.exists():
        parser.error("Markdown output already exists. Choose a fresh --out-md path.")
    if args.out_json is not None and args.out_json.exists():
        parser.error("JSON output already exists. Choose a fresh --out-json path.")

    capture_doc = json.loads(args.capture.read_bytes())
    score_doc = json.loads(args.score.read_bytes()) if args.score is not None else None
    pricing_doc = json.loads(args.pricing.read_bytes()) if args.pricing is not None else None

    try:
        summary = analyze_capture(capture_doc, score_doc=score_doc, pricing=pricing_doc)
    except ValueError as exc:
        parser.error(str(exc))
    md = render_markdown(summary, capture_path=args.capture, score_path=args.score)

    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    with args.out_md.open("x", encoding="utf-8") as handle:
        handle.write(md)

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        with args.out_json.open("x", encoding="utf-8") as handle:
            json.dump(summary, handle, ensure_ascii=False, indent=2)
            handle.write("\n")

    print(f"Wrote performance report to {args.out_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
