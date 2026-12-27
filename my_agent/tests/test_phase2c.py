import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from google.genai import errors, types
import pytest

from eval import capture_phase2b, perf_report, phase2


class FakeClock:
    def __init__(self, start: float = 100.0):
        self.now = start
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.now

    def advance_ms(self, ms: float) -> None:
        self.now += ms / 1000.0

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


class FakeUsage:
    def __init__(self, prompt: int, candidates: int, total: int | None = None):
        self._data = {
            "prompt_token_count": prompt,
            "candidates_token_count": candidates,
            "total_token_count": prompt + candidates if total is None else total,
            "service_tier": "standard",
        }

    def model_dump(self, mode="json", exclude_none=True):
        return {k: v for k, v in self._data.items() if not exclude_none or v is not None}


def _golden_raw(case):
    return json.dumps({
        "verdict": case.allowed[0],
        "evidence": [phase2.TOOLS[k] for k in case.tools],
    })


@pytest.fixture(scope="module")
def suite_and_manifest():
    cases, profiles, digest = phase2.load_suite()
    manifest = phase2.pilot_manifest(cases, profiles, digest)
    return cases, profiles, digest, manifest


def test_retry_503_recovers_scores_correctly_and_keeps_first_attempt_error_in_report(
    suite_and_manifest, tmp_path
):
    cases, profiles, digest, manifest = suite_and_manifest
    by_id = {c.id: c for c in cases}
    clock = FakeClock()
    seen_calls = []

    def generate_content(*, model, contents, config):
        # Identify case by matching contents against manifest rows.
        req_id = next(r["id"] for r in manifest["rows"] if r["contents"] == contents)
        seen_calls.append((req_id, config))
        if req_id == "up01" and sum(1 for cid, _ in seen_calls if cid == "up01") == 1:
            clock.advance_ms(1200.0)
            raise errors.ServerError(503, {"error": {"code": 503, "message": "Service unavailable"}})
        clock.advance_ms(800.0 if req_id == "up01" else 500.0)
        return SimpleNamespace(
            text=_golden_raw(by_id[req_id]),
            model_version="mock-gemini-3.5-flash-lite",
            usage_metadata=FakeUsage(200, 40),
        )

    client = SimpleNamespace(models=SimpleNamespace(generate_content=generate_content))
    policy = capture_phase2b.RetryPolicy.retry_503(
        backoff_ms=1000, request_timeout_ms=60_000, case_timeout_ms=90_000
    )
    capture_doc = capture_phase2b.capture(
        client,
        "mock-gemini-3.5-flash-lite",
        manifest,
        retry_policy=policy,
        clock=clock,
        sleep_fn=clock.sleep,
    )

    assert clock.sleeps == [1.0]
    assert len(seen_calls) == 15
    up01 = capture_doc["rows"][0]
    assert up01["id"] == "up01"
    assert up01["provider_error"] is False
    assert up01["attempt_count"] == 2
    assert up01["retried"] is True
    assert up01["total_latency_ms"] == 3000.0
    assert up01["latency_ms"] == 3000.0
    assert up01["attempts"][0]["provider_error"] is True
    assert up01["attempts"][0]["http_code"] == 503
    assert up01["attempts"][0]["latency_ms"] == 1200.0
    assert up01["attempts"][0]["usage"] is None
    assert up01["attempts"][1]["provider_error"] is False
    assert up01["attempts"][1]["backoff_before_ms"] == 1000.0
    assert up01["attempts"][1]["latency_ms"] == 800.0
    assert up01["attempts"][1]["usage"]["total_token_count"] == 240

    # Compatibility with existing Phase 2 scorer: recovered case must pass rubric checks.
    capture_path = tmp_path / "retry-recovered-capture.json"
    capture_path.write_text(json.dumps(capture_doc), encoding="utf-8")
    captures, model = phase2.load_capture(capture_path, manifest)
    assert model == "mock-gemini-3.5-flash-lite"
    score_report = phase2.score_capture_doc(
        capture_doc, cases=cases, profiles=profiles, suite_hash=digest, manifest=manifest
    )
    assert score_report["metrics"]["passed"] == 24
    assert score_report["metrics"]["raw_schema_ok"] == 14
    assert score_report["metrics"]["raw_verdict_ok"] == 14
    assert score_report["metrics"]["fallbacks_on_model_cases"] == 0
    assert score_report["capture_sha256"] == phase2.capture_sha256(capture_doc)
    up01_scored = next(r for r in score_report["rows"] if r["id"] == "up01")
    assert up01_scored["passed"] is True
    assert up01_scored["raw_verdict"] == "BUY"
    assert up01_scored["reply_verdict"] == "BUY"
    assert up01_scored["mode"] == "llm"

    # Performance report MUST still show the first-attempt HTTP 503 error and separate latencies.
    summary = perf_report.analyze_capture(capture_doc, score_doc=score_report)
    assert summary["fallback"]["verification_method"] == "capture_sha256"
    assert summary["samples"]["cases_total"] == 14
    assert summary["samples"]["attempts_total"] == 15
    assert summary["samples"]["cases_retried"] == 1
    assert summary["samples"]["cases_recovered_on_retry"] == 1
    assert summary["errors"]["attempt_error_count"] == 1
    assert summary["errors"]["attempt_errors_by_http_code"]["503"]["count"] == 1
    assert summary["errors"]["attempt_errors_by_http_code"]["503"]["case_ids"] == ["up01"]
    assert summary["errors"]["first_attempt_errors_by_http_code"]["503"]["case_ids"] == ["up01"]
    assert summary["errors"]["final_error_count"] == 0
    assert summary["latency"]["successful_attempts"]["count"] == 14
    assert summary["latency"]["successful_attempts"]["max_ms"] == 800.0
    assert summary["latency"]["all_attempts"]["count"] == 15
    assert summary["latency"]["all_attempts"]["max_ms"] == 1200.0
    assert summary["latency"]["successful_cases_total"]["max_ms"] == 3000.0

    md = perf_report.render_markdown(summary)
    assert "| `503` | 1 | 1/15 (6.67%) | up01 |" in md
    assert "ok (recovered)" in md


def test_two_503s_stop_after_one_retry_and_fallback_safely(suite_and_manifest, tmp_path):
    cases, profiles, digest, manifest = suite_and_manifest
    by_id = {c.id: c for c in cases}
    clock = FakeClock()
    up01_calls = 0

    def generate_content(*, model, contents, config):
        nonlocal up01_calls
        req_id = next(r["id"] for r in manifest["rows"] if r["contents"] == contents)
        if req_id == "up01":
            up01_calls += 1
            clock.advance_ms(900.0)
            raise errors.ServerError(503, {"error": {"code": 503, "message": "Overloaded"}})
        clock.advance_ms(400.0)
        return SimpleNamespace(
            text=_golden_raw(by_id[req_id]),
            model_version="mock-gemini-3.5-flash-lite",
            usage_metadata=FakeUsage(210, 42),
        )

    client = SimpleNamespace(models=SimpleNamespace(generate_content=generate_content))
    policy = capture_phase2b.RetryPolicy.retry_503(backoff_ms=1000)
    capture_doc = capture_phase2b.capture(
        client,
        "mock-gemini-3.5-flash-lite",
        manifest,
        retry_policy=policy,
        clock=clock,
        sleep_fn=clock.sleep,
    )

    assert up01_calls == 2  # At most 1 retry (never 3 attempts).
    assert clock.sleeps == [1.0]
    up01 = capture_doc["rows"][0]
    assert up01["provider_error"] is True
    assert up01["raw"] is None
    assert up01["http_code"] == 503
    assert up01["error_type"] == "ServerError"
    assert up01["attempt_count"] == 2
    assert up01["retried"] is True
    assert up01["total_latency_ms"] == 2800.0
    assert [a["http_code"] for a in up01["attempts"]] == [503, 503]

    capture_path = tmp_path / "two-503-capture.json"
    capture_path.write_text(json.dumps(capture_doc), encoding="utf-8")
    captures, _ = phase2.load_capture(capture_path, manifest)
    score_report = phase2.score_capture_doc(
        capture_doc, cases=cases, profiles=profiles, suite_hash=digest, manifest=manifest
    )
    assert score_report["metrics"]["passed"] == 23
    assert score_report["metrics"]["fallbacks_on_model_cases"] == 1
    up01_scored = next(r for r in score_report["rows"] if r["id"] == "up01")
    assert up01_scored["passed"] is False
    assert up01_scored["mode"] == "fallback"
    assert up01_scored["reason"] == "provider_error"
    assert up01_scored["reply_verdict"] == phase2.INSUFFICIENT
    assert up01_scored["checks"]["grounded_reply"] is True

    summary = perf_report.analyze_capture(capture_doc, score_doc=score_report)
    assert summary["samples"]["attempts_total"] == 15
    assert summary["samples"]["cases_failed_after_retry"] == 1
    assert summary["errors"]["attempt_errors_by_http_code"]["503"]["count"] == 2
    assert summary["errors"]["final_errors_by_http_code"]["503"]["count"] == 1
    assert summary["fallback"]["model_cases_fallback_count"] == 1
    assert summary["token_usage"]["missing_case_ids"] == ["up01"]


@pytest.mark.parametrize("code", [401, 403, 404])
def test_401_403_404_never_retry_on_first_or_later_request(suite_and_manifest, code):
    cases, _, _, manifest = suite_and_manifest
    by_id = {c.id: c for c in cases}
    policy = capture_phase2b.RetryPolicy.retry_503(backoff_ms=1000)

    # Case 1: Error on first request stops early without retrying.
    clock1 = FakeClock()
    calls1 = []

    def fail_first(*, model, contents, config):
        calls1.append(contents)
        clock1.advance_ms(150.0)
        raise errors.ClientError(code, {"error": {"code": code, "message": "Client failure"}})

    doc1 = capture_phase2b.capture(
        SimpleNamespace(models=SimpleNamespace(generate_content=fail_first)),
        "mock-model",
        manifest,
        retry_policy=policy,
        clock=clock1,
        sleep_fn=clock1.sleep,
    )
    assert len(calls1) == 1
    assert clock1.sleeps == []
    assert len(doc1["rows"]) == 1
    assert doc1["rows"][0]["attempt_count"] == 1
    assert doc1["rows"][0]["retried"] is False
    assert doc1["rows"][0]["http_code"] == code

    # Case 2: Error on second request never retries, continues remaining requests.
    small_manifest = {"suite_sha256": manifest["suite_sha256"], "rows": manifest["rows"][:3]}
    clock2 = FakeClock()
    calls2 = []

    def fail_second(*, model, contents, config):
        req_id = next(r["id"] for r in small_manifest["rows"] if r["contents"] == contents)
        calls2.append(req_id)
        clock2.advance_ms(100.0)
        if req_id == small_manifest["rows"][1]["id"]:
            raise errors.ClientError(code, {"error": {"code": code, "message": "Client failure"}})
        return SimpleNamespace(
            text=_golden_raw(by_id[req_id]),
            model_version="mock-model",
            usage_metadata=FakeUsage(100, 20),
        )

    doc2 = capture_phase2b.capture(
        SimpleNamespace(models=SimpleNamespace(generate_content=fail_second)),
        "mock-model",
        small_manifest,
        retry_policy=policy,
        clock=clock2,
        sleep_fn=clock2.sleep,
    )
    assert calls2 == [r["id"] for r in small_manifest["rows"]]
    assert clock2.sleeps == []
    assert doc2["rows"][1]["attempt_count"] == 1
    assert doc2["rows"][1]["retried"] is False
    assert doc2["rows"][1]["provider_error"] is True
    assert doc2["rows"][1]["http_code"] == code


def test_baseline_default_mode_does_not_retry_503_and_sdk_retries_disabled(
    suite_and_manifest, tmp_path, monkeypatch
):
    _, _, _, manifest = suite_and_manifest
    small_manifest = {"suite_sha256": manifest["suite_sha256"], "rows": manifest["rows"][:2]}
    clock = FakeClock()
    calls = []

    def fail_up01_503(*, model, contents, config):
        req_id = next(r["id"] for r in small_manifest["rows"] if r["contents"] == contents)
        calls.append(req_id)
        clock.advance_ms(200.0)
        if req_id == "up01":
            raise errors.ServerError(503, {"error": {"code": 503, "message": "Overloaded"}})
        return SimpleNamespace(text='{"verdict":"SELL","evidence":["price_agent","news_agent","reddit_sentiment_agent"]}',
                               model_version="mock", usage_metadata=FakeUsage(150, 30))

    doc = capture_phase2b.capture(
        SimpleNamespace(models=SimpleNamespace(generate_content=fail_up01_503)),
        "mock",
        small_manifest,
        clock=clock,
        sleep_fn=clock.sleep,
    )
    assert calls == ["up01", "down01"]
    assert clock.sleeps == []
    assert doc["retry_policy"]["enabled"] is False
    assert doc["retry_policy"]["max_retries"] == 0
    assert doc["retry_policy"]["sdk_retry_attempts"] == 1
    assert doc["rows"][0]["attempt_count"] == 1
    assert doc["rows"][0]["retried"] is False

    # Verify CLI main() ALWAYS constructs genai.Client with sdk retry attempts=1 (both modes).
    client_inits = []

    class DummyClient:
        def __init__(self, **kwargs):
            client_inits.append(kwargs)
            self.models = SimpleNamespace(generate_content=self._generate)

        def _generate(self, *, model, contents, config):
            return SimpleNamespace(text="{}", model_version=model, usage_metadata=None)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    monkeypatch.setenv("GEMINI_API_KEY", "offline-test-key")
    with (
        patch("socket.socket.connect", side_effect=AssertionError("Offline only")) as connect,
        patch.object(capture_phase2b.genai, "Client", DummyClient),
        patch.object(phase2, "pilot_manifest", return_value=small_manifest),
    ):
        out_base = tmp_path / "base.json"
        out_retry = tmp_path / "retry.json"
        assert capture_phase2b.main(["--model", "mock-model", "--capture", str(out_base)]) == 0
        assert capture_phase2b.main(["--model", "mock-model", "--retry-503", "--capture", str(out_retry)]) == 0
        connect.assert_not_called()

    assert len(client_inits) == 2
    for init_kwargs in client_inits:
        opts = init_kwargs["http_options"]
        assert isinstance(opts, types.HttpOptions)
        assert opts.retry_options.attempts == 1


def test_retry_503_respects_case_timeout_budget_and_caps_attempt2_timeout(suite_and_manifest):
    cases, _, _, manifest = suite_and_manifest
    by_id = {c.id: c for c in cases}
    one_row_manifest = {"suite_sha256": manifest["suite_sha256"], "rows": [manifest["rows"][0]]}
    original_config = dict(one_row_manifest["rows"][0]["config"])

    # Case A: Attempt 1 consumes almost all case budget -> retry must be skipped.
    clock_a = FakeClock()
    calls_a = 0

    def slow_503(*, model, contents, config):
        nonlocal calls_a
        calls_a += 1
        clock_a.advance_ms(89_500.0)
        raise errors.ServerError(503, {"error": {"code": 503, "message": "Slow 503"}})

    doc_a = capture_phase2b.capture(
        SimpleNamespace(models=SimpleNamespace(generate_content=slow_503)),
        "mock",
        one_row_manifest,
        retry_policy=capture_phase2b.RetryPolicy.retry_503(
            backoff_ms=1_000, request_timeout_ms=60_000, case_timeout_ms=90_000
        ),
        clock=clock_a,
        sleep_fn=clock_a.sleep,
    )
    assert calls_a == 1
    assert clock_a.sleeps == []
    assert doc_a["rows"][0]["attempt_count"] == 1
    assert doc_a["rows"][0]["retry_skipped_reason"] == "case_timeout_exceeded"

    # Case B: Attempt 1 takes 50s -> after 1s backoff, attempt 2 gets timeout capped to 39s without mutating manifest.
    clock_b = FakeClock()
    seen_configs = []

    def medium_503_then_ok(*, model, contents, config):
        seen_configs.append(config)
        if len(seen_configs) == 1:
            clock_b.advance_ms(50_000.0)
            raise errors.ServerError(503, {"error": {"code": 503, "message": "Transient 503"}})
        clock_b.advance_ms(1_000.0)
        return SimpleNamespace(text=_golden_raw(by_id["up01"]), model_version="mock", usage_metadata=None)

    doc_b = capture_phase2b.capture(
        SimpleNamespace(models=SimpleNamespace(generate_content=medium_503_then_ok)),
        "mock",
        one_row_manifest,
        retry_policy=capture_phase2b.RetryPolicy.retry_503(
            backoff_ms=1_000, request_timeout_ms=60_000, case_timeout_ms=90_000
        ),
        clock=clock_b,
        sleep_fn=clock_b.sleep,
    )
    assert doc_b["rows"][0]["provider_error"] is False
    assert seen_configs[0]["http_options"].timeout == 60_000
    assert seen_configs[0]["http_options"].retry_options.attempts == 1
    assert seen_configs[1]["http_options"].timeout == 39_000
    assert seen_configs[1]["http_options"].retry_options.attempts == 1
    assert one_row_manifest["rows"][0]["config"] == original_config


def test_missing_and_partial_token_usage_reported_as_missing_not_zero():
    # All missing usage (even on successful calls).
    all_missing_doc = {
        "suite_sha256": "abc",
        "model": "mock-model",
        "rows": [
            {"id": "c1", "raw": "{}", "provider_error": False, "usage": None, "latency_ms": 100.0},
            {"id": "c2", "raw": "{}", "provider_error": False, "usage": {}, "latency_ms": 200.0},
        ],
    }
    summary_empty = perf_report.analyze_capture(all_missing_doc)
    usage_empty = summary_empty["token_usage"]["by_case_final"]
    assert usage_empty["present_items"] == 0
    assert usage_empty["missing_items"] == 2
    assert usage_empty["complete"] is False
    for field in perf_report.TOKEN_FIELDS:
        info = usage_empty["fields"][field]
        assert info["present_count"] == 0
        assert info["missing_count"] == 2
        assert info["sum_observed"] is None
        assert info["mean_observed"] is None
    md_empty = perf_report.render_markdown(summary_empty)
    assert "thiếu dữ liệu" in md_empty

    # Partial usage: 1 full, 1 missing candidates/total, 1 None.
    partial_doc = {
        "suite_sha256": "abc",
        "model": "mock-model",
        "rows": [
            {
                "id": "c1",
                "raw": "{}",
                "provider_error": False,
                "usage": {"prompt_token_count": 100, "candidates_token_count": 20, "total_token_count": 120},
                "latency_ms": 100.0,
            },
            {
                "id": "c2",
                "raw": "{}",
                "provider_error": False,
                "usage": {"prompt_token_count": 200},
                "latency_ms": 200.0,
            },
            {"id": "c3", "raw": None, "provider_error": True, "http_code": 503, "usage": None, "latency_ms": 300.0},
        ],
    }
    summary_partial = perf_report.analyze_capture(partial_doc)
    fields = summary_partial["token_usage"]["by_case_final"]["fields"]
    assert fields["prompt_token_count"]["present_count"] == 2
    assert fields["prompt_token_count"]["missing_count"] == 1
    assert fields["prompt_token_count"]["mean_observed"] == 150.0  # Not diluted to 100 by missing c3.
    assert fields["candidates_token_count"]["present_count"] == 1
    assert fields["candidates_token_count"]["missing_count"] == 2
    assert fields["candidates_token_count"]["mean_observed"] == 20.0
    assert summary_partial["token_usage"]["missing_case_ids"] == ["c2", "c3"]


def test_latency_stats_empty_and_small_samples():
    # Empty list
    empty = perf_report.summarize_latency([])
    assert empty["count"] == 0
    assert empty["min_ms"] is None
    assert empty["p50_ms"] is None
    assert empty["p95_ms"] is None
    assert empty["max_ms"] is None
    assert empty["mean_ms"] is None

    # n = 1
    one = perf_report.summarize_latency([1234.5])
    assert one["count"] == 1
    assert one["min_ms"] == one["p50_ms"] == one["p95_ms"] == one["max_ms"] == one["mean_ms"] == 1234.5
    assert one["small_sample"] is True

    # n = 2 (R-7 linear interpolation: p50=(100+200)/2=150, p95=100+0.95*100=195)
    two = perf_report.summarize_latency([200.0, 100.0])
    assert two["p50_ms"] == 150.0
    assert two["p95_ms"] == 195.0

    # n = 3 (R-7: p50=x[1]=200, p95=pos=1.9 -> 200 + 0.9*(500-200) = 470)
    three = perf_report.summarize_latency([500.0, 100.0, 200.0])
    assert three["p50_ms"] == 200.0
    assert three["p95_ms"] == 470.0

    # Empty capture and all-failed capture must not crash.
    empty_summary = perf_report.analyze_capture({"suite_sha256": "x", "model": "m", "rows": []})
    assert empty_summary["latency"]["successful_attempts"]["count"] == 0
    assert empty_summary["latency"]["all_attempts"]["p50_ms"] is None
    assert empty_summary["errors"]["attempt_error_rate"] is None
    assert "thiếu dữ liệu" in perf_report.render_markdown(empty_summary)

    all_fail_summary = perf_report.analyze_capture({
        "suite_sha256": "x",
        "model": "m",
        "rows": [
            {"id": "a", "raw": None, "provider_error": True, "http_code": 503, "latency_ms": 1000.0, "usage": None},
            {"id": "b", "raw": None, "provider_error": True, "http_code": 503, "latency_ms": 2000.0, "usage": None},
        ],
    })
    assert all_fail_summary["latency"]["successful_attempts"]["count"] == 0
    assert all_fail_summary["latency"]["successful_attempts"]["p50_ms"] is None
    assert all_fail_summary["latency"]["all_attempts"]["count"] == 2
    assert all_fail_summary["latency"]["all_attempts"]["p50_ms"] == 1500.0
    assert all_fail_summary["latency"]["all_attempts"]["p95_ms"] == 1950.0


def test_cost_requires_exact_model_source_and_effective_date():
    doc = {
        "suite_sha256": "x",
        "model": "gemini-3.5-flash-lite",
        "rows": [
            {
                "id": "r1",
                "raw": "{}",
                "provider_error": False,
                "latency_ms": 100.0,
                "usage": {"prompt_token_count": 1000, "candidates_token_count": 500, "total_token_count": 1500},
            },
            {"id": "r2", "raw": None, "provider_error": True, "http_code": 503, "latency_ms": 200.0, "usage": None},
        ],
    }
    assert perf_report.analyze_capture(doc)["cost"]["calculated"] is False

    wrong_model = {
        "model": "gemini-2.5-flash",
        "input_per_1m_usd": 0.3,
        "output_per_1m_usd": 2.5,
        "source": "https://example.com/pricing",
        "effective_date": "2026-01-01",
    }
    res_mismatch = perf_report.analyze_capture(doc, pricing=wrong_model)["cost"]
    assert res_mismatch["calculated"] is False
    assert res_mismatch["status"] == "model_mismatch"

    missing_meta = {
        "model": "gemini-3.5-flash-lite",
        "input_per_1m_usd": 0.1,
        "output_per_1m_usd": 0.4,
        "source": "",
        "effective_date": "2026-12-01",
    }
    res_invalid = perf_report.analyze_capture(doc, pricing=missing_meta)["cost"]
    assert res_invalid["calculated"] is False
    assert res_invalid["status"] == "invalid_pricing"

    valid = {
        "model": "gemini-3.5-flash-lite",
        "input_per_1m_usd": 0.1,
        "output_per_1m_usd": 0.4,
        "source": "https://example.com/pricing",
        "effective_date": "2026-12-01",
    }
    res_ok = perf_report.analyze_capture(doc, pricing=valid)["cost"]
    assert res_ok["calculated"] is True
    assert res_ok["partial_usage"] is True
    assert res_ok["input_usd"] == pytest.approx(0.0001)
    assert res_ok["output_usd"] == pytest.approx(0.0002)
    assert res_ok["estimated_usd"] == pytest.approx(0.0003)


def test_frozen_phase2b_suite_and_manifest_hashes_unchanged(suite_and_manifest):
    cases, _, digest, manifest = suite_and_manifest
    assert len(cases) == 24
    assert len(manifest["rows"]) == 14
    assert digest == "9cc5a5b8b0fd5f2265729ff1493d157a6d3230c47102ec8effeb3cf3ee2a7c87"
    inputs_path = Path("reports/phase2b-inputs.json")
    if inputs_path.exists():
        saved = json.loads(inputs_path.read_bytes())
        assert saved == manifest


# --- P1 regression tests: score bound strictly to matching capture ---


@pytest.fixture(scope="module")
def phase2b_like_bundle(suite_and_manifest):
    """Self-contained Phase 2B-shaped capture + legacy/fresh/demo scores from frozen suite."""
    cases, profiles, digest, manifest = suite_and_manifest
    by_id = {c.id: c for c in cases}

    rows = []
    ok_idx = 0
    for req in manifest["rows"]:
        if req["id"] == "up01":
            rows.append({
                "id": req["id"],
                "input_sha256": req["input_sha256"],
                "raw": None,
                "provider_error": True,
                "http_code": 503,
                "error_type": "ServerError",
                "model_version": None,
                "usage": None,
                "latency_ms": 1520.0,
            })
        else:
            ok_idx += 1
            prompt = 200 + ok_idx
            candidates = 40 + (ok_idx % 3)
            rows.append({
                "id": req["id"],
                "input_sha256": req["input_sha256"],
                "raw": _golden_raw(by_id[req["id"]]),
                "provider_error": False,
                "model_version": "gemini-3.5-flash-lite",
                "usage": {
                    "prompt_token_count": prompt,
                    "candidates_token_count": candidates,
                    "total_token_count": prompt + candidates,
                },
                "latency_ms": 1000.0 + ok_idx * 200.0,
            })

    capture_doc = {
        "suite_sha256": digest,
        "model": "gemini-3.5-flash-lite",
        "rows": rows,
    }
    fresh_score_doc = phase2.score_capture_doc(
        capture_doc, cases=cases, profiles=profiles, suite_hash=digest, manifest=manifest
    )
    legacy_score_doc = {k: v for k, v in fresh_score_doc.items() if k != "capture_sha256"}
    demo_captures = {
        c.id: {
            "raw": json.dumps({
                "verdict": c.allowed[0],
                "evidence": [phase2.TOOLS[k] for k in reversed(c.tools)],
            }),
            "provider_error": False,
        }
        for c in cases
        if c.expects_call
    }
    demo_score_doc = phase2.evaluate(
        cases, profiles, digest, demo_captures, scope="synthetic_demo"
    )
    return {
        "capture_doc": capture_doc,
        "fresh_score_doc": fresh_score_doc,
        "legacy_score_doc": legacy_score_doc,
        "demo_score_doc": demo_score_doc,
    }


def test_p1_rejects_swapped_phase2a_demo_score_against_phase2b_capture(phase2b_like_bundle, tmp_path):
    capture_doc = phase2b_like_bundle["capture_doc"]
    demo_score_doc = phase2b_like_bundle["demo_score_doc"]
    capture_path = tmp_path / "phase2b-capture.json"
    demo_score_path = tmp_path / "phase2a-demo.json"
    capture_path.write_text(json.dumps(capture_doc), encoding="utf-8")
    demo_score_path.write_text(json.dumps(demo_score_doc), encoding="utf-8")

    # Direct reproduction of P1: demo score shares suite_sha256, must be rejected.
    with pytest.raises(ValueError, match="not a capture replay"):
        perf_report.analyze_capture(capture_doc, score_doc=demo_score_doc)

    # CLI must also refuse and not create output files.
    out_md = tmp_path / "should-not-exist.md"
    with pytest.raises(SystemExit) as exc_info:
        perf_report.main([
            "--capture", str(capture_path),
            "--score", str(demo_score_path),
            "--out-md", str(out_md),
        ])
    assert exc_info.value.code != 0
    assert not out_md.exists()

    # Even if demo score is tampered to fake scope and model, it must still be rejected.
    tampered = json.loads(json.dumps(demo_score_doc))
    tampered["scope"] = "imported_capture_replay"
    tampered["model"] = capture_doc["model"]
    with pytest.raises(ValueError, match="contradicts capture provider_error"):
        perf_report.analyze_capture(capture_doc, score_doc=tampered)


def test_p1_rejects_score_from_different_capture_same_suite_and_model(suite_and_manifest):
    cases, profiles, digest, manifest = suite_and_manifest
    by_id = {c.id: c for c in cases}

    def make_capture(fail_up01: bool, latency_offset: float = 0.0):
        rows = []
        for idx, req in enumerate(manifest["rows"]):
            if fail_up01 and req["id"] == "up01":
                rows.append({
                    "id": req["id"],
                    "input_sha256": req["input_sha256"],
                    "raw": None,
                    "provider_error": True,
                    "http_code": 503,
                    "error_type": "ServerError",
                    "model_version": None,
                    "usage": None,
                    "latency_ms": 1500.0 + latency_offset,
                })
            else:
                rows.append({
                    "id": req["id"],
                    "input_sha256": req["input_sha256"],
                    "raw": _golden_raw(by_id[req["id"]]),
                    "provider_error": False,
                    "model_version": "gemini-3.5-flash-lite",
                    "usage": {
                        "prompt_token_count": 200,
                        "candidates_token_count": 40,
                        "total_token_count": 240,
                    },
                    "latency_ms": 500.0 + idx + latency_offset,
                })
        return {
            "suite_sha256": digest,
            "model": "gemini-3.5-flash-lite",
            "rows": rows,
        }

    cap_a = make_capture(fail_up01=True, latency_offset=0.0)
    cap_b = make_capture(fail_up01=False, latency_offset=0.0)
    cap_c = make_capture(fail_up01=False, latency_offset=25.0)  # Different capture, identical verdicts

    score_a = phase2.score_capture_doc(cap_a, cases=cases, profiles=profiles, suite_hash=digest, manifest=manifest)
    score_b = phase2.score_capture_doc(cap_b, cases=cases, profiles=profiles, suite_hash=digest, manifest=manifest)

    # Matching pairs succeed.
    summary_a = perf_report.analyze_capture(cap_a, score_doc=score_a)
    assert summary_a["fallback"]["verification_method"] == "capture_sha256"
    assert summary_a["fallback"]["end_to_end_passed"] == 23
    assert summary_a["fallback"]["model_cases_fallback_count"] == 1

    # Cross-capture score (24/24 applied to 23/24 capture) rejected.
    with pytest.raises(ValueError):
        perf_report.analyze_capture(cap_a, score_doc=score_b)

    # Cross-capture score with identical verdicts but different capture_sha256 rejected.
    with pytest.raises(ValueError, match="capture_sha256"):
        perf_report.analyze_capture(cap_c, score_doc=score_b)

    # Legacy score (missing capture_sha256) from cap_b applied to cap_a rejected.
    legacy_score_b = {k: v for k, v in score_b.items() if k != "capture_sha256"}
    with pytest.raises(ValueError):
        perf_report.analyze_capture(cap_a, score_doc=legacy_score_b)

    # Scope, model, and ID coverage validation after binding.
    wrong_model = {**score_a, "model": "gemini-2.5-flash"}
    with pytest.raises(ValueError, match="Score model"):
        perf_report.analyze_capture(cap_a, score_doc=wrong_model)

    missing_id_rows = [r for r in score_a["rows"] if r["id"] != "scope06"]
    bad_ids = {
        **score_a,
        "rows": missing_id_rows,
        "metrics": {**score_a["metrics"], "cases": len(missing_id_rows), "model_cases": 13},
    }
    with pytest.raises(ValueError, match="case IDs do not match"):
        perf_report.analyze_capture(cap_a, score_doc=bad_ids)


def test_p1_accepts_matching_phase2b_legacy_and_fresh_scores(phase2b_like_bundle):
    capture_doc = phase2b_like_bundle["capture_doc"]
    legacy_score_doc = phase2b_like_bundle["legacy_score_doc"]

    # Legacy score without capture_sha256 is verified via offline replay.
    assert "capture_sha256" not in legacy_score_doc
    summary_legacy = perf_report.analyze_capture(capture_doc, score_doc=legacy_score_doc)
    assert summary_legacy["fallback"]["scorer_verified"] is True
    assert summary_legacy["fallback"]["verification_method"] == "legacy_replay_verified"
    assert summary_legacy["fallback"]["end_to_end_passed"] == 23
    assert summary_legacy["fallback"]["suite_total_cases"] == 24
    assert summary_legacy["fallback"]["model_cases_fallback_count"] == 1
    assert summary_legacy["fallback"]["model_cases_total"] == 14
    assert summary_legacy["latency"]["successful_attempts"]["count"] == 13
    assert summary_legacy["latency"]["successful_attempts"]["p50_ms"] == 2400.0
    assert summary_legacy["latency"]["successful_attempts"]["p95_ms"] == 3480.0
    usage_fields = summary_legacy["token_usage"]["by_case_final"]["fields"]
    assert usage_fields["prompt_token_count"]["sum_observed"] == 2691
    assert usage_fields["candidates_token_count"]["sum_observed"] == 533
    assert usage_fields["total_token_count"]["sum_observed"] == 3224
    assert summary_legacy["token_usage"]["missing_case_ids"] == ["up01"]

    # Freshly scored capture binds via capture_sha256.
    fresh_score = phase2.score_capture_doc(capture_doc)
    assert fresh_score["capture_sha256"] == phase2.capture_sha256(capture_doc)
    summary_fresh = perf_report.analyze_capture(capture_doc, score_doc=fresh_score)
    assert summary_fresh["fallback"]["verification_method"] == "capture_sha256"
    assert summary_fresh["fallback"]["end_to_end_passed"] == 23
    assert summary_fresh["fallback"]["model_cases_fallback_count"] == 1


# --- P2 regression tests: attempt-1 timeout, baseline case-timeout, backoff & wall-clock ---


def test_p2_first_attempt_receives_min_of_request_and_case_timeout_and_retry_accounts_backoff(
    suite_and_manifest,
):
    cases, _, _, manifest = suite_and_manifest
    by_id = {c.id: c for c in cases}
    one_row_manifest = {"suite_sha256": manifest["suite_sha256"], "rows": [manifest["rows"][0]]}
    original_config = dict(one_row_manifest["rows"][0]["config"])

    # Repro: request_timeout_ms=60_000, case_timeout_ms=10_000, backoff_ms=1_000.
    policy = capture_phase2b.RetryPolicy.retry_503(
        backoff_ms=1_000, request_timeout_ms=60_000, case_timeout_ms=10_000
    )
    client_opts = capture_phase2b.build_client_http_options(policy)
    assert client_opts.timeout == 10_000
    assert client_opts.retry_options.attempts == 1

    clock = FakeClock()
    seen_configs = []

    def fail_then_ok(*, model, contents, config):
        seen_configs.append(config)
        if len(seen_configs) == 1:
            clock.advance_ms(3_000.0)
            raise errors.ServerError(503, {"error": {"code": 503, "message": "Overloaded"}})
        clock.advance_ms(500.0)
        return SimpleNamespace(
            text=_golden_raw(by_id["up01"]),
            model_version="gemini-3.5-flash-lite",
            usage_metadata=FakeUsage(200, 40),
        )

    doc = capture_phase2b.capture(
        SimpleNamespace(models=SimpleNamespace(generate_content=fail_then_ok)),
        "gemini-3.5-flash-lite",
        one_row_manifest,
        retry_policy=policy,
        clock=clock,
        sleep_fn=clock.sleep,
    )
    assert len(seen_configs) == 2
    assert seen_configs[0]["http_options"].timeout == 10_000  # Attempt 1 capped to case budget!
    assert seen_configs[0]["http_options"].retry_options.attempts == 1
    assert seen_configs[1]["http_options"].timeout == 6_000  # 10_000 - 3_000 - 1_000 backoff!
    assert seen_configs[1]["http_options"].retry_options.attempts == 1
    assert clock.sleeps == [1.0]
    row = doc["rows"][0]
    assert row["provider_error"] is False
    assert row["attempts"][0]["http_timeout_ms"] == 10_000
    assert row["attempts"][1]["http_timeout_ms"] == 6_000
    assert row["total_latency_ms"] == 4_500.0
    assert one_row_manifest["rows"][0]["config"] == original_config


def test_p2_baseline_applies_positive_case_timeout_and_rejects_nonpositive(
    suite_and_manifest, tmp_path, monkeypatch
):
    _, _, _, manifest = suite_and_manifest
    one_row_manifest = {"suite_sha256": manifest["suite_sha256"], "rows": [manifest["rows"][0]]}
    client_inits = []
    seen_configs = []

    class DummyClient:
        def __init__(self, **kwargs):
            client_inits.append(kwargs)
            self.models = SimpleNamespace(generate_content=self._generate)

        def _generate(self, *, model, contents, config):
            seen_configs.append(config)
            return SimpleNamespace(text="{}", model_version=model, usage_metadata=None)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    monkeypatch.setenv("GEMINI_API_KEY", "offline-test-key")
    out_base = tmp_path / "base-timeout.json"
    with (
        patch("socket.socket.connect", side_effect=AssertionError("Offline only")) as connect,
        patch.object(capture_phase2b.genai, "Client", DummyClient),
        patch.object(phase2, "pilot_manifest", return_value=one_row_manifest),
    ):
        rc = capture_phase2b.main([
            "--model", "gemini-3.5-flash-lite",
            "--request-timeout-ms", "60000",
            "--case-timeout-ms", "10000",
            "--capture", str(out_base),
        ])
        connect.assert_not_called()
    assert rc == 0
    assert client_inits[0]["http_options"].timeout == 10_000
    assert client_inits[0]["http_options"].retry_options.attempts == 1
    assert seen_configs[0]["http_options"].timeout == 10_000
    assert seen_configs[0]["http_options"].retry_options.attempts == 1
    saved = json.loads(out_base.read_bytes())
    assert saved["retry_policy"]["enabled"] is False
    assert saved["retry_policy"]["max_retries"] == 0
    assert saved["retry_policy"]["request_timeout_ms"] == 60_000
    assert saved["retry_policy"]["case_timeout_ms"] == 10_000
    assert saved["retry_policy"]["first_attempt_timeout_ms"] == 10_000

    # Non-positive case timeout must be rejected in baseline mode.
    with pytest.raises(SystemExit) as exc_info:
        capture_phase2b.main([
            "--model", "gemini-3.5-flash-lite",
            "--case-timeout-ms", "0",
            "--capture", str(tmp_path / "bad.json"),
        ])
    assert exc_info.value.code != 0


def test_p2_backoff_budget_oversleep_and_wall_clock_measurement(suite_and_manifest):
    _, _, _, manifest = suite_and_manifest
    one_row_manifest = {"suite_sha256": manifest["suite_sha256"], "rows": [manifest["rows"][0]]}
    policy = capture_phase2b.RetryPolicy.retry_503(
        backoff_ms=1_000, request_timeout_ms=60_000, case_timeout_ms=10_000
    )

    # Case 1: Attempt 1 takes 9_000ms -> 9_000 + 1_000 backoff == 10_000 -> skip BEFORE sleeping.
    clock1 = FakeClock()
    calls1 = 0

    def nine_sec_503(*, model, contents, config):
        nonlocal calls1
        calls1 += 1
        clock1.advance_ms(9_000.0)
        raise errors.ServerError(503, {"error": {"code": 503, "message": "Overloaded"}})

    doc1 = capture_phase2b.capture(
        SimpleNamespace(models=SimpleNamespace(generate_content=nine_sec_503)),
        "gemini-3.5-flash-lite",
        one_row_manifest,
        retry_policy=policy,
        clock=clock1,
        sleep_fn=clock1.sleep,
    )
    assert calls1 == 1
    assert clock1.sleeps == []
    assert doc1["rows"][0]["retry_skipped_reason"] == "case_timeout_exceeded"
    assert doc1["rows"][0]["total_latency_ms"] == 9_000.0

    # Case 2: Attempt 1 takes 8_500ms, sleep oversleeps 1_600ms -> skip BEFORE attempt 2, measure actual wall time.
    clock2 = FakeClock()
    calls2 = 0

    def oversleep(seconds: float) -> None:
        clock2.sleeps.append(seconds)
        clock2.advance_ms(1_600.0)

    def eight_half_sec_503(*, model, contents, config):
        nonlocal calls2
        calls2 += 1
        clock2.advance_ms(8_500.0)
        raise errors.ServerError(503, {"error": {"code": 503, "message": "Overloaded"}})

    doc2 = capture_phase2b.capture(
        SimpleNamespace(models=SimpleNamespace(generate_content=eight_half_sec_503)),
        "gemini-3.5-flash-lite",
        one_row_manifest,
        retry_policy=policy,
        clock=clock2,
        sleep_fn=oversleep,
    )
    assert calls2 == 1
    assert clock2.sleeps == [1.0]
    assert doc2["rows"][0]["retry_skipped_reason"] == "case_timeout_exceeded"
    assert doc2["rows"][0]["total_latency_ms"] == 10_100.0

    # Case 3: Blocked SDK call exceeds HTTP timeout -> actual elapsed wall time recorded faithfully.
    clock3 = FakeClock()
    seen_timeouts = []

    def slow_blocked_call(*, model, contents, config):
        seen_timeouts.append(config["http_options"].timeout)
        clock3.advance_ms(12_500.0)
        raise errors.ServerError(503, {"error": {"code": 503, "message": "Late 503"}})

    doc3 = capture_phase2b.capture(
        SimpleNamespace(models=SimpleNamespace(generate_content=slow_blocked_call)),
        "gemini-3.5-flash-lite",
        one_row_manifest,
        retry_policy=policy,
        clock=clock3,
        sleep_fn=clock3.sleep,
    )
    assert seen_timeouts == [10_000]
    assert doc3["rows"][0]["attempts"][0]["http_timeout_ms"] == 10_000
    assert doc3["rows"][0]["attempts"][0]["latency_ms"] == 12_500.0
    assert doc3["rows"][0]["total_latency_ms"] == 12_500.0
    assert doc3["rows"][0]["retry_skipped_reason"] == "case_timeout_exceeded"


# --- P2 regression tests: billable tokens (thinking, cached input, dates, missing usage) ---


SAMPLE_35_FLASH_LITE_PRICING = {
    "model": "gemini-3.5-flash-lite",
    "input_per_1m_usd": 0.30,
    "cached_input_per_1m_usd": 0.03,
    "output_per_1m_usd": 2.50,
    "source": "https://ai.google.dev/gemini-api/docs/pricing#gemini-3.5-flash-lite",
    "effective_date": "2026-12-27",
}


def test_p2_cost_includes_thinking_tokens_and_separates_cached_input_without_double_counting():
    doc = {
        "suite_sha256": "x",
        "model": "gemini-3.5-flash-lite",
        "rows": [
            {
                "id": "r1",
                "raw": "{}",
                "provider_error": False,
                "latency_ms": 120.0,
                "usage": {
                    "prompt_token_count": 1000,
                    "cached_content_token_count": 400,
                    "candidates_token_count": 200,
                    "thoughts_token_count": 300,
                    "total_token_count": 1500,
                },
            }
        ],
    }
    summary = perf_report.analyze_capture(doc, pricing=SAMPLE_35_FLASH_LITE_PRICING)
    cost = summary["cost"]
    assert cost["calculated"] is True
    assert cost["complete"] is True
    assert cost["status"] == "complete"
    assert cost["tokens"]["prompt_tokens_total"] == 1000
    assert cost["tokens"]["uncached_input_tokens"] == 600  # 1000 - 400, never double-counted
    assert cost["tokens"]["cached_input_tokens"] == 400
    assert cost["tokens"]["candidates_output_tokens"] == 200
    assert cost["tokens"]["thoughts_output_tokens"] == 300
    assert cost["tokens"]["billable_output_tokens"] == 500
    # 600 * 0.30/1M = 0.00018, 400 * 0.03/1M = 0.000012 -> input = 0.000192
    assert cost["uncached_input_usd"] == pytest.approx(0.00018)
    assert cost["cached_input_usd"] == pytest.approx(0.000012)
    assert cost["input_usd"] == pytest.approx(0.000192)
    # 200 * 2.50/1M = 0.0005, 300 * 2.50/1M = 0.00075 -> output = 0.00125
    assert cost["candidates_output_usd"] == pytest.approx(0.0005)
    assert cost["thoughts_output_usd"] == pytest.approx(0.00075)
    assert cost["output_usd"] == pytest.approx(0.00125)
    assert cost["estimated_usd"] == pytest.approx(0.001442)

    # Missing cached_input_per_1m_usd when cached tokens are observed -> not calculated, not complete!
    no_cache_rate = {k: v for k, v in SAMPLE_35_FLASH_LITE_PRICING.items() if k != "cached_input_per_1m_usd"}
    res_missing_rate = perf_report.analyze_capture(doc, pricing=no_cache_rate)["cost"]
    assert res_missing_rate["calculated"] is False
    assert res_missing_rate["complete"] is False
    assert res_missing_rate["status"] == "missing_rate"
    assert res_missing_rate["missing_rate_fields"] == ["cached_input_per_1m_usd"]
    assert res_missing_rate["estimated_usd"] is None

    # Explicit thoughts_per_1m_usd override or output_includes_thoughts=False without rate.
    no_thoughts_rate = {**SAMPLE_35_FLASH_LITE_PRICING, "output_includes_thoughts": False}
    res_missing_thoughts = perf_report.analyze_capture(doc, pricing=no_thoughts_rate)["cost"]
    assert res_missing_thoughts["calculated"] is False
    assert res_missing_thoughts["complete"] is False
    assert res_missing_thoughts["status"] == "missing_rate"
    assert res_missing_thoughts["missing_rate_fields"] == ["thoughts_per_1m_usd"]


@pytest.mark.parametrize(
    "bad_date",
    ["2026-02-30", "2026-13-01", "2026-1-5", "27/12/2026", "2026-12-27T00:00:00Z", "TBD", "", 20261227],
)
def test_p2_cost_rejects_malformed_or_invalid_effective_date(bad_date):
    doc = {
        "suite_sha256": "x",
        "model": "gemini-3.5-flash-lite",
        "rows": [
            {
                "id": "r1",
                "raw": "{}",
                "provider_error": False,
                "latency_ms": 100.0,
                "usage": {"prompt_token_count": 100, "candidates_token_count": 20, "total_token_count": 120},
            }
        ],
    }
    bad_pricing = {**SAMPLE_35_FLASH_LITE_PRICING, "effective_date": bad_date}
    cost = perf_report.analyze_capture(doc, pricing=bad_pricing)["cost"]
    assert cost["calculated"] is False
    assert cost["complete"] is False
    assert cost["status"] == "invalid_pricing"
    assert cost["estimated_usd"] is None


def test_p2_cost_never_marks_complete_when_usage_or_token_breakdown_incomplete(phase2b_like_bundle):
    # Case A: Partial usage (1 ok, 1 missing due to 503) -> partial_usage, complete=False.
    partial_doc = {
        "suite_sha256": "x",
        "model": "gemini-3.5-flash-lite",
        "rows": [
            {
                "id": "r1",
                "raw": "{}",
                "provider_error": False,
                "latency_ms": 100.0,
                "usage": {"prompt_token_count": 1000, "candidates_token_count": 200, "total_token_count": 1200},
            },
            {
                "id": "r2",
                "raw": None,
                "provider_error": True,
                "http_code": 503,
                "latency_ms": 200.0,
                "usage": None,
            },
        ],
    }
    cost_partial = perf_report.analyze_capture(partial_doc, pricing=SAMPLE_35_FLASH_LITE_PRICING)["cost"]
    assert cost_partial["calculated"] is True
    assert cost_partial["complete"] is False
    assert cost_partial["status"] == "partial_usage"
    assert cost_partial["priced_attempts"] == 1
    assert cost_partial["missing_usage_attempts"] == 1
    assert "1/2" in cost_partial["priced_scope"]

    # Case B: All missing usage -> not calculated, complete=False.
    missing_doc = {
        "suite_sha256": "x",
        "model": "gemini-3.5-flash-lite",
        "rows": [
            {"id": "r1", "raw": "{}", "provider_error": False, "latency_ms": 100.0, "usage": None},
            {"id": "r2", "raw": "{}", "provider_error": False, "latency_ms": 100.0, "usage": {"prompt_token_count": 50}},
        ],
    }
    cost_missing = perf_report.analyze_capture(missing_doc, pricing=SAMPLE_35_FLASH_LITE_PRICING)["cost"]
    assert cost_missing["calculated"] is False
    assert cost_missing["complete"] is False
    assert cost_missing["status"] == "missing_usage"

    # Case C: Unaccounted tokens in total_token_count (e.g., stripped thoughts) -> NEVER complete.
    unaccounted_doc = {
        "suite_sha256": "x",
        "model": "gemini-3.5-flash-lite",
        "rows": [
            {
                "id": "r1",
                "raw": "{}",
                "provider_error": False,
                "latency_ms": 100.0,
                "usage": {
                    "prompt_token_count": 100,
                    "candidates_token_count": 40,
                    "total_token_count": 240,  # 100 unaccounted tokens!
                },
            }
        ],
    }
    cost_unaccounted = perf_report.analyze_capture(unaccounted_doc, pricing=SAMPLE_35_FLASH_LITE_PRICING)["cost"]
    assert cost_unaccounted["calculated"] is True
    assert cost_unaccounted["complete"] is False
    assert cost_unaccounted["status"] == "partial_unaccounted_tokens"
    assert cost_unaccounted["tokens"]["unaccounted_tokens"] == 100

    # Case D: Inconsistent cached > prompt -> invalid_usage, complete=False.
    bad_cache_doc = {
        "suite_sha256": "x",
        "model": "gemini-3.5-flash-lite",
        "rows": [
            {
                "id": "r1",
                "raw": "{}",
                "provider_error": False,
                "latency_ms": 100.0,
                "usage": {
                    "prompt_token_count": 100,
                    "cached_content_token_count": 200,
                    "candidates_token_count": 40,
                    "total_token_count": 140,
                },
            }
        ],
    }
    cost_bad_cache = perf_report.analyze_capture(bad_cache_doc, pricing=SAMPLE_35_FLASH_LITE_PRICING)["cost"]
    assert cost_bad_cache["calculated"] is False
    assert cost_bad_cache["complete"] is False
    assert cost_bad_cache["status"] == "invalid_usage"

    # Case E: Phase 2B-shaped 14-case capture (13 ok, 1 HTTP 503 missing usage) -> partial_usage (13/14), NOT complete.
    capture_14 = phase2b_like_bundle["capture_doc"]
    cost_14 = perf_report.analyze_capture(capture_14, pricing=SAMPLE_35_FLASH_LITE_PRICING)["cost"]
    assert cost_14["calculated"] is True
    assert cost_14["complete"] is False
    assert cost_14["status"] == "partial_usage"
    assert cost_14["priced_attempts"] == 13
    assert cost_14["missing_usage_attempts"] == 1
    assert cost_14["missing_total_token_attempts"] == 0
    assert cost_14["tokens"]["uncached_input_tokens"] == 2691
    assert cost_14["tokens"]["candidates_output_tokens"] == 533
    assert cost_14["input_usd"] == pytest.approx(0.0008073)
    assert cost_14["output_usd"] == pytest.approx(0.0013325)
    assert cost_14["estimated_usd"] == pytest.approx(0.0021398)


def test_p2_cost_not_complete_when_total_token_count_missing_single_and_multi_attempt():
    # Case 1: Single attempt with prompt=100, candidates=20, missing total_token_count.
    # Usage is partial -> cost MUST NOT be marked complete even though observed tokens are estimated.
    missing_total_single = {
        "suite_sha256": "x",
        "model": "gemini-3.5-flash-lite",
        "rows": [
            {
                "id": "r1",
                "raw": "{}",
                "provider_error": False,
                "latency_ms": 100.0,
                "usage": {
                    "prompt_token_count": 100,
                    "candidates_token_count": 20,
                },
            }
        ],
    }
    summary_single = perf_report.analyze_capture(
        missing_total_single, pricing=SAMPLE_35_FLASH_LITE_PRICING
    )
    assert summary_single["per_case"][0]["usage_status"] == "partial"
    assert summary_single["token_usage"]["by_case_final"]["complete"] is False
    assert summary_single["token_usage"]["by_all_attempts"]["complete"] is False
    cost_single = summary_single["cost"]
    assert cost_single["calculated"] is True
    assert cost_single["complete"] is False
    assert cost_single["partial_usage"] is True
    assert cost_single["status"] == "partial_usage"
    assert cost_single["priced_attempts"] == 1
    assert cost_single["missing_usage_attempts"] == 0
    assert cost_single["invalid_usage_attempts"] == 0
    assert cost_single["missing_total_token_attempts"] == 1
    assert cost_single["input_usd"] == pytest.approx(0.00003)
    assert cost_single["output_usd"] == pytest.approx(0.00005)
    assert cost_single["estimated_usd"] == pytest.approx(0.00008)
    assert "total_token_count" in cost_single["priced_scope"]
    md_single = perf_report.render_markdown(summary_single)
    assert "complete=False" in md_single
    assert "total_token_count" in md_single

    # Case 2: Multi-attempt capture where one attempt lacks total_token_count
    # (preserving thinking token billing and cached input deduplication).
    multi_attempt_partial_total = {
        "suite_sha256": "x",
        "model": "gemini-3.5-flash-lite",
        "rows": [
            {
                "id": "r1",
                "raw": "{}",
                "provider_error": False,
                "latency_ms": 250.0,
                "usage": {
                    "prompt_token_count": 500,
                    "cached_content_token_count": 100,
                    "candidates_token_count": 100,
                    "thoughts_token_count": 50,
                },
                "attempts": [
                    {
                        "attempt": 1,
                        "provider_error": False,
                        "latency_ms": 120.0,
                        "usage": {
                            "prompt_token_count": 1000,
                            "cached_content_token_count": 400,
                            "candidates_token_count": 200,
                            "thoughts_token_count": 300,
                            "total_token_count": 1500,
                        },
                    },
                    {
                        "attempt": 2,
                        "provider_error": False,
                        "latency_ms": 130.0,
                        "usage": {
                            "prompt_token_count": 500,
                            "cached_content_token_count": 100,
                            "candidates_token_count": 100,
                            "thoughts_token_count": 50,
                        },
                    },
                ],
            }
        ],
    }
    summary_multi = perf_report.analyze_capture(
        multi_attempt_partial_total, pricing=SAMPLE_35_FLASH_LITE_PRICING
    )
    assert summary_multi["token_usage"]["by_all_attempts"]["complete"] is False
    cost_multi = summary_multi["cost"]
    assert cost_multi["calculated"] is True
    assert cost_multi["complete"] is False
    assert cost_multi["partial_usage"] is True
    assert cost_multi["status"] == "partial_usage"
    assert cost_multi["priced_attempts"] == 2
    assert cost_multi["missing_total_token_attempts"] == 1
    assert cost_multi["tokens"]["prompt_tokens_total"] == 1500
    assert cost_multi["tokens"]["cached_input_tokens"] == 500
    assert cost_multi["tokens"]["uncached_input_tokens"] == 1000
    assert cost_multi["tokens"]["candidates_output_tokens"] == 300
    assert cost_multi["tokens"]["thoughts_output_tokens"] == 350
    assert cost_multi["tokens"]["billable_output_tokens"] == 650
    # 1000 * 0.30/1M = 0.0003; 500 * 0.03/1M = 0.000015; 300 * 2.50/1M = 0.00075; 350 * 2.50/1M = 0.000875
    assert cost_multi["uncached_input_usd"] == pytest.approx(0.0003)
    assert cost_multi["cached_input_usd"] == pytest.approx(0.000015)
    assert cost_multi["candidates_output_usd"] == pytest.approx(0.00075)
    assert cost_multi["thoughts_output_usd"] == pytest.approx(0.000875)
    assert cost_multi["estimated_usd"] == pytest.approx(0.00194)
    assert "2/2" in cost_multi["priced_scope"]
    assert "total_token_count" in cost_multi["priced_scope"]

    # Case 3: Same multi-attempt capture with complete total_token_count on every attempt -> complete=True.
    multi_attempt_complete = json.loads(json.dumps(multi_attempt_partial_total))
    multi_attempt_complete["rows"][0]["usage"]["total_token_count"] = 650
    multi_attempt_complete["rows"][0]["attempts"][1]["usage"]["total_token_count"] = 650
    summary_complete = perf_report.analyze_capture(
        multi_attempt_complete, pricing=SAMPLE_35_FLASH_LITE_PRICING
    )
    assert summary_complete["token_usage"]["by_all_attempts"]["complete"] is True
    cost_complete = summary_complete["cost"]
    assert cost_complete["calculated"] is True
    assert cost_complete["complete"] is True
    assert cost_complete["partial_usage"] is False
    assert cost_complete["status"] == "complete"
    assert cost_complete["priced_attempts"] == 2
    assert cost_complete["missing_total_token_attempts"] == 0
    assert cost_complete["unaccounted_token_attempts"] == 0
    assert cost_complete["estimated_usd"] == pytest.approx(0.00194)
