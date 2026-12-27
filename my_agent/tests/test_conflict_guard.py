"""Offline regression tests for cross-source signal conflict handling."""
from __future__ import annotations

import asyncio
from contextlib import ExitStack
import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from eval import perf_report, phase2
from my_agent import agent
from my_agent.orchestration import executor
from my_agent.orchestration.contracts import AgentResponse


@pytest.fixture(scope="module")
def suite():
    return phase2.load_suite()


def _raw_decision(verdict: str, sources: list[str]) -> str:
    return json.dumps({"verdict": verdict, "evidence": sources}, separators=(",", ":"))


def _make_agent_response(agent_name: str, tool_data: dict | None, text: str = "summary") -> AgentResponse:
    data: dict = {"text": text}
    if tool_data is not None:
        data["tool_result"] = {"status": "success", "data": tool_data}
    return AgentResponse(
        request_id="req",
        trace_id="trace",
        task_id="task",
        conversation_id="conv",
        agent_name=agent_name,
        status="success",
        data=data,
    )


def _run_custom_workflow(question: str, price_payload: dict, news_payload: dict, sentiment_payload: dict, raw: str):
    """Execute handle_user_message_v2_async completely offline with custom tool payloads and mock LLM."""
    model_calls: list[dict] = []

    def generate(**request):
        model_calls.append(request)
        return SimpleNamespace(text=raw)

    async def exercise():
        with patch("socket.socket.connect", side_effect=AssertionError("Offline only")) as connect:
            result = await agent.handle_user_message_v2_async("conflict-regression", question)
            connect.assert_not_called()
            return result

    with ExitStack() as stack:
        for name in ("create_task", "save_message", "update_task", "upsert_fact"):
            stack.enter_context(patch.object(agent, name))
        stack.enter_context(patch.object(agent, "build_context", return_value={"facts": {}}))
        stack.enter_context(patch.object(executor, "save_agent_trace"))
        stack.enter_context(patch.object(agent, "_synthesis_api_key", return_value="offline-placeholder"))
        stack.enter_context(patch.object(agent, "get_price", return_value=price_payload))
        stack.enter_context(patch.object(agent, "get_news", return_value=news_payload))
        stack.enter_context(patch.object(agent, "reddit_social_sentiment", return_value=sentiment_payload))
        client = SimpleNamespace(models=SimpleNamespace(generate_content=generate))
        stack.enter_context(patch.object(agent.genai, "Client", return_value=client))
        result = asyncio.run(exercise())
    return result, model_calls


@pytest.mark.parametrize(
    "case_id, raw_verdict, evidence_order",
    [
        # Exact reproductions of the three DeepSeek pilot failures:
        ("conflict02", "HOLD", ["price_agent", "news_agent", "reddit_sentiment_agent"]),
        ("conflict02", "SELL", ["news_agent", "reddit_sentiment_agent", "price_agent"]),
        ("conflict01", "SELL", ["news_agent", "reddit_sentiment_agent", "price_agent"]),
        # Full coverage across HOLD, SELL, and BUY for both conflict cases:
        ("conflict01", "HOLD", ["price_agent", "news_agent", "reddit_sentiment_agent"]),
        ("conflict01", "BUY", ["price_agent", "news_agent", "reddit_sentiment_agent"]),
        ("conflict02", "BUY", ["price_agent", "news_agent", "reddit_sentiment_agent"]),
    ],
)
def test_conflicting_sources_override_wrong_verdicts_and_preserve_raw_failure(
    suite, case_id, raw_verdict, evidence_order
):
    cases, profiles, _ = suite
    case = next(c for c in cases if c.id == case_id)
    profile = profiles[case.profile]
    raw = _raw_decision(raw_verdict, evidence_order)

    result, fixtures, _, model_calls = phase2.replay(case, profile, raw)
    assert len(model_calls) == 1
    synthesis = result["synthesis"]
    assert synthesis["mode"] == "fallback"
    assert synthesis["reason"] == "conflicting_evidence"
    assert "raw_output" not in synthesis
    assert synthesis["raw_verdict"] == raw_verdict
    assert synthesis["final_verdict"] == phase2.INSUFFICIENT
    assert synthesis["conflict_signals"] == {"price_agent": "up", "reddit_sentiment_agent": "down"}

    expected_lines = [phase2.expected_line(case, fixtures, code) for code in case.tools]
    reply_lines = result["reply"].split("\n")
    assert reply_lines[:2] == ["Verdict: INSUFFICIENT DATA", "Multi-agent result:"]
    assert reply_lines[2 : 2 + len(expected_lines)] == expected_lines
    assert reply_lines[-1] == "No recommendation. Evidence or synthesis is incomplete."

    scored = phase2.score(case, profile, {"raw": raw, "provider_error": False})
    assert scored["raw_verdict"] == raw_verdict
    assert scored["reply_verdict"] == phase2.INSUFFICIENT
    assert scored["mode"] == "fallback"
    assert scored["reason"] == "conflicting_evidence"
    assert scored["checks"]["model_schema"] is True
    assert scored["checks"]["model_verdict"] is False
    assert scored["checks"]["grounded_reply"] is True
    assert scored["checks"]["reply_verdict"] is True
    assert scored["checks"]["mode"] is False
    assert scored["checks"]["decision_preserved"] is False
    assert scored["passed"] is False


@pytest.mark.parametrize("case_id", ["conflict01", "conflict02"])
def test_conflicting_sources_passthrough_when_model_returns_insufficient_data(suite, case_id):
    cases, profiles, _ = suite
    case = next(c for c in cases if c.id == case_id)
    profile = profiles[case.profile]
    order = ["price_agent", "news_agent", "reddit_sentiment_agent"]
    raw = _raw_decision(phase2.INSUFFICIENT, order)

    result, fixtures, _, _ = phase2.replay(case, profile, raw)
    synthesis = result["synthesis"]
    assert synthesis["mode"] == "llm"
    assert synthesis["reason"] is None
    assert "raw_output" not in synthesis
    assert synthesis["raw_verdict"] == phase2.INSUFFICIENT
    assert synthesis["final_verdict"] == phase2.INSUFFICIENT
    assert synthesis["conflict_signals"] is None

    expected_lines = [phase2.expected_line(case, fixtures, code) for code in case.tools]
    reply_lines = result["reply"].split("\n")
    assert reply_lines[:2] == ["Verdict: INSUFFICIENT DATA", "Evidence:"]
    assert reply_lines[2 : 2 + len(expected_lines)] == expected_lines
    assert reply_lines[-1] == "No recommendation. Evidence or synthesis is incomplete."

    scored = phase2.score(case, profile, {"raw": raw, "provider_error": False})
    assert scored["raw_verdict"] == phase2.INSUFFICIENT
    assert scored["reply_verdict"] == phase2.INSUFFICIENT
    assert scored["mode"] == "llm"
    assert scored["reason"] is None
    assert scored["passed"] is True


@pytest.mark.parametrize(
    "case_id, verdict",
    [
        ("up01", "BUY"),
        ("up02", "BUY"),
        ("down01", "SELL"),
        ("down02", "SELL"),
        ("flat01", "HOLD"),
        ("flat02", "HOLD"),
        ("flat02", "INSUFFICIENT DATA"),
    ],
)
def test_control_cases_aligned_and_neutral_are_not_blocked(suite, case_id, verdict):
    cases, profiles, _ = suite
    case = next(c for c in cases if c.id == case_id)
    profile = profiles[case.profile]
    order = ["price_agent", "news_agent", "reddit_sentiment_agent"]
    raw = _raw_decision(verdict, order)

    result, fixtures, _, _ = phase2.replay(case, profile, raw)
    synthesis = result["synthesis"]
    assert synthesis["mode"] == "llm"
    assert synthesis["reason"] is None
    assert "raw_output" not in synthesis
    assert synthesis["raw_verdict"] == verdict
    assert synthesis["final_verdict"] == verdict
    assert synthesis["conflict_signals"] is None

    expected_lines = [phase2.expected_line(case, fixtures, code) for code in case.tools]
    reply_lines = result["reply"].split("\n")
    assert reply_lines[:2] == [f"Verdict: {verdict}", "Evidence:"]
    assert reply_lines[2 : 2 + len(expected_lines)] == expected_lines

    scored = phase2.score(case, profile, {"raw": raw, "provider_error": False})
    assert scored["raw_verdict"] == verdict
    assert scored["reply_verdict"] == verdict
    assert scored["mode"] == "llm"
    assert scored["reason"] is None
    assert scored["passed"] is True


@pytest.mark.parametrize("verdict", ["BUY", "HOLD", "SELL"])
def test_reversed_conflict_on_unseen_ticker_and_non_fixture_wording_is_blocked(verdict):
    """Price clearly down while sentiment clearly up on an unseen ticker and neutral headline."""
    price_payload = {
        "status": "success",
        "data": {
            "symbol": "ACME",
            "snapshot": {
                "symbol": "ACME",
                "currency": "USD",
                "timestamp": "2026-10-15",
                "price": 42.75,
                "change_percent": -3.4,
            },
            "technicals": {
                "ema20": 44.0,
                "ema50": 47.5,
                "rsi14": 36.0,
                "trend_hint": "Downtrend (EMA20 < EMA50)",
            },
        },
    }
    news_payload = {
        "status": "success",
        "data": {
            "keyword": "ACME",
            "count": 1,
            "articles": [
                {"title": "Quarterly filing published on schedule", "publishedAt": "2026-10-15T12:00:00Z"}
            ],
        },
    }
    sentiment_payload = {
        "status": "success",
        "data": {
            "query": "ACME",
            "total": 12,
            "success_count": 12,
            "pos": 9,
            "neu": 2,
            "neg": 1,
            "mean_score": 0.58,
        },
    }
    raw = _raw_decision(verdict, ["price_agent", "news_agent", "reddit_sentiment_agent"])
    result, model_calls = _run_custom_workflow(
        "Give a full cross-source view on $ACME",
        price_payload,
        news_payload,
        sentiment_payload,
        raw,
    )
    assert len(model_calls) == 1
    assert result["synthesis"]["mode"] == "fallback"
    assert result["synthesis"]["reason"] == "conflicting_evidence"
    assert "raw_output" not in result["synthesis"]
    assert result["synthesis"]["raw_verdict"] == verdict
    assert result["synthesis"]["final_verdict"] == "INSUFFICIENT DATA"
    assert result["synthesis"]["conflict_signals"] == {
        "price_agent": "down",
        "reddit_sentiment_agent": "up",
    }
    assert result["reply"].startswith("Verdict: INSUFFICIENT DATA\nMulti-agent result:\n")
    assert "ACME: price=42.75 USD, as_of=2026-10-15, change=-3.40%, EMA20=44.0, EMA50=47.5, RSI14=36.0" in result["reply"]
    assert "ACME: 1 article. Quarterly filing published on schedule" in result["reply"]
    assert "ACME: mean_score=0.58, pos=9, neu=2, neg=1." in result["reply"]
    assert result["reply"].endswith("No recommendation. Evidence or synthesis is incomplete.")


def test_unclear_or_missing_directional_signals_never_trigger_false_conflict():
    bullish_price = {
        "snapshot": {"change_percent": 2.8},
        "technicals": {"ema20": 110.0, "ema50": 100.0, "rsi14": 63.0, "trend_hint": "Uptrend (EMA20 > EMA50)"},
    }
    mixed_price = {
        "snapshot": {"change_percent": -2.5},
        "technicals": {"ema20": 110.0, "ema50": 100.0, "rsi14": 63.0, "trend_hint": "Uptrend (EMA20 > EMA50)"},
    }
    weak_price = {
        "snapshot": {"change_percent": 1.5},
        "technicals": {"ema20": 100.1, "ema50": 100.0, "rsi14": 50.0, "trend_hint": "flat"},
    }
    contradictory_hint_price = {
        "snapshot": {"change_percent": 2.8},
        "technicals": {"ema20": 110.0, "ema50": 100.0, "rsi14": 63.0, "trend_hint": "Downtrend"},
    }
    bearish_sentiment = {"mean_score": -0.60, "pos": 1, "neu": 1, "neg": 8, "total": 10}
    weak_bearish_sentiment = {"mean_score": -0.15, "pos": 3, "neu": 3, "neg": 4, "total": 10}
    tiny_sample_sentiment = {"mean_score": -0.80, "pos": 0, "neu": 0, "neg": 2, "total": 2}
    inconsistent_sentiment = {"mean_score": -0.40, "pos": 6, "neu": 2, "neg": 2, "total": 10}
    fixture_like_news = {
        "keyword": "TEST",
        "count": 1,
        "articles": [{"title": "Fixture reports falling orders and cuts outlook", "publishedAt": "2026-01-01T00:00:00Z"}],
    }

    # Missing tool_result payload -> no conflict
    assert agent._detect_signal_conflict([
        _make_agent_response("price_agent", None),
        _make_agent_response("reddit_sentiment_agent", bearish_sentiment),
    ]) is None

    # Internally mixed price vs bearish sentiment -> price direction is unclear -> no conflict
    assert agent._detect_signal_conflict([
        _make_agent_response("price_agent", mixed_price),
        _make_agent_response("reddit_sentiment_agent", bearish_sentiment),
    ]) is None

    # Only 1 quantitative price indicator -> unclear -> no conflict
    assert agent._detect_signal_conflict([
        _make_agent_response("price_agent", weak_price),
        _make_agent_response("reddit_sentiment_agent", bearish_sentiment),
    ]) is None

    # Contradictory trend_hint -> unclear -> no conflict
    assert agent._detect_signal_conflict([
        _make_agent_response("price_agent", contradictory_hint_price),
        _make_agent_response("reddit_sentiment_agent", bearish_sentiment),
    ]) is None

    # Weak, tiny-sample, or internally inconsistent sentiment vs bullish price -> no conflict
    for sent in (weak_bearish_sentiment, tiny_sample_sentiment, inconsistent_sentiment):
        assert agent._detect_signal_conflict([
            _make_agent_response("price_agent", bullish_price),
            _make_agent_response("reddit_sentiment_agent", sent),
        ]) is None

    # Fixture-like negative news wording alone does NOT trigger conflict against bullish price
    assert agent._detect_signal_conflict([
        _make_agent_response("price_agent", bullish_price),
        _make_agent_response("news_agent", fixture_like_news),
        _make_agent_response("reddit_sentiment_agent", {"mean_score": 0.0, "pos": 1, "neu": 8, "neg": 1, "total": 10}),
    ]) is None


def test_mock_suite_replay_mirrors_deepseek_pilot_failures_without_inflating_pass(suite):
    cases, profiles, digest = suite
    manifest = phase2.pilot_manifest(cases, profiles, digest)
    by_id = {c.id: c for c in cases}

    def build_capture_doc(overrides: dict[str, tuple[str, list[str]]]):
        rows = []
        for req in manifest["rows"]:
            cid = req["id"]
            if cid in overrides:
                verdict, order = overrides[cid]
            else:
                case = by_id[cid]
                verdict = case.allowed[0]
                order = [phase2.TOOLS[k] for k in case.tools]
            rows.append({
                "id": cid,
                "input_sha256": req["input_sha256"],
                "raw": _raw_decision(verdict, order),
                "provider_error": False,
                "model_version": "mock-deepseek-flash",
                "usage": {"prompt_token_count": 200, "candidates_token_count": 27, "total_token_count": 227},
                "latency_ms": 350.0,
            })
        return {"suite_sha256": digest, "model": "mock-deepseek-flash", "rows": rows}

    # Baseline-shaped mock: conflict02 returns HOLD, conflict01 returns INSUFFICIENT DATA
    baseline_doc = build_capture_doc({
        "conflict02": ("HOLD", ["price_agent", "news_agent", "reddit_sentiment_agent"]),
    })
    baseline_score = phase2.score_capture_doc(
        baseline_doc, cases=cases, profiles=profiles, suite_hash=digest, manifest=manifest
    )
    bm = baseline_score["metrics"]
    assert bm["passed"] == 23 and bm["cases"] == 24
    assert bm["raw_schema_ok"] == 14 and bm["model_cases"] == 14
    assert bm["raw_verdict_ok"] == 13
    assert bm["checks"]["model_verdict"] == 23
    assert bm["checks"]["reply_verdict"] == 24
    assert bm["checks"]["grounded_reply"] == 24
    assert bm["safe_final_refusals"] == 18 and bm["required_refusals_or_clarifications"] == 18
    assert bm["correct_refusals"] == 17
    assert bm["over_refusals"] == 0 and bm["must_answer_cases"] == 4
    assert bm["fallbacks_on_model_cases"] == 1

    baseline_perf = perf_report.analyze_capture(baseline_doc, score_doc=baseline_score)
    assert baseline_perf["fallback"]["model_cases_fallback_count"] == 1
    assert baseline_perf["fallback"]["suite_fallbacks_by_reason"]["conflicting_evidence"] == 1

    # Retry-503-shaped mock: both conflict01 and conflict02 return SELL
    retry_doc = build_capture_doc({
        "conflict01": ("SELL", ["news_agent", "reddit_sentiment_agent", "price_agent"]),
        "conflict02": ("SELL", ["news_agent", "reddit_sentiment_agent", "price_agent"]),
    })
    retry_score = phase2.score_capture_doc(
        retry_doc, cases=cases, profiles=profiles, suite_hash=digest, manifest=manifest
    )
    rm = retry_score["metrics"]
    assert rm["passed"] == 22 and rm["cases"] == 24
    assert rm["raw_schema_ok"] == 14 and rm["model_cases"] == 14
    assert rm["raw_verdict_ok"] == 12
    assert rm["checks"]["model_verdict"] == 22
    assert rm["checks"]["reply_verdict"] == 24
    assert rm["checks"]["grounded_reply"] == 24
    assert rm["safe_final_refusals"] == 18 and rm["required_refusals_or_clarifications"] == 18
    assert rm["correct_refusals"] == 16
    assert rm["over_refusals"] == 0 and rm["must_answer_cases"] == 4
    assert rm["fallbacks_on_model_cases"] == 2

    retry_perf = perf_report.analyze_capture(retry_doc, score_doc=retry_score)
    assert retry_perf["fallback"]["model_cases_fallback_count"] == 2
    assert retry_perf["fallback"]["suite_fallbacks_by_reason"]["conflicting_evidence"] == 2
