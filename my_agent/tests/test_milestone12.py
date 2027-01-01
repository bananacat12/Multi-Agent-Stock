from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
import json
import logging
from threading import Event
import time

import pandas as pd
import pytest

from my_agent import agent
from my_agent.news import tool as news_tool
from my_agent.observability.tracing import JsonFormatter
from my_agent.orchestration.contracts import AgentRequest
from my_agent.orchestration.executor import AgentExecutor, CircuitBreaker
from my_agent.orchestration.resilience import (
    ResilientCache,
    get_last_telemetry,
    make_cache_key,
    provider_breaker,
    sanitize_telemetry,
)
from my_agent.price import tool as price_tool
from my_agent.sentiment import tool as sentiment_tool


class _FakeResponse:
    status_code = 200

    def __init__(self, payload):
        self.payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self.payload


def _av_mock_get(call_counter: dict[str, int]):
    def _mock(url, params=None, **kwargs):
        params = params or {}
        func = params.get("function")
        if func == "GLOBAL_QUOTE":
            call_counter["av"] += 1
            return _FakeResponse({
                "Global Quote": {
                    "01. symbol": "AAPL",
                    "05. price": "210.0",
                    "08. previous close": "205.0",
                    "09. change": "5.0",
                    "10. change percent": "2.44%",
                    "07. latest trading day": "2026-05-26",
                }
            })
        if func == "OVERVIEW":
            return _FakeResponse({"Symbol": "AAPL", "Currency": "USD"})
        if func == "TIME_SERIES_DAILY":
            rows = {}
            for i in range(60):
                day = (datetime(2026, 5, 26) - timedelta(days=i)).strftime("%Y-%m-%d")
                rows[day] = {"4. close": str(210.0 - i * 0.2)}
            return _FakeResponse({"Meta Data": {"2. Symbol": "AAPL"}, "Time Series (Daily)": rows})
        return _FakeResponse({})

    return _mock


def test_single_flight_coalesces_concurrent_requests_and_returns_isolated_copies():
    cache = ResilientCache(maxsize=10, success_ttl_s=60.0, error_ttl_s=10.0)
    key = make_cache_key("price", "aapl", {"period": "1mo"})
    calls = {"n": 0}
    started = Event()
    release = Event()

    def loader():
        calls["n"] += 1
        started.set()
        release.wait(timeout=2.0)
        return (
            {"status": "success", "data": {"symbol": "AAPL", "nested": [1, 2]}},
            {"provider_used": "alphavantage", "fallback_reason": None},
            False,
        )

    with ThreadPoolExecutor(max_workers=5) as pool:
        futures = [pool.submit(cache.get_or_load, key, loader) for _ in range(5)]
        assert started.wait(timeout=2.0)
        time.sleep(0.03)
        release.set()
        outputs = [f.result(timeout=2.0) for f in futures]

    assert calls["n"] == 1
    assert all(res["status"] == "success" for res, _ in outputs)
    cache_hits = [tel["cache_hit"] for _, tel in outputs]
    assert cache_hits.count(False) == 1
    assert cache_hits.count(True) == 4

    # Mutating one caller's result must not corrupt cached or sibling payloads.
    outputs[0][0]["data"]["nested"].append(999)
    cached_res, cached_tel = cache.get_or_load(key, loader)
    assert cached_res["data"]["nested"] == [1, 2]
    assert cached_tel["cache_hit"] is True
    assert cached_tel["provider_used"] == "alphavantage"
    assert cached_tel["data_age"] is not None and cached_tel["data_age"] >= 0.0


def test_single_flight_follower_timeout_does_not_write_error_cache():
    cache = ResilientCache(maxsize=10, success_ttl_s=60.0, error_ttl_s=20.0, flight_timeout_s=0.05)
    key = make_cache_key("newsapi", "AAPL", {"days": 3})
    started = Event()
    release = Event()

    def slow_loader():
        started.set()
        release.wait(timeout=2.0)
        return (
            {"status": "success", "data": {"keyword": "AAPL", "count": 0, "articles": []}},
            {"provider_used": "newsapi", "fallback_reason": None},
            False,
        )

    with ThreadPoolExecutor(max_workers=2) as pool:
        leader = pool.submit(cache.get_or_load, key, slow_loader)
        assert started.wait(timeout=2.0)
        follower_res, follower_tel = cache.get_or_load(key, slow_loader)
        assert follower_res["status"] == "error"
        assert follower_tel["fallback_reason"] == "coalesce_timeout"
        assert key not in cache
        release.set()
        leader_res, leader_tel = leader.result(timeout=2.0)

    assert leader_res["status"] == "success"
    assert leader_tel["cache_hit"] is False
    assert key in cache


def test_single_flight_leader_exception_unblocks_followers_without_hanging():
    cache = ResilientCache(maxsize=10, success_ttl_s=60.0, error_ttl_s=20.0, flight_timeout_s=2.0)
    key = make_cache_key("price", "AAPL", {"period": "1mo"})
    started = Event()
    release = Event()

    def failing_loader():
        started.set()
        release.wait(timeout=2.0)
        raise RuntimeError("boom")

    with ThreadPoolExecutor(max_workers=2) as pool:
        leader = pool.submit(cache.get_or_load, key, failing_loader)
        assert started.wait(timeout=2.0)
        follower = pool.submit(cache.get_or_load, key, failing_loader)
        time.sleep(0.02)
        release.set()
        with pytest.raises(RuntimeError, match="boom"):
            leader.result(timeout=2.0)
        with pytest.raises(RuntimeError, match="boom"):
            follower.result(timeout=2.0)

    assert key not in cache


def test_split_ttl_and_no_stale_upgrade_to_success(monkeypatch):
    clock = {"now": 1000.0}
    monkeypatch.setattr("my_agent.orchestration.resilience.time.monotonic", lambda: clock["now"])

    cache = ResilientCache(maxsize=10, success_ttl_s=300.0, error_ttl_s=20.0)
    key = make_cache_key("newsapi", "AAPL", {"days": 3})

    # 1. Transient error is cached only for error_ttl_s (20s).
    calls = {"n": 0}

    def err_loader():
        calls["n"] += 1
        return (
            {"status": "error", "data": {}, "error": "News provider unavailable."},
            {"provider_used": "none", "fallback_reason": "newsapi_error"},
            True,
        )

    res1, tel1 = cache.get_or_load(key, err_loader)
    assert res1["status"] == "error"
    assert tel1["cache_hit"] is False
    assert calls["n"] == 1

    clock["now"] = 1010.0
    res2, tel2 = cache.get_or_load(key, err_loader)
    assert res2["status"] == "error"
    assert tel2["cache_hit"] is True
    assert calls["n"] == 1

    # Past 20s error TTL -> retries upstream and succeeds.
    clock["now"] = 1025.0

    def ok_loader():
        calls["n"] += 1
        return (
            {"status": "success", "data": {"keyword": "AAPL", "count": 1, "articles": []}},
            {"provider_used": "newsapi", "fallback_reason": None},
            False,
        )

    res3, tel3 = cache.get_or_load(key, ok_loader)
    assert res3["status"] == "success"
    assert tel3["cache_hit"] is False
    assert calls["n"] == 2

    # Within 300s success TTL -> cache hit with accurate data_age.
    clock["now"] = 1125.0
    res4, tel4 = cache.get_or_load(key, ok_loader)
    assert res4["status"] == "success"
    assert tel4["cache_hit"] is True
    assert tel4["data_age"] == 100.0

    # After 300s success TTL expires and upstream fails -> MUST return error, never stale success.
    clock["now"] = 1400.0
    res5, tel5 = cache.get_or_load(key, err_loader)
    assert res5["status"] == "error"
    assert tel5["cache_hit"] is False
    assert tel5["data_age"] is None


def test_partial_status_is_never_upgraded_to_success_on_cache_hit():
    cache = ResilientCache(maxsize=10, success_ttl_s=300.0, error_ttl_s=20.0)
    key = make_cache_key("sentiment", "TSLA", {"max_items": 5})

    def partial_loader():
        return (
            {"status": "partial", "data": {"query": "TSLA", "total": 2}},
            {"provider_used": "local_lexicon", "fallback_reason": "sentim_fallback_lexicon"},
            False,
        )

    first, tel1 = cache.get_or_load(key, partial_loader)
    second, tel2 = cache.get_or_load(key, partial_loader)
    assert first["status"] == "partial"
    assert second["status"] == "partial"
    assert tel1["cache_hit"] is False
    assert tel2["cache_hit"] is True


def test_price_cache_key_includes_price_series_enabled_flag(monkeypatch):
    monkeypatch.setenv("ALPHAVANTAGE_API_KEY", "test-key")
    monkeypatch.setenv("PRICE_SERIES_ENABLED", "1")
    calls = {"av": 0}
    monkeypatch.setattr(price_tool, "safe_get", _av_mock_get(calls))

    res_on = price_tool.get_price(" aapl ")
    assert res_on["status"] == "success"
    assert len(res_on["data"]["series"]) > 0
    assert calls["av"] == 1

    # Same canonical ticker hits cache.
    res_cached = price_tool.get_price("AAPL")
    assert res_cached["status"] == "success"
    assert calls["av"] == 1
    assert get_last_telemetry("price_agent")["cache_hit"] is True

    # Flipping PRICE_SERIES_ENABLED=0 misses cache immediately for rollback safety.
    monkeypatch.setenv("PRICE_SERIES_ENABLED", "0")
    res_off = price_tool.get_price("AAPL")
    assert res_off["status"] == "success"
    assert res_off["data"]["series"] == []
    assert calls["av"] == 2
    assert get_last_telemetry("price_agent")["cache_hit"] is False


def test_shared_provider_breaker_skips_alphavantage_straight_to_yfinance(monkeypatch):
    monkeypatch.setenv("ALPHAVANTAGE_API_KEY", "secret-av-key")
    av_calls = {"n": 0}

    def failing_av(*_, **__):
        av_calls["n"] += 1
        raise RuntimeError("secret-av-key failed")

    monkeypatch.setattr(price_tool, "safe_get", failing_av)

    class _FakeTicker:
        history_metadata = {"symbol": "MSFT", "currency": "USD"}
        fast_info = {"currency": "USD"}

        def history(self, **_):
            dates = pd.date_range("2026-05-01", periods=10, freq="B")
            return pd.DataFrame({"Close": [400.0 + i for i in range(10)]}, index=dates)

    monkeypatch.setattr(price_tool.yf, "Ticker", lambda symbol, session=None: _FakeTicker())

    # Trip alphavantage breaker (default threshold = 3).
    for _ in range(3):
        provider_breaker.record_failure("alphavantage")

    result = price_tool.get_price("MSFT")
    tel = get_last_telemetry("price_agent")

    assert result["status"] == "success"
    assert av_calls["n"] == 0
    assert tel["provider_used"] == "yfinance"
    assert tel["fallback_reason"] == "alphavantage_circuit_open"
    assert tel["cache_hit"] is False
    assert tel["data_age"] == 0.0


def test_news_missing_key_is_not_cached_and_sanitizes_telemetry(monkeypatch):
    monkeypatch.delenv("NEWS_API_KEY", raising=False)
    err = news_tool.get_news("AAPL")
    assert err["status"] == "error"
    assert len(news_tool.news_cache) == 0
    tel = get_last_telemetry("news_agent")
    assert tel == {
        "provider_used": "none",
        "cache_hit": False,
        "fallback_reason": "newsapi_missing_key",
        "data_age": None,
    }


def test_sentiment_breaker_skips_reddit_to_yahoo_fallback(monkeypatch):
    reddit_calls = {"n": 0}
    monkeypatch.setattr(
        sentiment_tool,
        "_fetch_reddit",
        lambda *_: reddit_calls.__setitem__("n", reddit_calls["n"] + 1) or [],
    )
    monkeypatch.setattr(
        sentiment_tool,
        "_fetch_yahoo_news_titles",
        lambda *_: ["Apple beats profit estimates with strong rally"],
    )
    for _ in range(3):
        provider_breaker.record_failure("reddit")

    res = sentiment_tool.reddit_social_sentiment("AAPL", max_items=5)
    tel = get_last_telemetry("reddit_sentiment_agent")
    assert res["status"] == "success"
    assert reddit_calls["n"] == 0
    assert tel["provider_used"] == "yahoo_news_fallback"
    assert tel["fallback_reason"] == "reddit_circuit_open"


def test_telemetry_sanitizer_strips_unknown_values_and_secrets():
    sanitized = sanitize_telemetry({
        "provider_used": "https://secret.internal?apikey=LEAK",
        "cache_hit": 1,
        "fallback_reason": "RuntimeError: secret-token-123",
        "data_age": float("nan"),
        "raw_output": "SHOULD_DROP",
    })
    assert sanitized == {
        "provider_used": "none",
        "cache_hit": True,
        "fallback_reason": None,
        "data_age": None,
    }


@pytest.mark.asyncio
async def test_executor_attaches_sanitized_telemetry_to_response_and_json_logs(monkeypatch):
    monkeypatch.setenv("ALPHAVANTAGE_API_KEY", "test-key")
    calls = {"av": 0}
    monkeypatch.setattr(price_tool, "safe_get", _av_mock_get(calls))
    monkeypatch.setattr("my_agent.orchestration.executor.save_agent_trace", lambda *_: None)

    captured_records: list[logging.LogRecord] = []

    class _CaptureHandler(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            captured_records.append(record)

    logger = logging.getLogger("my_agent")
    handler = _CaptureHandler()
    logger.addHandler(handler)
    try:
        executor = AgentExecutor({"price_agent": agent._price_runner}, max_retries=0, breaker=CircuitBreaker())
        req = AgentRequest(
            trace_id="trace-m12",
            task_id="task-m12",
            conversation_id="sess-m12",
            agent_name="price_agent",
            payload={"ticker": "AAPL", "symbol": "AAPL"},
        )
        responses = await executor.execute([req])
    finally:
        logger.removeHandler(handler)

    assert len(responses) == 1
    resp = responses[0]
    assert resp.status == "success"
    assert resp.data["telemetry"] == {
        "provider_used": "alphavantage",
        "cache_hit": False,
        "fallback_reason": None,
        "data_age": 0.0,
    }
    assert "telemetry" not in resp.data["tool_result"]["data"]

    formatter = JsonFormatter()
    parsed_logs = [json.loads(formatter.format(rec)) for rec in captured_records]
    agent_logs = [log for log in parsed_logs if log.get("agent") == "price_agent"]
    assert len(agent_logs) == 1
    assert agent_logs[0]["provider_used"] == "alphavantage"
    assert agent_logs[0]["cache_hit"] is False
    assert agent_logs[0]["data_age"] == 0.0
