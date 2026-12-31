from datetime import datetime, timedelta

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from my_agent.agent import _tool_output, _valid_price
from my_agent.api import a2a
from my_agent.orchestration.planner import build_plan
from my_agent.price import tool as price_tool


class FakeResponse:
    status_code = 200

    def __init__(self, payload):
        self.payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self.payload


def test_sse_events_stream_agent_traces_and_status(monkeypatch):
    monkeypatch.delenv("AGENT_API_KEY", raising=False)
    monkeypatch.setattr(a2a, "_SSE_POLL_INTERVAL_SECONDS", 0.01)

    task_states = [
        {
            "task_id": "sse-task-1",
            "conversation_id": "sess-1",
            "trace_id": "trace-1",
            "status": "working",
            "input": {"text": "Phân tích cổ phiếu $AAPL"},
            "output": {"planned_agents": ["price_agent", "news_agent"]},
            "error": None,
            "created_at": "2026-05-26T00:00:00",
            "updated_at": "2026-05-26T00:00:01",
        },
        {
            "task_id": "sse-task-1",
            "conversation_id": "sess-1",
            "trace_id": "trace-1",
            "status": "completed",
            "input": {"text": "Phân tích cổ phiếu $AAPL"},
            "output": {"reply": "Verdict: HOLD", "raw_output": "SECRET_RAW", "status": "completed"},
            "error": None,
            "created_at": "2026-05-26T00:00:00",
            "updated_at": "2026-05-26T00:00:02",
        },
    ]
    trace_states = [
        [
            {
                "id": 2,
                "agent_name": "price_agent",
                "status": "success",
                "latency_ms": 210,
                "created_at": "2026-05-26T00:00:01",
                "raw_output": "LEAK",
            }
        ],
        [
            {
                "id": 2,
                "agent_name": "price_agent",
                "status": "success",
                "latency_ms": 210,
                "created_at": "2026-05-26T00:00:01",
            },
            {
                "id": 1,
                "agent_name": "news_agent",
                "status": "success",
                "latency_ms": 340,
                "created_at": "2026-05-26T00:00:02",
            },
        ],
    ]
    idx = {"n": 0}

    def fake_get_task(_task_id):
        return task_states[min(idx["n"], len(task_states) - 1)]

    def fake_get_traces(_task_id):
        current = trace_states[min(idx["n"], len(trace_states) - 1)]
        idx["n"] += 1
        return current

    monkeypatch.setattr(a2a, "get_task", fake_get_task)
    monkeypatch.setattr(a2a, "get_task_progress", fake_get_task)
    monkeypatch.setattr(a2a, "get_trace_progress", fake_get_traces)

    client = TestClient(a2a.app)
    response = client.get("/tasks/sse-task-1/events")

    assert response.status_code == 200
    assert response.headers.get("cache-control") == "no-cache"
    assert response.headers.get("x-accel-buffering") == "no"
    body = response.text
    assert body.count("event: agent") == 2
    assert '"agent_name": "price_agent"' in body
    assert '"agent_name": "news_agent"' in body
    assert body.count("event: status") == 2
    assert '"status": "completed"' in body
    assert "SECRET_RAW" not in body
    assert "LEAK" not in body


def test_price_tool_returns_valid_ema_series(monkeypatch):
    price_tool.price_cache.clear()
    monkeypatch.setenv("ALPHAVANTAGE_API_KEY", "test")

    def mock_get(url, params=None, **kwargs):
        func = (params or {}).get("function")
        if func == "GLOBAL_QUOTE":
            return FakeResponse({
                "Global Quote": {
                    "01. symbol": "AAPL",
                    "05. price": "210.5",
                    "08. previous close": "208.0",
                    "09. change": "2.5",
                    "10. change percent": "1.20%",
                    "07. latest trading day": "2026-05-26",
                }
            })
        if func == "OVERVIEW":
            return FakeResponse({"Symbol": "AAPL", "Currency": "USD"})
        if func == "TIME_SERIES_DAILY":
            ts = {}
            for i in [*range(-1, 65, 2), *range(0, 65, 2)]:
                day = (datetime(2026, 5, 26) - timedelta(days=i)).strftime("%Y-%m-%d")
                ts[day] = {"4. close": str(210.5 - i * 0.25 + (i % 3) * 0.9)}
            return FakeResponse({"Time Series (Daily)": ts})
        return FakeResponse({})

    monkeypatch.setattr("my_agent.security.http_client.requests.get", mock_get)

    result = price_tool.get_price("AAPL")
    assert result["status"] == "success"
    series = result["data"]["series"]
    assert isinstance(series, list)
    assert len(series) == 45
    assert series[-1]["date"] == "2026-05-26"
    closes = [210.5 - i * 0.25 + (i % 3) * 0.9 for i in range(59, -1, -1)]
    actual = result["data"]["technicals"]
    for span in (20, 50):
        reference = closes[0]
        for observation in closes[1:]:
            reference += (observation - reference) * (2 / (span + 1))
        assert actual[f"ema{span}"] == pytest.approx(reference)
    changes = [b - a for a, b in zip(closes[-15:-1], closes[-14:])]
    gains = sum(max(change, 0) for change in changes)
    losses = sum(max(-change, 0) for change in changes)
    assert actual["rsi14"] == pytest.approx(100 * gains / (gains + losses))
    assert series[0]["date"] < series[-1]["date"]
    assert set(series[-1].keys()) == {"date", "close", "ema20", "ema50"}
    assert _valid_price(result["data"], "AAPL") is True

    bad = dict(result["data"], series=[{"date": "2026-05-26", "close": -1.0, "ema20": 200.0, "ema50": 195.0}])
    assert _valid_price(bad, "AAPL") is True
    result_without_chart = _tool_output("price_agent", "AAPL", {"status": "success", "data": bad})
    assert result_without_chart["tool_result"]["status"] == "success"
    assert "series" not in result_without_chart["tool_result"]["data"]
    assert bad["series"][0]["close"] == -1


def test_planner_resolves_extended_followups_with_session_facts():
    facts = {"ticker": "AAPL"}

    news_plan = build_plan("sess-1", "t1", "tr1", "latest news", facts=facts)
    assert [r.agent_name for r in news_plan] == ["news_agent"]
    assert news_plan[0].payload["ticker"] == "AAPL"

    sent_plan = build_plan("sess-1", "t2", "tr2", "sentiment", facts=facts)
    assert [r.agent_name for r in sent_plan] == ["reddit_sentiment_agent"]
    assert sent_plan[0].payload["ticker"] == "AAPL"

    price_plan = build_plan("sess-1", "t3", "tr3", "price and ema", facts=facts)
    assert [r.agent_name for r in price_plan] == ["price_agent"]
    assert price_plan[0].payload["ticker"] == "AAPL"

    refresh_plan = build_plan("sess-1", "t4", "tr4", "refresh", facts=facts)
    assert {r.agent_name for r in refresh_plan} == {"price_agent", "news_agent", "reddit_sentiment_agent"}

    assert build_plan("sess-empty", "t5", "tr5", "latest news", facts={}) == []
