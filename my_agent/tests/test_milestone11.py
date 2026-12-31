import asyncio
from datetime import datetime, timedelta, timezone
from threading import Event
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from my_agent import agent
from my_agent.api import a2a
from my_agent.db.worker import run_db
from my_agent.orchestration.executor import AgentExecutor, market_breaker
from my_agent.orchestration.planner import build_plan
from my_agent.security.http_client import safe_get
from my_agent.security.rate_limit import InMemoryRateLimiter, RateLimitExceeded


@pytest.mark.parametrize(("query", "agents"), [
    ("price", ["price_agent"]), ("EMA", ["price_agent"]), ("RSI", ["price_agent"]),
    ("technicals", ["price_agent"]), ("gia", ["price_agent"]), ("tin", ["news_agent"]),
    ("news", ["news_agent"]), ("market sentiment", ["reddit_sentiment_agent"]),
    ("price and ema", ["price_agent"]), ("news and price", ["price_agent", "news_agent"]),
    ("refresh", ["price_agent", "news_agent", "reddit_sentiment_agent"]),
])
def test_contextual_market_intents(query, agents):
    plan = build_plan("s", "task", "trace", query, {"ticker": "AAPL"})
    assert [req.agent_name for req in plan] == agents
    assert {req.payload["ticker"] for req in plan} == {"AAPL"}
    assert build_plan("s", "task", "trace", query) == []


@pytest.mark.parametrize("ticker", ["MSFT", "BRK.B", "BRK-B", "SHOP.TO", "VNM.VN", "F"])
def test_explicit_market_switch(ticker):
    plan = build_plan("s", "task", "trace", f"news ${ticker}", {"ticker": "AAPL"})
    assert [(req.agent_name, req.payload["ticker"]) for req in plan] == [("news_agent", ticker)]


@pytest.mark.parametrize("bad", ["x" * 1001, " " * 1000 + "A", "\x00", 1])
def test_invalid_input_never_persists(monkeypatch, bad):
    monkeypatch.delenv("AGENT_API_KEY", raising=False)
    create = Mock()
    monkeypatch.setattr(a2a, "create_task", create)
    response = TestClient(a2a.app).post("/tasks", json={"sessionId": "s", "message": {"parts": [{"text": bad}]}})
    assert response.status_code == 422
    assert response.json()["detail"] == "invalid_market_text"
    create.assert_not_called()


def test_quota_ignores_anonymous_credentials_and_forwarded_header(monkeypatch):
    monkeypatch.delenv("AGENT_API_KEY", raising=False)
    monkeypatch.setenv("RATE_LIMIT_POLL_REQUESTS", "1")
    monkeypatch.setattr(a2a, "get_task", lambda _: None)
    client = TestClient(a2a.app, client=("198.51.100.6", 1234))
    assert client.get("/tasks/a", headers={"X-API-Key": "first"}).status_code == 404
    assert client.get("/tasks/b", headers={"X-API-Key": "second", "X-Forwarded-For": "other"}).status_code == 429
    monkeypatch.setattr(a2a, "get_task_progress", lambda _: None)
    assert "task_not_found" in client.get("/tasks/b/events").text
    assert a2a._slot_count == 0


def test_rate_limit_bucket_expiry(monkeypatch):
    clock = Mock(return_value=10.0)
    monkeypatch.setattr("my_agent.security.rate_limit.time.monotonic", clock)
    limiter = InMemoryRateLimiter(1, 2, max_buckets=1)
    limiter.check("a")
    with pytest.raises(RateLimitExceeded):
        limiter.check("b")
    clock.return_value = 12.0
    limiter.check("b")
    assert list(limiter.buckets) == ["b"]


@pytest.mark.asyncio
async def test_stream_releases_slot_on_disconnect_and_rejects_second(monkeypatch):
    monkeypatch.setenv("SSE_MAX_PER_CLIENT", "1")
    monkeypatch.setattr(a2a, "get_task_progress", lambda _: {"status": "submitted"})
    monkeypatch.setattr(a2a, "get_trace_progress", lambda _: [])
    disconnect = asyncio.Event()
    first_output = asyncio.Event()
    scope = {"type": "http", "asgi": {"spec_version": "2.3"}}

    async def receive():
        await disconnect.wait()
        return {"type": "http.disconnect"}

    async def send_first(message):
        if message["type"] == "http.response.body":
            first_output.set()

    first = asyncio.create_task(a2a._TaskStream(a2a._events("a", 5, 1), "peer")(scope, receive, send_first))
    try:
        await asyncio.wait_for(first_output.wait(), 2)
        rejected = []

        async def send_rejected(message):
            rejected.append(message)

        await a2a._TaskStream(a2a._events("b", 5, 1), "peer")(scope, receive, send_rejected)
        assert rejected[0]["status"] == 429
    finally:
        disconnect.set()
        await first
    assert a2a._slot_count == 0
    assert not a2a._slots


@pytest.mark.asyncio
async def test_stream_deadline_leaves_task_alive(monkeypatch):
    monkeypatch.setattr(a2a, "get_task_progress", lambda _: {"status": "working", "planned_agents": ["price_agent"]})
    monkeypatch.setattr(a2a, "get_trace_progress", lambda _: [])
    update = Mock()
    monkeypatch.setattr(a2a, "update_task", update)
    events = [event async for event in a2a._events("t", 0.1, 1)]
    assert len(events) == 2
    assert "stream_timeout" in events[-1]
    update.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("status", ["partial", "failed", "completed"])
async def test_trace_read_failure_preserves_terminal_and_reconciles(monkeypatch, status):
    monkeypatch.setattr(a2a, "get_task_progress", Mock(side_effect=[
        {"status": "working", "planned_agents": ["price_agent"]}, {"status": status},
    ]))
    monkeypatch.setattr(a2a, "get_trace_progress", Mock(side_effect=RuntimeError("provider-secret")))
    monkeypatch.setattr(a2a, "get_task", Mock(return_value={
        "status": status, "trace_id": "trace", "error": "provider-secret",
        "output": {"agent_results": [{"agent_name": "price_agent", "status": "success", "latency_ms": 5,
                                     "raw_output": "provider-secret", "error": "provider-secret"}],
                   "metadata": {"secret": "provider-secret"}},
    }))
    events = [event async for event in a2a._events("t", 2, 0)]
    assert len(events) == 3
    assert events[1].startswith("event: agent")
    assert events[-1].startswith("event: status")
    assert f'"status": "{status}"' in events[-1]
    assert "provider-secret" not in "".join(events)
    assert "raw_output" not in "".join(events)


@pytest.mark.asyncio
async def test_stale_progress_recovered_by_read(monkeypatch):
    now = datetime.now(timezone.utc)
    loader = Mock(side_effect=[{"status": "working", "updated_at": now - timedelta(hours=1)}, {"status": "failed"}])
    recover = Mock()
    monkeypatch.setattr(a2a, "recover_stale_task", recover)
    assert await a2a._read_live(loader, "t") == {"status": "failed"}
    recover.assert_called_once_with("t", 120)


@pytest.mark.asyncio
async def test_slow_storage_does_not_block_event_loop():
    entered = Event()
    release = Event()

    def blocked():
        entered.set()
        assert release.wait(2)
        return "ready"

    work = asyncio.create_task(run_db(blocked))
    try:
        assert await asyncio.to_thread(entered.wait, 1)
        assert not work.done()
    finally:
        release.set()
    assert await work == "ready"


@pytest.mark.asyncio
async def test_breaker_shares_failures_across_executor_instances(monkeypatch):
    monkeypatch.setattr("my_agent.orchestration.executor.save_agent_trace", Mock())
    provider = Mock(return_value={"tool_result": {"status": "error"}})
    request = build_plan("s", "t", "trace", "price $AAPL")
    for _ in range(4):
        executor = AgentExecutor({"price_agent": provider}, breaker=market_breaker)
        await executor.execute(request)
    assert provider.call_count == 3


@pytest.mark.parametrize("number", [float("nan"), float("inf"), True, None, "", 0, -1])
def test_invalid_chart_drops_only_series(number):
    quote = {"symbol": "AAPL", "currency": "USD", "price": 100, "change_percent": 1, "timestamp": "2025-01-02"}
    technicals = {"ema20": 99, "ema50": 98, "rsi14": 60, "trend_hint": "Uptrend"}
    data = {"symbol": "AAPL", "snapshot": quote, "technicals": technicals,
            "series": [{"date": "2025-01-02", "close": number, "ema20": 99, "ema50": 98}]}
    result = agent._tool_output("price_agent", "AAPL", {"status": "success", "data": data})
    assert result["tool_result"]["data"] == {"symbol": "AAPL", "snapshot": quote, "technicals": technicals}
    assert "series" in data
    quote["price"] = number
    assert agent._tool_output("price_agent", "AAPL", {"status": "success", "data": data})["tool_result"]["status"] == "error"


def test_transport_rejects_disallowed_destinations_and_disables_redirects(monkeypatch):
    get = Mock()
    monkeypatch.setattr("my_agent.security.http_client.requests.get", get)
    for url in ("http://www.alphavantage.co/query", "https://www.alphavantage.co:444/query",
                "https://user@www.alphavantage.co/query", "https://example.invalid/query"):
        with pytest.raises(PermissionError):
            safe_get(url)
    get.assert_not_called()
    safe_get("https://www.alphavantage.co/query", allow_redirects=True)
    assert get.call_args.kwargs["allow_redirects"] is False

def test_stream_db_failure_releases_quota_and_returns_safe_error(monkeypatch):
    monkeypatch.delenv("AGENT_API_KEY", raising=False)
    monkeypatch.setattr(a2a, "get_task_progress", Mock(side_effect=RuntimeError("private-db-url")))
    response = TestClient(a2a.app, client=("198.51.100.7", 1234)).get("/tasks/t/events")
    assert response.status_code == 200
    assert response.text.count("event: error") == 1
    assert "storage_unavailable" in response.text
    assert "private-db-url" not in response.text
    assert a2a._slot_count == 0


def test_disabled_sse_leaves_rest_polling_available(monkeypatch):
    monkeypatch.delenv("AGENT_API_KEY", raising=False)
    monkeypatch.setenv("SSE_ENABLED", "0")
    monkeypatch.setattr(a2a, "get_task", lambda task_id: {
        "task_id": task_id, "conversation_id": "s", "trace_id": "trace", "status": "completed",
        "output": {"reply": "done"},
    })
    client = TestClient(a2a.app, client=("198.51.100.8", 1234))
    assert client.get("/tasks/t/events").status_code == 503
    assert client.get("/tasks/t").json()["artifacts"][0]["data"] == {"reply": "done"}


def test_push_fails_closed_without_exact_https_destination(monkeypatch):
    send = Mock()
    monkeypatch.setattr(a2a.requests, "post", send)
    monkeypatch.setenv("A2A_ENABLE_PUSH", "1")
    config = a2a.PushNotificationConfig(url="https://example.invalid/hook")
    for setting in ("", "http://example.invalid/hook", "https://example.invalid/other"):
        monkeypatch.setenv("A2A_PUSH_URL", setting)
        a2a._send_push_notification(config, {"reply": "ready"})
    send.assert_not_called()


def test_sec_download_uses_edgar_destination_policy(monkeypatch):
    from my_agent.rag.snapshot_publish import SnapshotTransactionError, download_and_verify_filing

    get = Mock()
    with pytest.raises(SnapshotTransactionError, match="Invalid SEC download destination"):
        download_and_verify_filing("https://www.sec.gov/other", doc_id="fixture",
                                   headers={}, timeout=1, http_get=get)
    get.assert_not_called()
    response = Mock(status_code=302)
    get.return_value = response
    with pytest.raises(SnapshotTransactionError, match="redirect blocked"):
        download_and_verify_filing(
            "https://www.sec.gov/Archives/edgar/data/1/000000000000000001/filing.htm",
            doc_id="fixture", headers={}, timeout=1, http_get=get,
        )
    response.close.assert_called_once()

@pytest.mark.asyncio
async def test_mixed_progress_and_writes_apply_bounded_backpressure():
    from collections import Counter
    from threading import Lock
    from time import sleep

    from my_agent.db.worker import StorageBusy, run_progress

    active = Counter()
    peak = Counter()
    lock = Lock()

    def query(kind):
        with lock:
            active[kind] += 1
            peak["total"] = max(peak["total"], sum(active.values()))
        try:
            sleep(0.12)
            return kind
        finally:
            with lock:
                active[kind] -= 1

    reads = [asyncio.create_task(run_progress(query, "read")) for _ in range(20)]
    writes = [asyncio.create_task(run_db(query, "write")) for _ in range(5)]
    assert await asyncio.gather(*writes) == ["write"] * 5
    outcomes = await asyncio.gather(*reads, return_exceptions=True)
    assert len(outcomes) == 20
    assert any(result == "read" for result in outcomes)
    assert all(result == "read" or isinstance(result, StorageBusy) for result in outcomes)
    assert peak["total"] <= 5
    assert sum(active.values()) == 0


@pytest.mark.asyncio
async def test_stream_retries_temporary_progress_saturation(monkeypatch):
    from my_agent.db.worker import StorageBusy

    read = Mock(side_effect=[StorageBusy("storage_busy"), {"status": "completed"}])
    monkeypatch.setattr(a2a, "get_task_progress", read)
    monkeypatch.setattr(a2a, "get_task", lambda _: {"status": "completed", "trace_id": "trace", "output": {}})
    events = [event async for event in a2a._events("t", 2, 0)]
    assert len(events) == 1
    assert events[0].startswith("event: status")
    assert read.call_count == 2


def test_postgres_timeouts_are_transaction_local(monkeypatch):
    from my_agent.db import core

    engine = Mock()
    create = Mock(return_value=engine)
    listen = Mock()
    monkeypatch.setenv("DB_URL", "postgresql+psycopg2://unused")
    monkeypatch.setattr(core, "_engine", None)
    monkeypatch.setattr(core, "create_engine", create)
    monkeypatch.setattr(core.event, "listen", listen)
    assert core.get_engine() is engine
    assert create.call_args.kwargs["connect_args"] == {"connect_timeout": 5}
    _, name, hook = listen.call_args.args
    assert name == "begin"
    connection = Mock()
    hook(connection)
    connection.exec_driver_sql.assert_called_once_with(
        "SET LOCAL statement_timeout = 5000; SET LOCAL lock_timeout = 3000"
    )


def test_yahoo_transport_blocks_non_yahoo_and_redirects(monkeypatch):
    from my_agent.price import tool

    send = Mock(return_value=Mock(status_code=200, headers={}))
    monkeypatch.setattr(tool.Session, "request", send)
    with pytest.raises(PermissionError):
        tool._yahoo_session.request("GET", "https://newsapi.org/other")
    send.assert_not_called()
    tool._yahoo_session.request("GET", "https://query1.finance.yahoo.com/chart", allow_redirects=True)
    assert send.call_args.kwargs["allow_redirects"] is False


def test_gemini_hook_limits_destination():
    import httpx

    agent._validate_gemini_request(httpx.Request("POST", "https://generativelanguage.googleapis.com/v1beta/models"))
    with pytest.raises(PermissionError):
        agent._validate_gemini_request(httpx.Request("POST", "https://newsapi.org/v1beta/models"))

def test_yahoo_follows_only_validated_redirects_without_forwarding_headers(monkeypatch):
    from my_agent.price import tool

    source = "https://guce.yahoo.com/consent"
    consent = "https://consent.yahoo.com/collect"
    send = Mock(side_effect=[
        Mock(status_code=302, headers={"location": consent}, url=source),
        Mock(status_code=200, headers={}, url=consent),
    ])
    monkeypatch.setattr(tool.Session, "request", send)
    assert tool._yahoo_session.get(source, headers={"Authorization": "fixture"}).status_code == 200
    assert [call.args[1] for call in send.call_args_list] == [source, consent]
    assert all(call.kwargs["allow_redirects"] is False for call in send.call_args_list)
    assert "headers" not in send.call_args.kwargs

    send.reset_mock(side_effect=True)
    send.return_value = Mock(status_code=302, headers={"location": "https://example.invalid/"}, url=source)
    with pytest.raises(PermissionError):
        tool._yahoo_session.get(source)
    assert send.call_count == 1
    assert tool._yahoo_session.post(source, data={"token": "fixture"}).status_code == 302
    assert send.call_count == 2


@pytest.mark.parametrize("redirect", [False, True])
def test_gemini_synthesis_uses_installed_sdk_with_guarded_http(monkeypatch, redirect):
    import importlib
    import socket

    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    monkeypatch.setenv("GOOGLE_API_KEY", "offline-test-key")
    validated = Mock(wraps=agent._validate_gemini_request)
    monkeypatch.setattr(agent, "_validate_gemini_request", validated)

    requests = []

    def no_network(*args, **kwargs):
        raise AssertionError("Unexpected network connection in SDK test")

    def transport_for(module):
        def request(req):
            assert req.url.host == "generativelanguage.googleapis.com"
            assert req.url.path.endswith(":generateContent")
            assert validated.call_count == 1
            requests.append(req.url)
            if redirect:
                return module.Response(302, headers={"location": "https://example.invalid/"}, json={})
            return module.Response(200, json={
                "candidates": [{"content": {"role": "model", "parts": [{"text": "offline response"}]}}],
            })
        return module.MockTransport(request)

    monkeypatch.setattr(socket.socket, "connect", no_network)
    for name in ("httpx", "httpx2"):
        if importlib.util.find_spec(name) is not None:
            module = importlib.import_module(name)
            monkeypatch.setattr(module.Client, "_transport_for_url",
                                lambda *_, transport=transport_for(module): transport)
    if redirect:
        with pytest.raises(agent.genai.errors.APIError):
            agent._call_synthesis_llm("stock price", [])
    else:
        assert agent._call_synthesis_llm("stock price", []) == "offline response"
    assert len(requests) == 1


def test_yfinance_history_runs_cookie_redirect_through_guarded_transport(monkeypatch):
    from datetime import datetime, timezone

    from yfinance.data import YfData

    from my_agent.price import tool

    monkeypatch.delenv("ALPHAVANTAGE_API_KEY", raising=False)
    sdk = YfData()
    monkeypatch.setattr(sdk, "_session", sdk._session)
    monkeypatch.setattr(sdk, "_crumb", None)
    monkeypatch.setattr(sdk, "_cookie", None)
    monkeypatch.setattr(sdk, "_cookie_strategy", "basic")
    monkeypatch.setattr(sdk, "_load_cookie_curlCffi", lambda: False)
    monkeypatch.setattr(sdk, "_save_cookie_curlCffi", lambda: None)
    monkeypatch.setattr(tool.yf.Ticker, "_get_ticker_tz", lambda *args, **kwargs: "UTC")
    timestamps = [int(datetime(2025, 4, day, tzinfo=timezone.utc).timestamp()) for day in (1, 2, 3)]
    values = [100.0, 101.0, 102.0]
    chart = {"chart": {"error": None, "result": [{
        "meta": {"symbol": "TST", "currency": "USD", "exchangeTimezoneName": "UTC",
                 "instrumentType": "EQUITY", "dataGranularity": "1d", "validRanges": ["3mo"],
                 "priceHint": 2, "regularMarketTime": timestamps[-1]},
        "timestamp": timestamps,
        "indicators": {"quote": [{"open": values, "high": values, "low": values,
                                  "close": values, "volume": [100, 100, 100]}]},
    }]}}
    requested = []

    def respond(_, method, url, **kwargs):
        assert method == "GET"
        assert kwargs["allow_redirects"] is False
        requested.append(url)
        response = Mock(status_code=200, headers={}, url=url, text="crumb-fixture")
        if url == "https://fc.yahoo.com":
            response.status_code = 302
            response.headers["location"] = "https://guce.yahoo.com/consent"
        elif "/v8/finance/chart/" in url:
            response.json.return_value = chart
        return response

    monkeypatch.setattr(tool.Session, "request", respond)
    tool.price_cache.clear()
    try:
        result = tool.get_price("TST")
        assert result["status"] == "success"
        assert result["data"]["snapshot"]["price"] == 102.0
        assert requested[:2] == ["https://fc.yahoo.com", "https://guce.yahoo.com/consent"]
        assert any("/v8/finance/chart/" in url for url in requested)
    finally:
        tool.price_cache.clear()


@pytest.mark.parametrize(
    ("peer", "host", "cf", "xff", "expected"),
    [
        ("10.1.1.1", "test.onrender.com", "1.1.1.1", "1.1.1.1, 10.1.2.3", "1.1.1.1"),
        ("172.20.1.1", "test.onrender.com", "1.1.1.1", "1.1.1.1", "1.1.1.1"),
        ("10.1.1.1", "test.onrender.com", "8.8.8.8", "8.8.8.8", "8.8.8.8"),
        ("10.1.1.1", "test.onrender.com", "1.1.1.1", "8.8.8.8, 1.1.1.1", "render-ingress"),
        ("10.1.1.1", "test.onrender.com", "10.0.0.1", "10.0.0.1", "render-ingress"),
        ("10.1.1.1", "test.onrender.com", "", "", "render-ingress"),
        ("10.1.1.1", "other.onrender.com", "1.1.1.1", "1.1.1.1", "render-ingress"),
        ("8.8.8.8", "test.onrender.com", "1.1.1.1", "1.1.1.1", "8.8.8.8"),
    ],
)
def test_render_peer_uses_consistent_edge_headers(monkeypatch, peer, host, cf, xff, expected):
    from starlette.requests import Request
    from my_agent.security.client_identity import anonymous_peer

    monkeypatch.setenv("RENDER", "true")
    monkeypatch.setenv("RENDER_EXTERNAL_HOSTNAME", "test.onrender.com")
    request = Request({
        "type": "http", "path": "/", "client": (peer, 12345),
        "headers": [(b"host", host.encode()), (b"cf-connecting-ip", cf.encode()),
                    (b"x-forwarded-for", xff.encode())],
    })
    assert anonymous_peer(request) == expected
