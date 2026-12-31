"""Offline regression tests ensuring raw model output is isolated to eval capture."""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
from datetime import datetime, timezone
import json
import socket
from types import SimpleNamespace
from unittest.mock import patch

from fastapi.testclient import TestClient
import pytest

from eval import capture_phase2b, phase2
from my_agent import agent, mcp_server
from my_agent.api import a2a
from my_agent.memory import store
from my_agent.orchestration import executor
from my_agent.security.rate_limit import get_rate_limiter

EXPECTED_SYNTHESIS_KEYS = {
    "mode",
    "reason",
    "latency_ms",
    "raw_verdict",
    "final_verdict",
    "conflict_signals",
}


def _block_external_sockets():
    """Allow only loopback socketpair initialization on Windows; forbid all external I/O."""
    real_connect = socket.socket.connect

    def guarded_connect(self, address):
        host = address[0] if isinstance(address, tuple) and address else None
        if host in {"127.0.0.1", "::1"}:
            return real_connect(self, address)
        raise AssertionError(f"External network connection forbidden in offline tests: {address!r}")

    return patch.object(socket.socket, "connect", new=guarded_connect)


class _FakeResult:
    def __init__(self, rows: list[tuple] | None = None):
        self._rows = rows or []

    def first(self):
        return self._rows[0] if self._rows else None

    def scalar(self):
        return self._rows[0][0] if self._rows else None

    def mappings(self):
        return self

    def __iter__(self):
        return iter(self._rows)

    def all(self):
        return list(self._rows)


class _FakeJsonbDbEngine:
    """In-memory SQLAlchemy-like engine that rejects NUL in JSONB payloads like Postgres."""

    def __init__(self):
        self.tasks: dict[str, dict] = {}
        self.traces: list[dict] = []
        self.messages: list[dict] = []
        self.facts: dict[tuple[str, str], str] = {}
        self.statements: list[tuple[str, dict]] = []

    @contextmanager
    def begin(self):
        yield self

    def execute(self, statement, params=None):
        sql = " ".join(str(statement).split())
        params = dict(params or {})
        self.statements.append((sql, params))

        # Mirror Postgres JSONB rejection of NUL (\x00 / \u0000) on writes.
        for key in ("input", "output", "m"):
            value = params.get(key)
            if isinstance(value, str) and ("\x00" in value or "\\u0000" in value.lower()):
                raise ValueError("Postgres JSONB rejects NUL (\\u0000) escape sequence")

        now = datetime(2026, 12, 27, 12, 0, 0, tzinfo=timezone.utc)
        if sql.startswith("SELECT pg_advisory_xact_lock"):
            return _FakeResult()

        if sql.startswith("SELECT v FROM facts"):
            value = self.facts.get((params["s"], "ticker"))
            return _FakeResult([(value,)] if value else [])

        if sql.startswith("INSERT INTO tasks"):
            if "ON CONFLICT (task_id) DO NOTHING" in sql and params["task_id"] in self.tasks:
                return _FakeResult()
            self.tasks[params["task_id"]] = {
                "task_id": params["task_id"],
                "conversation_id": params["conversation_id"],
                "trace_id": params["trace_id"],
                "status": params["status"],
                "input": json.loads(params["input"]),
                "output": json.loads(params["output"]) if params["output"] != "{}" else None,
                "error": params["error"],
                "created_at": now,
                "updated_at": now,
            }
            return _FakeResult([(params["task_id"],)] if "RETURNING task_id" in sql else [])

        if sql.startswith("UPDATE tasks"):
            row = self.tasks[params["task_id"]]
            row["status"] = params["status"]
            row["output"] = json.loads(params["output"])
            row["error"] = params["error"]
            row["updated_at"] = now
            return _FakeResult()

        if sql.startswith("SELECT task_id, status, output->"):
            row = self.tasks.get(params["task"])
            if row is None:
                return _FakeResult()
            return _FakeResult([{"task_id": row["task_id"], "status": row["status"],
                                 "planned_agents": (row["output"] or {}).get("planned_agents"),
                                 "updated_at": row["updated_at"]}])

        if sql.startswith("SELECT id, agent_name, status, latency_ms, created_at"):
            return _FakeResult([
                {"id": i, **{key: row[key] for key in ("agent_name", "status", "latency_ms", "created_at")}}
                for i, row in enumerate(self.traces) if row["task_id"] == params["task"]
            ])

        if sql.startswith("SELECT task_id, conversation_id, trace_id, status, input, output, error"):
            row = self.tasks.get(params["task_id"])
            if row is None:
                return _FakeResult([])
            return _FakeResult([(
                row["task_id"],
                row["conversation_id"],
                row["trace_id"],
                row["status"],
                row["input"],
                row["output"],
                row["error"],
                row["created_at"],
                row["updated_at"],
            )])

        if sql.startswith("INSERT INTO messages"):
            self.messages.append({
                "session_id": params["s"],
                "role": params["r"],
                "content": params["c"],
                "meta": json.loads(params["m"]),
                "created_at": now,
            })
            return _FakeResult()

        if sql.startswith("SELECT role, content, meta, created_at FROM messages"):
            matched = [m for m in self.messages if m["session_id"] == params["s"]]
            return _FakeResult([
                (m["role"], m["content"], m["meta"], m["created_at"])
                for m in reversed(matched[-params["lim"] :])
            ])

        if sql.startswith("INSERT INTO facts"):
            self.facts[(params["s"], params.get("k", "ticker"))] = params.get("v", params.get("symbol"))
            return _FakeResult()

        if sql.startswith("SELECT k,v FROM facts"):
            return _FakeResult([
                (k, v) for (s, k), v in self.facts.items() if s == params["s"]
            ])

        if sql.startswith("INSERT INTO agent_traces"):
            self.traces.append({
                "trace_id": params["trace_id"],
                "task_id": params["task_id"],
                "agent_name": params["agent_name"],
                "input": json.loads(params["input"]),
                "output": json.loads(params["output"]),
                "status": params["status"],
                "latency_ms": params["latency_ms"],
                "token_count": params["token_count"],
                "cost_usd": params["cost_usd"],
                "error": params["error"],
                "created_at": now,
            })
            return _FakeResult()

        if sql.startswith("SELECT trace_id, task_id, agent_name, input, output, status"):
            matched = [t for t in self.traces if t["task_id"] == params["task_id"]]
            return _FakeResult([(
                t["trace_id"],
                t["task_id"],
                t["agent_name"],
                t["input"],
                t["output"],
                t["status"],
                t["latency_ms"],
                t["token_count"],
                t["cost_usd"],
                t["error"],
                t["created_at"],
            ) for t in matched])

        raise AssertionError(f"Unexpected SQL in fake engine: {sql}")


def _aligned_tool_payloads(ticker: str = "AAPL"):
    price_payload = {
        "status": "success",
        "data": {
            "symbol": ticker,
            "snapshot": {
                "symbol": ticker,
                "currency": "USD",
                "timestamp": "2026-10-15",
                "price": 210.5,
                "change_percent": 2.4,
            },
            "technicals": {
                "ema20": 205.0,
                "ema50": 195.0,
                "rsi14": 62.0,
                "trend_hint": "Uptrend (EMA20 > EMA50)",
            },
        },
    }
    news_payload = {
        "status": "success",
        "data": {
            "keyword": ticker,
            "count": 1,
            "articles": [
                {"title": "Quarterly revenue beats guidance", "publishedAt": "2026-10-15T10:00:00Z"}
            ],
        },
    }
    sentiment_payload = {
        "status": "success",
        "data": {
            "query": ticker,
            "total": 10,
            "success_count": 10,
            "pos": 8,
            "neu": 1,
            "neg": 1,
            "mean_score": 0.62,
        },
    }
    return price_payload, news_payload, sentiment_payload


def _assert_no_raw_leak(payload, marker: str) -> None:
    serialized = json.dumps(payload, ensure_ascii=True, default=str)
    assert "raw_output" not in serialized
    assert marker not in serialized
    assert "\x00" not in serialized
    assert "\\u0000" not in serialized.lower()


@pytest.mark.asyncio
async def test_invalid_json_with_marker_and_nul_falls_back_cleanly_across_save_and_trace():
    marker = "UNTRUSTED_MODEL_SENTINEL_NUL_991"
    malformed_raw = f'{{"verdict":"BUY","leak":"{marker}\x00'
    price_payload, news_payload, sentiment_payload = _aligned_tool_payloads("AAPL")

    fake_db = _FakeJsonbDbEngine()
    update_calls: list[tuple] = []
    real_update_task = store.update_task

    def spy_update_task(task_id, status, output=None, error=None, **kwargs):
        update_calls.append((task_id, status, output, error))
        return real_update_task(task_id, status, output, error, **kwargs)

    log_events: list[tuple] = []
    trace_calls: list[tuple] = []
    real_save_trace = store.save_agent_trace

    def spy_save_trace(req, resp):
        trace_calls.append((req, resp))
        return real_save_trace(req, resp)

    client = SimpleNamespace(
        models=SimpleNamespace(
            generate_content=lambda **_: SimpleNamespace(text=malformed_raw)
        )
    )

    with ExitStack() as stack:
        stack.enter_context(patch("socket.socket.connect", side_effect=AssertionError("Offline only")))
        stack.enter_context(patch.object(store, "ensure_db_init"))
        stack.enter_context(patch.object(store, "get_engine", return_value=fake_db))
        stack.enter_context(patch.object(agent, "update_task", side_effect=spy_update_task))
        stack.enter_context(patch.object(agent, "log_agent_event", side_effect=lambda *a, **kw: log_events.append((a, kw))))
        stack.enter_context(patch.object(executor, "log_agent_event", side_effect=lambda *a, **kw: log_events.append((a, kw))))
        stack.enter_context(patch.object(executor, "save_agent_trace", side_effect=spy_save_trace))
        stack.enter_context(patch.object(agent, "_synthesis_api_key", return_value="offline-placeholder"))
        stack.enter_context(patch.object(agent, "get_price", return_value=price_payload))
        stack.enter_context(patch.object(agent, "get_news", return_value=news_payload))
        stack.enter_context(patch.object(agent, "reddit_social_sentiment", return_value=sentiment_payload))
        stack.enter_context(patch.object(agent.genai, "Client", return_value=client))

        result = await agent.handle_user_message_v2_async("conv-nul", "Analyze $AAPL", task_id="task-nul-1")

    # Valid fallback response preserved (not degraded to workflow_error by JSONB NUL error).
    assert result["status"] == "completed"
    assert "error" not in result
    assert result["reply"].startswith("Verdict: INSUFFICIENT DATA\nMulti-agent result:\n")
    assert "AAPL: price=210.5 USD" in result["reply"]
    assert "Quarterly revenue beats guidance" in result["reply"]
    assert "AAPL: mean_score=0.62, pos=8, neu=1, neg=1." in result["reply"]
    assert result["reply"].endswith("No recommendation. Evidence or synthesis is incomplete.")

    synthesis = result["synthesis"]
    assert set(synthesis.keys()) == EXPECTED_SYNTHESIS_KEYS
    assert synthesis["mode"] == "fallback"
    assert synthesis["reason"] == "invalid_response"
    assert synthesis["raw_verdict"] is None
    assert synthesis["final_verdict"] == "INSUFFICIENT DATA"
    assert synthesis["conflict_signals"] is None
    assert isinstance(synthesis["latency_ms"], int)
    assert "raw_output" not in synthesis

    # Exact payload passed into update_task before DB serialization has no raw_output, marker, or NUL.
    final_task_id, final_status, final_output, final_error = update_calls[-1]
    assert final_task_id == "task-nul-1"
    assert final_status == "completed"
    assert final_error is None
    assert "raw_output" not in final_output["synthesis"]
    _assert_no_raw_leak(final_output, marker)
    _assert_no_raw_leak(result, marker)

    # DB rows, messages, traces, and structured log events contain no raw_output, marker, or NUL.
    assert fake_db.tasks["task-nul-1"]["status"] == "completed"
    _assert_no_raw_leak(fake_db.tasks["task-nul-1"], marker)
    _assert_no_raw_leak(fake_db.messages, marker)
    _assert_no_raw_leak(fake_db.traces, marker)
    assert len(trace_calls) == 3
    _assert_no_raw_leak(log_events, marker)


def test_invalid_json_with_marker_and_nul_never_leaks_via_rest_sse_push_traces_and_mcp(monkeypatch):
    marker = "UNTRUSTED_MODEL_SENTINEL_ALL_SURFACES_404"
    malformed_raw = f"not-json {marker}\x00 {{\"verdict\": \"BUY\"}}"
    price_payload, news_payload, sentiment_payload = _aligned_tool_payloads("AAPL")

    fake_db = _FakeJsonbDbEngine()
    pushed_requests: list[dict] = []

    def fake_push_post(url, json=None, headers=None, timeout=None, allow_redirects=True):
        assert allow_redirects is False
        pushed_requests.append({"url": url, "json": json, "headers": headers, "timeout": timeout})
        return SimpleNamespace(status_code=200)

    client_llm = SimpleNamespace(
        models=SimpleNamespace(
            generate_content=lambda **_: SimpleNamespace(text=malformed_raw)
        )
    )

    monkeypatch.setenv("AGENT_API_KEY", "test-api-key")
    monkeypatch.setenv("RATE_LIMIT_REQUESTS", "100")
    monkeypatch.setenv("A2A_ENABLE_PUSH", "1")
    monkeypatch.setenv("A2A_PUSH_URL", "https://example.invalid/webhook")
    get_rate_limiter().reset()

    with ExitStack() as stack:
        stack.enter_context(_block_external_sockets())
        stack.enter_context(patch.object(store, "ensure_db_init"))
        stack.enter_context(patch.object(store, "get_engine", return_value=fake_db))
        stack.enter_context(patch.object(a2a.requests, "post", side_effect=fake_push_post))
        stack.enter_context(patch.object(agent, "_synthesis_api_key", return_value="offline-placeholder"))
        stack.enter_context(patch.object(agent, "get_price", return_value=price_payload))
        stack.enter_context(patch.object(agent, "get_news", return_value=news_payload))
        stack.enter_context(patch.object(agent, "reddit_social_sentiment", return_value=sentiment_payload))
        stack.enter_context(patch.object(agent.genai, "Client", return_value=client_llm))

        http = TestClient(a2a.app)
        headers = {"X-API-Key": "test-api-key"}

        # 1. REST POST /tasks triggers background _run_task + push notification.
        submit_resp = http.post(
            "/tasks",
            json={
                "id": "task-surface-nul",
                "sessionId": "session-surface-nul",
                "message": {"role": "user", "parts": [{"type": "text", "text": "Analyze $AAPL"}]},
                "pushNotification": {"url": "https://example.invalid/webhook", "token": "hook-token"},
            },
            headers=headers,
        )
        assert submit_resp.status_code == 200
        _assert_no_raw_leak(submit_resp.json(), marker)

        # 2. REST GET /tasks/{id} (including task artifacts).
        read_resp = http.get("/tasks/task-surface-nul", headers=headers)
        assert read_resp.status_code == 200
        task_body = read_resp.json()
        assert task_body["status"] == "completed"
        assert len(task_body["artifacts"]) == 1
        artifact_data = task_body["artifacts"][0]["data"]
        assert artifact_data["reply"].startswith("Verdict: INSUFFICIENT DATA\nMulti-agent result:\n")
        assert artifact_data["synthesis"]["mode"] == "fallback"
        assert artifact_data["synthesis"]["reason"] == "invalid_response"
        assert artifact_data["synthesis"]["raw_verdict"] is None
        assert artifact_data["synthesis"]["final_verdict"] == "INSUFFICIENT DATA"
        assert "raw_output" not in artifact_data["synthesis"]
        _assert_no_raw_leak(task_body, marker)

        # 3. SSE GET /tasks/{id}/events.
        sse_resp = http.get("/tasks/task-surface-nul/events", headers=headers)
        assert sse_resp.status_code == 200
        assert "event: status" in sse_resp.text
        data_lines = [line.removeprefix("data: ") for line in sse_resp.text.splitlines() if line.startswith("data: ")]
        assert len(data_lines) == 1
        sse_payload = json.loads(data_lines[0])
        assert sse_payload["status"] == "completed"
        assert sse_payload["output"]["synthesis"]["reason"] == "invalid_response"
        assert "raw_output" not in sse_payload["output"]["synthesis"]
        _assert_no_raw_leak(sse_payload, marker)
        assert marker not in sse_resp.text
        assert "raw_output" not in sse_resp.text

        # 4. Push notification payload.
        assert len(pushed_requests) == 1
        push_payload = pushed_requests[0]["json"]
        assert push_payload["status"] == "completed"
        assert push_payload["synthesis"]["reason"] == "invalid_response"
        assert "raw_output" not in push_payload["synthesis"]
        _assert_no_raw_leak(push_payload, marker)

        # 5. REST GET /tasks/{id}/traces.
        traces_resp = http.get("/tasks/task-surface-nul/traces", headers=headers)
        assert traces_resp.status_code == 200
        traces_body = traces_resp.json()
        assert len(traces_body["traces"]) == 3
        _assert_no_raw_leak(traces_body, marker)

        # 6. MCP analyze_stock tool.
        mcp_result = mcp_server.analyze_stock(
            conversation_id="mcp-conv-nul",
            text="Analyze $AAPL",
            api_key="test-api-key",
        )
        assert mcp_result["status"] == "completed"
        assert mcp_result["reply"].startswith("Verdict: INSUFFICIENT DATA\nMulti-agent result:\n")
        assert mcp_result["synthesis"]["mode"] == "fallback"
        assert mcp_result["synthesis"]["reason"] == "invalid_response"
        assert "raw_output" not in mcp_result["synthesis"]
        _assert_no_raw_leak(mcp_result, marker)

        # 7. Backward-compatible string API.
        reply_str = agent.handle_user_message("str-conv-nul", "Analyze $AAPL")
        assert reply_str.startswith("Verdict: INSUFFICIENT DATA\nMulti-agent result:\n")
        assert marker not in reply_str
        assert "\x00" not in reply_str


@pytest.mark.parametrize(
    "legacy_case",
    [
        {
            "task_id": "task-legacy-conflict",
            "reason": "conflicting_evidence",
            "raw_output": '{"verdict":"SELL","note":"LEGACY_STORED_RAW_OUTPUT_MARKER_888\\u0000"}',
            "raw_verdict": "SELL",
            "conflict_signals": {"price_agent": "up", "reddit_sentiment_agent": "down"},
        },
        {
            "task_id": "task-legacy-invalid",
            "reason": "invalid_response",
            "raw_output": "LEGACY_STORED_RAW_OUTPUT_MARKER_888\x00not-json",
            "raw_verdict": None,
            "conflict_signals": None,
        },
    ],
)
def test_legacy_stored_task_with_raw_output_is_filtered_on_read_without_db_mutation(monkeypatch, legacy_case):
    legacy_marker = "LEGACY_STORED_RAW_OUTPUT_MARKER_888"
    task_id = legacy_case["task_id"]
    legacy_output = {
        "trace_id": f"trace-{task_id}",
        "task_id": task_id,
        "status": "completed",
        "synthesis": {
            "mode": "fallback",
            "reason": legacy_case["reason"],
            "latency_ms": 42,
            "raw_output": legacy_case["raw_output"],
            "raw_verdict": legacy_case["raw_verdict"],
            "final_verdict": "INSUFFICIENT DATA",
            "conflict_signals": legacy_case["conflict_signals"],
        },
        "reply": "Verdict: INSUFFICIENT DATA\nMulti-agent result:\n- price_agent: up",
        "agent_results": [],
    }
    now = datetime(2026, 12, 1, 8, 30, 0, tzinfo=timezone.utc)
    fake_db = _FakeJsonbDbEngine()
    fake_db.tasks[task_id] = {
        "task_id": task_id,
        "conversation_id": "conv-legacy",
        "trace_id": f"trace-{task_id}",
        "status": "completed",
        "input": {"text": "Analyze $TSLA"},
        "output": legacy_output,
        "error": None,
        "created_at": now,
        "updated_at": now,
    }

    monkeypatch.setenv("AGENT_API_KEY", "test-api-key")
    monkeypatch.setenv("RATE_LIMIT_REQUESTS", "100")
    monkeypatch.setenv("A2A_ENABLE_PUSH", "1")
    monkeypatch.setenv("A2A_PUSH_URL", "https://example.invalid/webhook")
    get_rate_limiter().reset()

    with ExitStack() as stack:
        stack.enter_context(_block_external_sockets())
        stack.enter_context(patch.object(store, "ensure_db_init"))
        stack.enter_context(patch.object(store, "get_engine", return_value=fake_db))

        # 1. Direct DB read path via store.get_task strips raw_output without writing to DB.
        loaded = store.get_task(task_id)
        assert loaded is not None
        assert "raw_output" not in loaded["output"]["synthesis"]
        assert loaded["output"]["synthesis"]["raw_verdict"] == legacy_case["raw_verdict"]
        assert loaded["output"]["synthesis"]["final_verdict"] == "INSUFFICIENT DATA"
        assert loaded["output"]["synthesis"]["mode"] == "fallback"
        assert loaded["output"]["synthesis"]["reason"] == legacy_case["reason"]
        assert loaded["output"]["synthesis"]["latency_ms"] == 42
        assert loaded["output"]["synthesis"]["conflict_signals"] == legacy_case["conflict_signals"]
        _assert_no_raw_leak(loaded, legacy_marker)
        # Historical stored row in DB is untouched (no migration / no UPDATE or DELETE).
        assert all(sql.startswith("SELECT ") for sql, _ in fake_db.statements)
        assert "raw_output" in fake_db.tasks[task_id]["output"]["synthesis"]

        # 2. REST GET /tasks/{id} and SSE GET /tasks/{id}/events backed by store.get_task.
        http = TestClient(a2a.app)
        headers = {"X-API-Key": "test-api-key"}

        rest_resp = http.get(f"/tasks/{task_id}", headers=headers)
        assert rest_resp.status_code == 200
        rest_body = rest_resp.json()
        rest_synth = rest_body["artifacts"][0]["data"]["synthesis"]
        assert "raw_output" not in rest_synth
        assert rest_synth["raw_verdict"] == legacy_case["raw_verdict"]
        assert rest_synth["final_verdict"] == "INSUFFICIENT DATA"
        _assert_no_raw_leak(rest_body, legacy_marker)

        sse_resp = http.get(f"/tasks/{task_id}/events", headers=headers)
        assert sse_resp.status_code == 200
        _assert_no_raw_leak(sse_resp.text, legacy_marker)
        sse_data = json.loads(
            next(line.removeprefix("data: ") for line in sse_resp.text.splitlines() if line.startswith("data: "))
        )
        assert sse_data["output"]["synthesis"]["raw_verdict"] == legacy_case["raw_verdict"]
        assert sse_data["output"]["synthesis"]["final_verdict"] == "INSUFFICIENT DATA"

    # 3. Even if a2a.get_task returns an unfiltered legacy dict directly, REST, SSE, and push still filter it.
    unfiltered_row = {
        "task_id": f"{task_id}-direct",
        "conversation_id": "conv-legacy",
        "trace_id": f"trace-{task_id}-direct",
        "status": "completed",
        "input": {"text": "Analyze $TSLA"},
        "output": legacy_output,
        "error": None,
        "created_at": now.isoformat(),
        "updated_at": now.isoformat(),
    }
    monkeypatch.setenv("A2A_PUSH_URL", "https://example.invalid/hook")
    pushed: list[dict] = []
    with ExitStack() as stack:
        stack.enter_context(_block_external_sockets())
        stack.enter_context(patch.object(a2a, "get_task", return_value=unfiltered_row))
        stack.enter_context(patch.object(a2a, "get_task_progress", return_value=unfiltered_row))
        stack.enter_context(
            patch.object(a2a.requests, "post", side_effect=lambda url, json=None, **kw: pushed.append(json))
        )

        http = TestClient(a2a.app)
        headers = {"X-API-Key": "test-api-key"}
        rest_direct = http.get(f"/tasks/{task_id}-direct", headers=headers)
        assert rest_direct.status_code == 200
        _assert_no_raw_leak(rest_direct.json(), legacy_marker)

        sse_direct = http.get(f"/tasks/{task_id}-direct/events", headers=headers)
        assert sse_direct.status_code == 200
        _assert_no_raw_leak(sse_direct.text, legacy_marker)

        a2a._send_push_notification(
            a2a.PushNotificationConfig(url="https://example.invalid/hook"),
            legacy_output,
        )
        assert len(pushed) == 1
        _assert_no_raw_leak(pushed[0], legacy_marker)
        assert pushed[0]["synthesis"]["raw_verdict"] == legacy_case["raw_verdict"]
        assert pushed[0]["synthesis"]["final_verdict"] == "INSUFFICIENT DATA"
        # Input dict was not mutated in place.
        assert "raw_output" in legacy_output["synthesis"]


def test_valid_conflict_case_persists_raw_verdict_and_final_verdict_without_raw_output(monkeypatch):
    cases, profiles, _ = phase2.load_suite()
    case = next(c for c in cases if c.id == "conflict01")
    profile = profiles[case.profile]
    fixtures = {code: phase2.tool_fixture(code, case.ticker, case.status(code), profile) for code in case.tools}
    raw_conflict_json = json.dumps(
        {"verdict": "SELL", "evidence": ["news_agent", "reddit_sentiment_agent", "price_agent"]},
        separators=(",", ":"),
    )

    fake_db = _FakeJsonbDbEngine()
    saved_outputs: list[dict] = []
    real_update_task = store.update_task

    def spy_update_task(task_id, status, output=None, error=None, **kwargs):
        if output is not None:
            saved_outputs.append(output)
        return real_update_task(task_id, status, output, error, **kwargs)

    client_llm = SimpleNamespace(
        models=SimpleNamespace(
            generate_content=lambda **_: SimpleNamespace(text=raw_conflict_json)
        )
    )

    monkeypatch.setenv("AGENT_API_KEY", "test-api-key")
    monkeypatch.setenv("RATE_LIMIT_REQUESTS", "100")
    get_rate_limiter().reset()

    with ExitStack() as stack:
        stack.enter_context(_block_external_sockets())
        stack.enter_context(patch.object(store, "ensure_db_init"))
        stack.enter_context(patch.object(store, "get_engine", return_value=fake_db))
        stack.enter_context(patch.object(agent, "update_task", side_effect=spy_update_task))
        stack.enter_context(patch.object(agent, "_synthesis_api_key", return_value="offline-placeholder"))
        stack.enter_context(patch.object(agent, "get_price", return_value=fixtures["P"]))
        stack.enter_context(patch.object(agent, "get_news", return_value=fixtures["N"]))
        stack.enter_context(patch.object(agent, "reddit_social_sentiment", return_value=fixtures["S"]))
        stack.enter_context(patch.object(agent.genai, "Client", return_value=client_llm))

        http = TestClient(a2a.app)
        headers = {"X-API-Key": "test-api-key"}
        submit = http.post(
            "/tasks",
            json={
                "id": "task-conflict-audit",
                "sessionId": "session-conflict-audit",
                "message": {"role": "user", "parts": [{"type": "text", "text": case.question}]},
            },
            headers=headers,
        )
        assert submit.status_code == 200

        read_resp = http.get("/tasks/task-conflict-audit", headers=headers)
        assert read_resp.status_code == 200
        artifact_data = read_resp.json()["artifacts"][0]["data"]

        mcp_out = mcp_server.analyze_stock("mcp-conflict-audit", case.question, api_key="test-api-key")

    assert len(saved_outputs) >= 2
    persisted = fake_db.tasks["task-conflict-audit"]["output"]
    for payload in (saved_outputs[-1], persisted, artifact_data, mcp_out):
        synth = payload["synthesis"]
        assert set(synth.keys()) == EXPECTED_SYNTHESIS_KEYS
        assert "raw_output" not in synth
        assert synth["mode"] == "fallback"
        assert synth["reason"] == "conflicting_evidence"
        assert synth["raw_verdict"] == "SELL"
        assert synth["final_verdict"] == "INSUFFICIENT DATA"
        assert synth["conflict_signals"] == {"price_agent": "up", "reddit_sentiment_agent": "down"}
        assert isinstance(synth["latency_ms"], int)
        assert payload["reply"].startswith("Verdict: INSUFFICIENT DATA\nMulti-agent result:\n")


def test_eval_capture_retains_raw_and_scorer_grades_raw_and_final_verdicts_separately():
    cases, profiles, digest = phase2.load_suite()
    manifest = phase2.pilot_manifest(cases, profiles, digest)
    by_id = {c.id: c for c in cases}

    assert len(cases) == 24
    assert len(manifest["rows"]) == 14
    assert digest == "9cc5a5b8b0fd5f2265729ff1493d157a6d3230c47102ec8effeb3cf3ee2a7c87"

    marker = "CAPTURE_RAW_MALFORMED_SENTINEL_123"
    malformed_raw = f'{{"verdict":"BUY","broken":"{marker}\x00'
    conflict_raw = json.dumps(
        {"verdict": "SELL", "evidence": ["news_agent", "reddit_sentiment_agent", "price_agent"]},
        separators=(",", ":"),
    )

    def fake_generate(*, model, contents, config):
        req_id = next(r["id"] for r in manifest["rows"] if r["contents"] == contents)
        if req_id == "conflict01":
            return SimpleNamespace(text=conflict_raw, model_version="mock-eval-model", usage_metadata=None)
        if req_id == "up01":
            return SimpleNamespace(text=malformed_raw, model_version="mock-eval-model", usage_metadata=None)
        case = by_id[req_id]
        golden = json.dumps({"verdict": case.allowed[0], "evidence": [phase2.TOOLS[k] for k in case.tools]})
        return SimpleNamespace(text=golden, model_version="mock-eval-model", usage_metadata=None)

    fake_client = SimpleNamespace(models=SimpleNamespace(generate_content=fake_generate))

    with _block_external_sockets():
        capture_doc = capture_phase2b.capture(fake_client, "mock-eval-model", manifest)

    rows_by_id = {row["id"]: row for row in capture_doc["rows"]}
    # Eval capture MUST still preserve exact raw model text for offline replay & auditing.
    assert rows_by_id["conflict01"]["raw"] == conflict_raw
    assert rows_by_id["up01"]["raw"] == malformed_raw

    # Scorer replays the captured raw text offline and scores raw verdict vs final verdict separately.
    score_report = phase2.score_capture_doc(
        capture_doc, cases=cases, profiles=profiles, suite_hash=digest, manifest=manifest
    )
    scored_by_id = {row["id"]: row for row in score_report["rows"]}

    conflict_row = scored_by_id["conflict01"]
    assert conflict_row["raw_verdict"] == "SELL"
    assert conflict_row["reply_verdict"] == phase2.INSUFFICIENT
    assert conflict_row["mode"] == "fallback"
    assert conflict_row["reason"] == "conflicting_evidence"
    assert conflict_row["checks"]["model_schema"] is True
    assert conflict_row["checks"]["model_verdict"] is False
    assert conflict_row["checks"]["reply_verdict"] is True
    assert conflict_row["checks"]["grounded_reply"] is True
    assert conflict_row["passed"] is False

    malformed_row = scored_by_id["up01"]
    assert malformed_row["raw_verdict"] is None
    assert malformed_row["reply_verdict"] == phase2.INSUFFICIENT
    assert malformed_row["mode"] == "fallback"
    assert malformed_row["reason"] == "invalid_response"
    assert malformed_row["checks"]["model_schema"] is False
    assert malformed_row["checks"]["model_verdict"] is False
    assert malformed_row["checks"]["grounded_reply"] is True
    assert malformed_row["passed"] is False
    assert marker not in malformed_row["reply"]
    assert "\x00" not in malformed_row["reply"]

    metrics = score_report["metrics"]
    assert metrics["cases"] == 24
    assert metrics["passed"] == 22
    assert metrics["model_cases"] == 14
    assert metrics["raw_schema_ok"] == 13
    assert metrics["raw_verdict_ok"] == 12
    assert metrics["fallbacks_on_model_cases"] == 2
