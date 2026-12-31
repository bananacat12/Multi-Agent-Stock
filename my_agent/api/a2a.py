from __future__ import annotations

import asyncio
import json
import os
from datetime import datetime, timezone
from threading import Lock
from urllib.parse import urlsplit
from typing import Any, Literal
from uuid import uuid4

import requests
from fastapi import BackgroundTasks, Depends, FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field, HttpUrl

from ..agent import handle_user_message_v2_async, ready_filings_service
from ..db.worker import StorageBusy, run_db, run_progress
from ..memory.store import (
    DuplicateTaskError,
    create_task,
    get_trace_progress,
    get_task_progress,
    recover_stale_task,
    update_task,
    get_task,
    sanitize_task_output,
    sanitize_task_row,
)
from ..orchestration.contracts import TaskRecord
from ..orchestration.filings_request import FilingsError, task_mode, validate_filings_request
from ..security.auth import extract_bearer_token, is_auth_enabled, verify_api_key
from ..security.client_identity import anonymous_peer
from ..observability.tracing import get_logger
from ..orchestration.planner import sanitize_user_text
from ..security.rate_limit import RateLimitExceeded, check_rate_limit, int_setting, rate_limit_window_seconds

app = FastAPI(
    title="Stock Advisor A2A Server",
    version="0.1.0",
    description="A2A-compatible HTTP facade for the production-lite stock advisor multi-agent workflow.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.middleware("http")
async def add_cors_to_errors(request: Request, call_next):
    response = await call_next(request)
    response.headers["Access-Control-Allow-Origin"] = "*"
    response.headers["Access-Control-Allow-Headers"] = "*"
    response.headers["Access-Control-Allow-Methods"] = "*"
    return response


def require_api_key(
    request: Request,
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
    authorization: str | None = Header(default=None),
) -> None:
    candidate = x_api_key or extract_bearer_token(authorization)
    if not verify_api_key(candidate):
        raise HTTPException(status_code=401, detail="Invalid or missing API key.")
    identity = "authenticated" if is_auth_enabled() else f"anonymous:{anonymous_peer(request)}"
    request.state.client_identity = identity
    route = request.scope["route"].path
    category = "sse" if route.endswith("/events") else "tasks" if request.method == "POST" else "poll"
    try:
        check_rate_limit(identity, category)
    except RateLimitExceeded:
        raise HTTPException(429, "Rate limit exceeded.", headers={"Retry-After": str(rate_limit_window_seconds())}) from None


class A2AMessage(BaseModel):
    role: Literal["user", "agent"] = "user"
    parts: list[dict[str, Any]]


class PushNotificationConfig(BaseModel):
    url: HttpUrl
    token: str | None = None


class TaskSubmitRequest(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid4()))
    sessionId: str
    message: A2AMessage
    metadata: dict[str, Any] = Field(default_factory=dict)
    pushNotification: PushNotificationConfig | None = None


class A2ATask(BaseModel):
    id: str
    sessionId: str
    message: A2AMessage
    status: Literal["submitted", "working", "completed", "failed", "partial"]
    artifacts: list[dict[str, Any]] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


def _message_text(message: A2AMessage, *, invalid_text_code: str | None = None) -> str:
    chunks: list[str] = []
    for part in message.parts:
        if "text" in part:
            value = part["text"]
        elif part.get("type") == "text" and "content" in part:
            value = part["content"]
        else:
            continue
        if invalid_text_code and not isinstance(value, str):
            raise FilingsError(invalid_text_code)
        chunks.append(str(value))
    return "\n".join(chunks)


def _task_from_db(row: dict[str, Any], message: A2AMessage | None = None) -> A2ATask:
    output = _public_output(row.get("output"))
    input_payload = row.get("input") or {}
    msg = message or A2AMessage(role="user", parts=[{"type": "text", "text": input_payload.get("text", "")}])
    msg = A2AMessage(role=msg.role, parts=sanitize_task_output(msg.parts))
    artifacts = []
    if output:
        artifacts.append({"type": "json", "name": "result", "data": output})
    return A2ATask(
        id=row["task_id"],
        sessionId=row["conversation_id"],
        message=msg,
        status=row["status"],
        artifacts=artifacts,
        metadata={
            "trace_id": row["trace_id"],
            "error": _public_error(row.get("error")),
            "created_at": row.get("created_at"),
            "updated_at": row.get("updated_at"),
        },
    )


def _push_destination() -> str | None:
    if os.getenv("A2A_ENABLE_PUSH", "0") != "1":
        return None
    try:
        url = HttpUrl(os.getenv("A2A_PUSH_URL", ""))
        target = urlsplit(str(url))
        if (target.scheme == "https" and target.username is None and target.password is None
                and target.port in (None, 443) and not (target.query or target.fragment)):
            return str(url)
    except ValueError:
        pass
    return None


def _send_push_notification(config: PushNotificationConfig | None, payload: dict[str, Any]) -> None:
    if not config or str(config.url) != _push_destination():
        return
    headers = {"Content-Type": "application/json"}
    if config.token:
        headers["Authorization"] = f"Bearer {config.token}"
    try:
        requests.post(str(config.url), json=sanitize_task_output(payload), headers=headers, timeout=10, allow_redirects=False)
    except Exception:
        return


async def _run_task(request: TaskSubmitRequest, trace_id: str, accepted_facts: dict[str, str]) -> None:
    try:
        async with asyncio.timeout(55):
            result = await handle_user_message_v2_async(
                conversation_id=request.sessionId,
                text=_message_text(request.message),
                meta=request.metadata,
                task_id=request.id,
                trace_id=trace_id,
                task_already_created=True,
                accepted_facts=accepted_facts,
            )
        await asyncio.to_thread(_send_push_notification, request.pushNotification, result)
    except (asyncio.CancelledError, Exception) as exc:
        error = "task_timeout" if isinstance(exc, TimeoutError) else "workflow_error"
        try:
            await run_db(update_task, request.id, "failed", error=error, trace_id=trace_id, allow_submitted=True)
        except Exception:
            get_logger().warning("task_finalization_failed")
        if isinstance(exc, asyncio.CancelledError):
            raise


@app.get("/.well-known/agent.json")
async def agent_card() -> dict[str, Any]:
    skills = [
        {"id": "price", "name": "Stock price and technical indicators"},
        {"id": "news", "name": "Recent financial news"},
        {"id": "sentiment", "name": "Reddit social sentiment"},
    ]
    try:
        await ready_filings_service()
    except FilingsError:
        pass
    else:
        skills.append({"id": "filings_qa", "name": "Hỏi báo cáo SEC (MD&A)"})
    return {
        "name": "stock-advisor-root-agent",
        "version": "0.1.0",
        "description": "Coordinates price, financial news, and Reddit sentiment subagents for stock analysis.",
        "url": os.getenv("A2A_PUBLIC_URL", "http://localhost:8000"),
        "capabilities": {
            "streaming": _sse_enabled(),
            "pushNotifications": _push_destination() is not None,
            "authenticated": is_auth_enabled(),
        },
        "skills": skills,
        "defaultInputModes": ["text/plain", "application/json"],
        "defaultOutputModes": ["text/plain", "application/json"],
    }


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/tasks", response_model=A2ATask, dependencies=[Depends(require_api_key)])
async def submit_task(request: TaskSubmitRequest, background_tasks: BackgroundTasks) -> A2ATask:
    try:
        mode = task_mode(request.metadata)
        invalid_text_code = "invalid_filings_question" if mode == "filings_qa" else "invalid_market_text"
        text = _message_text(request.message, invalid_text_code=invalid_text_code)
        if not text.strip():
            raise HTTPException(status_code=400, detail="Task message must contain text.")
        if mode == "filings_qa":
            text, metadata = validate_filings_request(text, request.metadata)
            if "pushNotification" in request.model_fields_set:
                raise FilingsError("filings_push_unsupported")
            await ready_filings_service()
            request.metadata = metadata.model_dump(exclude_none=True, exclude_unset=True)
            filters = metadata.validated_filters()
            if filters:
                request.metadata["filters"] = filters
            request.message = A2AMessage(role="user", parts=[{"type": "text", "text": text}])
        else:
            sanitize_user_text(text).encode("utf-8")
    except ValueError:
        raise HTTPException(422, "invalid_market_text") from None
    except FilingsError as exc:
        detail = str(exc)
        status_code = {
            "filings_question_required": 400, "filings_disabled": 503, "filings_unavailable": 503,
        }.get(detail, 422)
        raise HTTPException(status_code=status_code, detail=detail) from None
    trace_id = str(uuid4())
    task = TaskRecord(
        task_id=request.id,
        trace_id=trace_id,
        conversation_id=request.sessionId,
        status="submitted",
        input={"text": text, "metadata": request.metadata},
    )
    try:
        accepted_facts = await run_db(create_task, task)
    except DuplicateTaskError:
        raise HTTPException(status_code=409, detail="Task ID already exists.") from None
    except Exception:
        get_logger().warning("task_create_failed")
        raise HTTPException(503, "storage_unavailable") from None
    row = task.model_dump(mode="json")
    background_tasks.add_task(_run_task, request, trace_id, accepted_facts)
    return _task_from_db(row, request.message)


_TERMINAL = {"completed", "failed", "partial"}
_AGENTS = {"price_agent", "news_agent", "reddit_sentiment_agent", "filings_qa"}
_ERRORS = {"workflow_error", "task_timeout", "task_expired", "filings_unavailable",
           "filings_timeout", "filings_busy", "filings_disabled", "tool_timeout", "tool_execution_error"}
_SSE_POLL_INTERVAL_SECONDS = 0.85
_slots_lock = Lock()
_slots: dict[str, int] = {}
_slot_count = 0


def _public_error(error: Any) -> str | None:
    if error is None:
        return None
    return error if isinstance(error, str) and error in _ERRORS else "task_failed"


def _public_output(output: Any) -> dict:
    if not isinstance(output, dict):
        return {}
    fields = {"task_id", "trace_id", "status", "synthesis", "reply", "agent_results",
              "resolved_ticker", "planned_agents", "data", "error"}
    public = sanitize_task_output({key: value for key, value in output.items() if key in fields})
    if "error" in public:
        public["error"] = _public_error(public["error"])
    results = public.get("agent_results")
    if isinstance(results, list):
        for result in results:
            if isinstance(result, dict) and "error" in result:
                result["error"] = _public_error(result["error"])
    return public


def _sse_enabled() -> bool:
    return os.getenv("SSE_ENABLED", "1") == "1"


def _acquire_slot(identity: str) -> None:
    global _slot_count
    with _slots_lock:
        count = _slots.get(identity, 0)
        if (_slot_count >= int_setting("SSE_MAX_CONCURRENT", 20, 1, 100)
                or count >= int_setting("SSE_MAX_PER_CLIENT", 3, 1, 20)):
            raise HTTPException(429, "stream_capacity", headers={"Retry-After": "2"})
        _slots[identity] = count + 1
        _slot_count += 1
        get_logger().info("sse_slot_acquired", extra={"active_sse_slots": _slot_count})


class _TaskStream(StreamingResponse):
    def __init__(self, iterator, identity: str):
        super().__init__(iterator, media_type="text/event-stream",
                         headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
        self.identity = identity

    async def __call__(self, scope, receive, send):
        global _slot_count
        try:
            _acquire_slot(self.identity)
        except HTTPException as exc:
            await JSONResponse({"detail": exc.detail}, status_code=exc.status_code, headers=exc.headers)(scope, receive, send)
            return
        try:
            await super().__call__(scope, receive, send)
        finally:
            try:
                await self.body_iterator.aclose()
            finally:
                with _slots_lock:
                    _slot_count -= 1
                    remaining = _slots[self.identity] - 1
                    if remaining:
                        _slots[self.identity] = remaining
                    else:
                        del _slots[self.identity]
                    get_logger().info("sse_slot_released", extra={"active_sse_slots": _slot_count})


async def _read_live(loader, task_id: str, execute=run_db):
    row = await execute(loader, task_id)
    if row and row["status"] not in _TERMINAL and row.get("updated_at"):
        updated = row["updated_at"]
        if isinstance(updated, str):
            updated = datetime.fromisoformat(updated)
        stale = int_setting("TASK_STALE_TIMEOUT_SECONDS", 120, 80, 3600)
        if updated.tzinfo and (datetime.now(timezone.utc) - updated).total_seconds() > stale:
            await run_db(recover_stale_task, task_id, stale)
            row = await execute(loader, task_id)
    return row


@app.get("/tasks/{task_id}", response_model=A2ATask, dependencies=[Depends(require_api_key)])
async def read_task(task_id: str) -> A2ATask:
    try:
        row = await _read_live(get_task, task_id)
    except Exception:
        get_logger().warning("task_read_failed")
        raise HTTPException(503, "storage_unavailable") from None
    if row is None:
        raise HTTPException(404, "Task not found.")
    return _task_from_db(row)


def _public_trace(trace: dict, task_id: str) -> dict | None:
    name, status = trace.get("agent_name"), trace.get("status")
    if not isinstance(name, str) or name not in _AGENTS or status not in ("success", "error", "partial", "skipped"):
        return None
    latency = trace.get("latency_ms")
    created_at = trace.get("created_at")
    if isinstance(created_at, str):
        try:
            created_at = datetime.fromisoformat(created_at)
        except ValueError:
            created_at = None
    return {"task_id": task_id, "agent_name": name, "status": status,
            "latency_ms": latency if type(latency) is int and latency >= 0 else None,
            "created_at": created_at.isoformat() if isinstance(created_at, datetime) else None}


@app.get("/tasks/{task_id}/traces", dependencies=[Depends(require_api_key)])
async def read_task_traces(task_id: str) -> dict[str, Any]:
    try:
        row = await run_db(get_task_progress, task_id)
        traces = await run_db(get_trace_progress, task_id) if row else []
    except Exception:
        get_logger().warning("trace_read_failed")
        raise HTTPException(503, "storage_unavailable") from None
    if row is None:
        raise HTTPException(404, "Task not found.")
    return {"task_id": task_id, "traces": [event for trace in traces if (event := _public_trace(trace, task_id))]}


def _event(kind: str, payload: dict) -> str:
    return f"event: {kind}\ndata: {json.dumps(payload, default=str)}\n\n"


async def _events(task_id: str, duration: float, interval: float):
    last_status = None
    seen_ids = set()
    observed_agents = set()
    deadline = asyncio.get_running_loop().time() + duration

    async def bounded(func, *args):
        async with asyncio.timeout_at(deadline):
            return await func(*args)

    try:
        while True:
            try:
                progress = await bounded(_read_live, get_task_progress, task_id, run_progress)
            except StorageBusy:
                await bounded(asyncio.sleep, interval)
                continue
            if progress is None:
                yield _event("error", {"error": "task_not_found"})
                return
            status = progress["status"]
            terminal = status in _TERMINAL
            if status != last_status and not terminal:
                plan = progress.get("planned_agents")
                planned = [name for name in plan if isinstance(name, str) and name in _AGENTS] if isinstance(plan, list) else []
                yield _event("status", {"task_id": task_id, "status": status, "planned_agents": planned})
            if last_status is not None or not terminal:
                try:
                    traces = await bounded(run_progress, get_trace_progress, task_id)
                except Exception:
                    get_logger().warning("trace_read_failed")
                    traces = []
                for trace in traces:
                    trace_id = trace["id"]
                    if trace_id in seen_ids:
                        continue
                    seen_ids.add(trace_id)
                    event = _public_trace(trace, task_id)
                    if event:
                        observed_agents.add(event["agent_name"])
                        yield _event("agent", event)
            if terminal:
                try:
                    row = await bounded(run_progress, get_task, task_id)
                except StorageBusy:
                    await bounded(asyncio.sleep, interval)
                    continue
                if row is None:
                    yield _event("error", {"error": "task_not_found"})
                    return
                output = _public_output(sanitize_task_row(row).get("output"))
                if last_status is not None:
                    results = output.get("agent_results")
                    for result in results if isinstance(results, list) else []:
                        if isinstance(result, dict) and (event := _public_trace(result, task_id)):
                            if event["agent_name"] not in observed_agents:
                                observed_agents.add(event["agent_name"])
                                yield _event("agent", event)
                yield _event("status", {"task_id": task_id, "status": row["status"], "output": output,
                                        "trace_id": row["trace_id"], "error": _public_error(row.get("error"))})
                return
            last_status = status
            await bounded(asyncio.sleep, interval)
    except TimeoutError:
        yield _event("error", {"error": "stream_timeout"})
    except Exception:
        get_logger().warning("stream_read_failed")
        yield _event("error", {"error": "storage_unavailable"})


@app.get("/tasks/{task_id}/events", dependencies=[Depends(require_api_key)])
async def task_events(task_id: str, request: Request) -> StreamingResponse:
    if not _sse_enabled():
        raise HTTPException(503, "stream_disabled")
    identity = request.state.client_identity
    duration = int_setting("SSE_MAX_DURATION_SECONDS", 60, 1, 120)
    interval = int_setting("SSE_POLL_INTERVAL_MS", round(_SSE_POLL_INTERVAL_SECONDS * 1000), 10, 5000) / 1000
    return _TaskStream(_events(task_id, duration, interval), identity)
