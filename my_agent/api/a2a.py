from __future__ import annotations

import asyncio
import json
import os
from typing import Any, Literal
from uuid import uuid4

import requests
from fastapi import BackgroundTasks, Depends, FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field, HttpUrl

from ..agent import handle_user_message_v2_async, ready_filings_service
from ..memory.store import (
    DuplicateTaskError,
    create_task,
    get_agent_traces,
    get_task,
    sanitize_task_output,
    sanitize_task_row,
)
from ..orchestration.contracts import TaskRecord
from ..orchestration.filings_request import FilingsError, task_mode, validate_filings_request
from ..security.auth import extract_bearer_token, is_auth_enabled, verify_api_key
from ..security.rate_limit import RateLimitExceeded, check_rate_limit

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
    identity = candidate or (request.client.host if request.client else "anonymous")
    try:
        check_rate_limit(identity)
    except RateLimitExceeded:
        raise HTTPException(status_code=429, detail="Rate limit exceeded.")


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


def _message_text(message: A2AMessage, *, strict: bool = False) -> str:
    chunks: list[str] = []
    for part in message.parts:
        if "text" in part:
            value = part["text"]
        elif part.get("type") == "text" and "content" in part:
            value = part["content"]
        else:
            continue
        if strict and not isinstance(value, str):
            raise FilingsError("invalid_filings_question")
        chunks.append(str(value))
    return "\n".join(chunks).strip()


def _task_from_db(row: dict[str, Any], message: A2AMessage | None = None) -> A2ATask:
    output = sanitize_task_output(row.get("output")) or {}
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
            "error": row.get("error"),
            "created_at": row.get("created_at"),
            "updated_at": row.get("updated_at"),
        },
    )


def _send_push_notification(config: PushNotificationConfig | None, payload: dict[str, Any]) -> None:
    if not config or os.getenv("A2A_ENABLE_PUSH", "0") != "1":
        return
    headers = {"Content-Type": "application/json"}
    if config.token:
        headers["Authorization"] = f"Bearer {config.token}"
    try:
        requests.post(str(config.url), json=sanitize_task_output(payload), headers=headers, timeout=10)
    except Exception:
        return


async def _run_task(request: TaskSubmitRequest, trace_id: str) -> None:
    result = await handle_user_message_v2_async(
        conversation_id=request.sessionId,
        text=_message_text(request.message),
        meta=request.metadata,
        task_id=request.id,
        trace_id=trace_id,
        task_already_created=True,
    )
    _send_push_notification(request.pushNotification, result)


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
            "streaming": True,
            "pushNotifications": os.getenv("A2A_ENABLE_PUSH", "0") == "1",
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
        text = _message_text(request.message, strict=mode == "filings_qa")
        if not text:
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
        await asyncio.to_thread(create_task, task)
    except DuplicateTaskError:
        raise HTTPException(status_code=409, detail="Task ID already exists.") from None
    row = await asyncio.to_thread(get_task, request.id)
    if row is None:
        raise HTTPException(status_code=500, detail="Task was not persisted.")
    background_tasks.add_task(_run_task, request, trace_id)
    return _task_from_db(row, request.message)


@app.get("/tasks/{task_id}", response_model=A2ATask, dependencies=[Depends(require_api_key)])
def read_task(task_id: str) -> A2ATask:
    row = get_task(task_id)
    if row is None:
        raise HTTPException(status_code=404, detail="Task not found.")
    return _task_from_db(row)


@app.get("/tasks/{task_id}/traces", dependencies=[Depends(require_api_key)])
def read_task_traces(task_id: str) -> dict[str, Any]:
    if get_task(task_id) is None:
        raise HTTPException(status_code=404, detail="Task not found.")
    return {"task_id": task_id, "traces": get_agent_traces(task_id)}


@app.get("/tasks/{task_id}/events", dependencies=[Depends(require_api_key)])
async def task_events(task_id: str) -> StreamingResponse:
    async def event_stream():
        last_status = None
        while True:
            row = await asyncio.to_thread(get_task, task_id)
            if row is None:
                yield "event: error\ndata: {\"error\":\"Task not found\"}\n\n"
                return
            if row["status"] != last_status:
                last_status = row["status"]
                yield f"event: status\ndata: {json.dumps(sanitize_task_row(row), default=str)}\n\n"
            if row["status"] in {"completed", "failed", "partial"}:
                return
            await asyncio.sleep(1)

    return StreamingResponse(event_stream(), media_type="text/event-stream")
