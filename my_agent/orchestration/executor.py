from __future__ import annotations

import asyncio
import json
import time
from threading import Lock
from dataclasses import dataclass, field
from typing import Any

from .contracts import AgentRequest, AgentResponse
from .resilience import sanitize_telemetry
from ..db.worker import run_db
from ..memory.store import save_agent_trace
from ..observability.tracing import log_agent_event


@dataclass
class CircuitBreaker:
    failure_threshold: int = 3
    reset_after_s: float = 60.0
    failures: dict[str, int] = field(default_factory=dict)
    opened_at: dict[str, float] = field(default_factory=dict)

    lock: Any = field(default_factory=Lock)

    def allow(self, agent_name: str) -> bool:
        with self.lock:
            opened = self.opened_at.get(agent_name)
            if opened is None:
                return True
            if time.monotonic() - opened >= self.reset_after_s:
                self.opened_at[agent_name] = time.monotonic()
                return True
            return False

    def record_success(self, agent_name: str) -> None:
        with self.lock:
            self.failures.pop(agent_name, None)
            self.opened_at.pop(agent_name, None)

    def record_failure(self, agent_name: str) -> None:
        with self.lock:
            count = min(self.failures.get(agent_name, 0) + 1, self.failure_threshold)
            self.failures[agent_name] = count
            if count >= self.failure_threshold:
                self.opened_at[agent_name] = time.monotonic()

    def reset(self) -> None:
        with self.lock:
            self.failures.clear()
            self.opened_at.clear()


market_breaker = CircuitBreaker()


class AgentExecutor:
    def __init__(
        self,
        agents: dict[str, Any],
        max_steps: int = 3,
        max_retries: int = 2,
        breaker: CircuitBreaker | None = None,
    ) -> None:
        self.agents = agents
        self.max_steps = max_steps
        self.max_retries = max_retries
        self.breaker = breaker or CircuitBreaker()

    async def execute(self, requests: list[AgentRequest]) -> list[AgentResponse]:
        if len(requests) > self.max_steps:
            requests = requests[: self.max_steps]
        return await asyncio.gather(*(self._execute_one(req) for req in requests))

    async def _execute_one(self, request: AgentRequest) -> AgentResponse:
        started = time.perf_counter()
        agent_name = request.agent_name
        if not self.breaker.allow(agent_name):
            breaker_data = {
                "telemetry": sanitize_telemetry({
                    "provider_used": "none",
                    "cache_hit": False,
                    "fallback_reason": "circuit_open",
                    "data_age": None,
                })
            }
            response = self._response(request, "error", breaker_data, "Circuit breaker is open.", started)
            await self._record_trace(request, response)
            return response

        last_error: str | None = None
        for attempt in range(self.max_retries + 1):
            try:
                agent = self.agents[agent_name]
                result = await asyncio.wait_for(
                    self._run_agent(agent, request),
                    timeout=request.timeout_s,
                )
                data = self._extract_result(result)
                tool = data.get("tool_result")
                status = "success" if tool is None else tool.get("status")
                if status not in ("success", "partial"):
                    # Providers can fail without raising. Do not retry a structured error
                    # or expose provider messages that might include credentials.
                    self.breaker.record_failure(agent_name)
                    error_data = (
                        {"telemetry": sanitize_telemetry(data.get("telemetry"))}
                        if isinstance(data, dict) and "telemetry" in data
                        else {}
                    )
                    response = self._response(request, "error", error_data, "Tool unavailable", started)
                else:
                    self.breaker.record_success(agent_name)
                    response = self._response(request, status, data, None, started)
                await self._record_trace(request, response)
                return response
            except Exception as exc:
                last_error = "tool_timeout" if isinstance(exc, TimeoutError) else "tool_execution_error"
                if attempt < self.max_retries:
                    await asyncio.sleep(min(2**attempt, 8))

        self.breaker.record_failure(agent_name)
        response = self._response(request, "error", {}, last_error or "Unknown agent failure.", started)
        await self._record_trace(request, response)
        return response

    async def _run_agent(self, agent: Any, request: AgentRequest) -> Any:
        message = json.dumps(request.payload, ensure_ascii=False)
        if callable(agent):
            return await asyncio.to_thread(agent, request.payload)
        if hasattr(agent, "run"):
            return await asyncio.to_thread(agent.run, message)
        raise TypeError(
            f"{request.agent_name} does not expose a direct run(payload) interface. "
            "ADK Agent.run_async requires an InvocationContext and must be wrapped before use."
        )

    def _extract_result(self, result: Any) -> dict[str, Any]:
        if hasattr(result, "text"):
            return {"text": result.text}
        if isinstance(result, dict):
            return result
        return {"text": str(result)}

    def _response(
        self,
        request: AgentRequest,
        status: str,
        data: dict[str, Any],
        error: str | None,
        started: float,
    ) -> AgentResponse:
        return AgentResponse(
            request_id=request.request_id,
            trace_id=request.trace_id,
            task_id=request.task_id,
            conversation_id=request.conversation_id,
            agent_name=request.agent_name,
            status=status,  # type: ignore[arg-type]
            data=data,
            error=error,
            latency_ms=int((time.perf_counter() - started) * 1000),
        )

    async def _record_trace(self, request: AgentRequest, response: AgentResponse) -> None:
        extra = (
            sanitize_telemetry(response.data.get("telemetry"))
            if isinstance(response.data, dict) and "telemetry" in response.data
            else None
        )
        log_agent_event(
            request.trace_id,
            request.task_id,
            request.agent_name,
            response.status,
            response.latency_ms,
            extra=extra,
        )
        try:
            await run_db(save_agent_trace, request, response)
        except Exception:
            log_agent_event(request.trace_id, request.task_id, "storage", "trace_write_failed")
