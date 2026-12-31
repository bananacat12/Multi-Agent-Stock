from __future__ import annotations

import json
from threading import Lock
from typing import Any

from sqlalchemy import text

from ..db.core import get_engine, init_db
from ..orchestration.planner import extract_ticker, sanitize_user_text
from ..orchestration.contracts import AgentRequest, AgentResponse, TaskRecord, model_to_dict

_db_initialized = False
_db_init_lock = Lock()


class DuplicateTaskError(Exception):
    pass


def ensure_db_init() -> None:
    global _db_initialized
    with _db_init_lock:
        if not _db_initialized:
            init_db()
            _db_initialized = True


def _json(value: Any) -> str:
    return json.dumps(value or {}, ensure_ascii=True, default=str)


def sanitize_task_output(output: Any) -> Any:
    """Return a copy of task output without legacy/untrusted raw_output fields."""
    if isinstance(output, dict):
        return {key: sanitize_task_output(value) for key, value in output.items() if key != "raw_output"}
    if isinstance(output, list):
        return [sanitize_task_output(value) for value in output]
    return output


def sanitize_task_row(row: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of a task record dict with its output sanitized for external reads."""
    return sanitize_task_output(row)


def _truncate(content: str, limit: int = 1000) -> str:
    if len(content) <= limit:
        return content
    return content[:limit] + "... [TRUNCATED]"


def save_message(session_id: str, role: str, content: str, meta: dict[str, Any] | None = None) -> None:
    ensure_db_init()
    with get_engine().begin() as conn:
        conn.execute(
            text(
                """INSERT INTO messages(session_id, role, content, meta)
                   VALUES (:s, :r, :c, CAST(:m AS JSONB))"""
            ),
            {"s": session_id, "r": role, "c": content, "m": _json(meta)},
        )


def get_history(session_id: str, limit: int = 20) -> list[dict[str, Any]]:
    ensure_db_init()
    with get_engine().begin() as conn:
        rows = conn.execute(
            text(
                """SELECT role, content, meta, created_at
                   FROM messages
                   WHERE session_id = :s
                   ORDER BY id DESC
                   LIMIT :lim"""
            ),
            {"s": session_id, "lim": limit},
        ).all()
    formatted: list[dict[str, Any]] = []
    for row in reversed(rows):
        formatted.append(
            {
                "role": row[0],
                "content": _truncate(row[1]),
                "meta": row[2],
                "created_at": row[3].isoformat(),
            }
        )
    return formatted


def build_context(conversation_id: str, limit: int = 5) -> dict[str, Any]:
    return {
        "history": get_history(conversation_id, limit=limit),
        "facts": get_facts(conversation_id),
    }


def clear_session(session_id: str) -> None:
    ensure_db_init()
    with get_engine().begin() as conn:
        conn.execute(text("DELETE FROM messages WHERE session_id=:s"), {"s": session_id})
        conn.execute(text("DELETE FROM facts WHERE session_id=:s"), {"s": session_id})
        conn.execute(text("DELETE FROM tasks WHERE conversation_id=:s"), {"s": session_id})


def upsert_fact(session_id: str, k: str, v: str) -> None:
    ensure_db_init()
    with get_engine().begin() as conn:
        conn.execute(
            text(
                """INSERT INTO facts(session_id,k,v)
                   VALUES (:s,:k,:v)
                   ON CONFLICT (session_id,k)
                   DO UPDATE SET v=EXCLUDED.v, updated_at=NOW()"""
            ),
            {"s": session_id, "k": k, "v": v},
        )


def get_facts(session_id: str) -> dict[str, str]:
    ensure_db_init()
    with get_engine().begin() as conn:
        rows = conn.execute(text("SELECT k,v FROM facts WHERE session_id=:s"), {"s": session_id}).all()
    return {k: v for k, v in rows}


def create_task(task: TaskRecord) -> dict[str, str]:
    metadata = task.input.get("metadata", task.input.get("meta", {}))
    market = metadata.get("mode", "market") == "market"
    symbol = extract_ticker(sanitize_user_text(task.input.get("text", ""))) if market else None
    session = {"s": task.conversation_id}
    ensure_db_init()
    with get_engine().begin() as conn:
        if market:
            # Serialize acceptance only. Provider execution never holds this lock.
            conn.execute(text("SELECT pg_advisory_xact_lock(hashtextextended(:s, 0))"), session)
        inserted = conn.execute(
            text(
                """INSERT INTO tasks(task_id, conversation_id, trace_id, status, input, output, error)
                   VALUES (:task_id, :conversation_id, :trace_id, :status, CAST(:input AS JSONB),
                           CAST(:output AS JSONB), :error)
                   ON CONFLICT (task_id) DO NOTHING
                   RETURNING task_id"""
            ),
            {
                "task_id": task.task_id,
                "conversation_id": task.conversation_id,
                "trace_id": task.trace_id,
                "status": task.status,
                "input": _json(sanitize_task_output(task.input)),
                "output": _json(sanitize_task_output(task.output)),
                "error": task.error,
            },
        ).first()
        if inserted is None:
            raise DuplicateTaskError(task.task_id)
        if not market:
            return {}
        if symbol:
            conn.execute(
                text("""INSERT INTO facts(session_id,k,v) VALUES (:s,'ticker',:symbol)
                        ON CONFLICT (session_id,k) DO UPDATE SET v=EXCLUDED.v, updated_at=NOW()"""),
                {**session, "symbol": symbol},
            )
            return {"ticker": symbol}
        ticker = conn.execute(
            text("SELECT v FROM facts WHERE session_id=:s AND k='ticker'"), session,
        ).scalar()
        return {"ticker": ticker} if ticker else {}


def update_task(
    task_id: str, status: str, output: dict[str, Any] | None = None, error: str | None = None,
    *, trace_id: str | None = None, allow_submitted: bool = False, filings_audit: dict[str, Any] | None = None,
) -> None:
    ensure_db_init()
    with get_engine().begin() as conn:
        params = {"task_id": task_id, "status": status, "output": _json(sanitize_task_output(output)),
                  "error": error, "trace_id": trace_id}
        sql = """UPDATE tasks
                 SET status=:status, output=CAST(:output AS JSONB), error=:error, updated_at=NOW()
                 WHERE task_id=:task_id"""
        if trace_id is not None:
            params["previous"] = "submitted" if status == "working" else "working"
            sql += " AND trace_id=:trace_id AND (status=:previous"
            if allow_submitted and status == "failed":
                sql += " OR status='submitted'"
            sql += ")"
        result = conn.execute(text(sql), params)
        if filings_audit is not None and result.rowcount:
            conn.execute(
                text("""INSERT INTO agent_traces(trace_id, task_id, agent_name, input, output,
                                                status, latency_ms, error)
                        VALUES (:trace_id, :task_id, 'filings_qa', '{}'::jsonb, CAST(:audit AS JSONB),
                                :trace_status, :latency_ms, :error)"""),
                {**params, "audit": _json(sanitize_task_output(filings_audit)),
                 "trace_status": "error" if error else "success",
                 "latency_ms": filings_audit["latency_ms"]},
            )


def get_task(task_id: str) -> dict[str, Any] | None:
    ensure_db_init()
    with get_engine().begin() as conn:
        row = conn.execute(
            text(
                """SELECT task_id, conversation_id, trace_id, status, input, output, error, created_at, updated_at
                   FROM tasks
                   WHERE task_id=:task_id"""
            ),
            {"task_id": task_id},
        ).first()
    if row is None:
        return None
    return {
        "task_id": row[0],
        "conversation_id": row[1],
        "trace_id": row[2],
        "status": row[3],
        "input": sanitize_task_output(row[4]),
        "output": sanitize_task_output(row[5]),
        "error": row[6],
        "created_at": row[7].isoformat(),
        "updated_at": row[8].isoformat(),
    }


def get_agent_traces(task_id: str) -> list[dict[str, Any]]:
    ensure_db_init()
    with get_engine().begin() as conn:
        rows = conn.execute(
            text(
                """SELECT trace_id, task_id, agent_name, input, output, status, latency_ms, token_count, cost_usd, error, created_at
                   FROM agent_traces
                   WHERE task_id=:task_id
                   ORDER BY id ASC"""
            ),
            {"task_id": task_id},
        ).all()
    return [
        {
            "trace_id": row[0],
            "task_id": row[1],
            "agent_name": row[2],
            "input": sanitize_task_output(row[3]),
            "output": sanitize_task_output(row[4]),
            "status": row[5],
            "latency_ms": row[6],
            "token_count": row[7],
            "cost_usd": float(row[8]) if row[8] is not None else None,
            "error": row[9],
            "created_at": row[10].isoformat(),
        }
        for row in rows
    ]


def save_agent_trace(request: AgentRequest, response: AgentResponse) -> None:
    ensure_db_init()
    with get_engine().begin() as conn:
        conn.execute(
            text(
                """INSERT INTO agent_traces(
                     trace_id, task_id, agent_name, input, output, status,
                     latency_ms, token_count, cost_usd, error
                   )
                   VALUES (
                     :trace_id, :task_id, :agent_name, CAST(:input AS JSONB),
                     CAST(:output AS JSONB), :status, :latency_ms,
                     :token_count, :cost_usd, :error
                   )"""
            ),
            {
                "trace_id": response.trace_id,
                "task_id": response.task_id,
                "agent_name": response.agent_name,
                "input": _json(sanitize_task_output(model_to_dict(request))),
                "output": _json(sanitize_task_output(model_to_dict(response))),
                "status": response.status,
                "latency_ms": response.latency_ms,
                "token_count": response.token_count,
                "cost_usd": response.cost_usd,
                "error": response.error,
            },
        )


def recover_stale_task(task_id: str, seconds: int) -> None:
    ensure_db_init()
    with get_engine().begin() as conn:
        conn.execute(
            text("""UPDATE tasks SET status='failed', error='task_expired', output='{}'::jsonb, updated_at=NOW()
                    WHERE task_id=:task AND status IN ('working','submitted')
                      AND updated_at < NOW() - make_interval(secs => :seconds)"""),
            {"task": task_id, "seconds": seconds},
        )


def get_task_progress(task_id: str) -> dict[str, Any] | None:
    ensure_db_init()
    with get_engine().begin() as conn:
        row = conn.execute(
            text("""SELECT task_id, status, output->'planned_agents' AS planned_agents, updated_at
                    FROM tasks WHERE task_id=:task"""), {"task": task_id},
        ).mappings().first()
    return dict(row) if row is not None else None


def get_trace_progress(task_id: str) -> list[dict[str, Any]]:
    ensure_db_init()
    with get_engine().begin() as conn:
        rows = conn.execute(
            text("""SELECT id, agent_name, status, latency_ms, created_at
                    FROM agent_traces WHERE task_id=:task ORDER BY id"""), {"task": task_id},
        ).mappings()
        return [dict(row) for row in rows]
