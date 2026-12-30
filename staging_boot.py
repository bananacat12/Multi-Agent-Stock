"""Run once before serving the isolated Render staging deployment."""
import os
from uuid import uuid4

if not os.environ.get("AGENT_API_KEY") or not os.environ.get("DB_URL"):
    raise RuntimeError("Staging requires authentication and an isolated database")
# Pin the driver already shipped in my_agent/requirements.txt across SQLAlchemy versions.
scheme, sep, address = os.environ["DB_URL"].partition("://")
if not sep or scheme not in {"postgres", "postgresql", "postgresql+psycopg", "postgresql+psycopg2"}:
    raise RuntimeError("Staging requires PostgreSQL")
os.environ["DB_URL"] = "postgresql+psycopg2://" + address
if os.environ.get("RENDER_EXTERNAL_URL"):
    os.environ["A2A_PUBLIC_URL"] = os.environ["RENDER_EXTERNAL_URL"]

from fastapi.testclient import TestClient
from my_agent.api.a2a import app
from my_agent.db.core import init_db

def check(condition, label):
    if not condition:
        raise RuntimeError("Staging check failed: " + label)

init_db()
with TestClient(app) as client:
    task_id = "staging-" + uuid4().hex
    path = "/tasks/" + task_id
    check(client.get(path).status_code == 401, "access control")
    card = client.get("/.well-known/agent.json").json()
    enabled = os.getenv("STOCK_RAG_ENABLED") == "1"
    check(any(s["id"] == "filings_qa" for s in card["skills"]) == enabled, "RAG discovery")
    if enabled:
        headers = {"X-API-Key": os.environ["AGENT_API_KEY"]}
        question = "How much did Apple pay for the remaining deemed repatriation tax payable during the first six months of fiscal 2026?"
        task = {"id": task_id, "sessionId": task_id,
                "message": {"role": "user", "parts": [{"type": "text", "text": question}]},
                "metadata": {"mode": "filings_qa", "filters": {"ticker": "AAPL", "period": "FY2026-Q2"}}}
        check(client.post("/tasks", json=task, headers=headers).status_code == 200, "submit")
        response = client.get(path, headers=headers)
        check(response.status_code == 200 and "raw_output" not in response.text, "poll")
        data = response.json()["artifacts"][0]["data"]["data"]["filings"]
        check(data["snapshot_id"] == os.environ["STOCK_RAG_INDEX_SHA256"], "snapshot")
        check(data["status"] == "answered" and any("$8.8 billion" in c["quote"] for c in data["citations"]), "evidence")
        print("Staging smoke passed: auth, DB, RAG, citation, snapshot", data["snapshot_id"], flush=True)

os.execvp("uvicorn", ["uvicorn", "my_agent.api.a2a:app", "--host", "0.0.0.0", "--port", os.getenv("PORT", "8000")])
