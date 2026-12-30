# Stock Analysis Desk — Deterministic Multi-Agent Equity Research

Live Demo: https://bananacat12.github.io/Multi-Agent-Stock/  
Backend API: https://mutli-agent-stock.onrender.com ([`/health`](https://mutli-agent-stock.onrender.com/health))

![Python](https://img.shields.io/badge/python-3.11-blue)
[Offline Eval Report](eval/results.md) · [CI Workflow](.github/workflows/offline.yml)

![Stock Analysis Desk Preview](./assets/screenshot.png)

Stock Analysis Desk coordinates price/technical analysis, financial news, and market sentiment in parallel using a deterministic orchestrator, then synthesizes a structured verdict with strict evidence guardrails. The full offline test suite and evaluation harness run without API keys or PostgreSQL — see [30 offline scenarios and results](eval/results.md).

## Web Interface

1. Open the live demo: https://bananacat12.github.io/Multi-Agent-Stock/
2. Enter a stock ticker (e.g. `AAPL`, `TSLA`, `NVDA`, `BRK.B`) or click a quick-ticker chip.
3. Click **Analyze** to submit an async A2A task and view the structured synthesis and agent evidence cards.

No API key is required on the public demo (`AGENT_API_KEY` is disabled for easy testing, while still supported for self-hosted deployments).

## Architecture

```text
Client / Web UI / A2A / MCP
             |
             v
   FastAPI A2A Server ---- FastMCP Server (stdio / HTTP)
             |
             v
       Root Workflow
             |
             v
Planner -> AgentRequest contracts -> Parallel Executor (asyncio.gather)
             |                              |                 |
             v                              v                 v
        Price Tool                      News Tool      Sentiment Tool
    (Alpha Vantage /                (NewsAPI)       (Reddit + Yahoo
        yfinance)                                    headline fallback)
             \______________________________|_________________/
                                            v
                                  Structured Synthesis
                               (Gemini + safety guardrails)
                                            |
                                            v
                                  Task + Trace Store
                                 (Neon PostgreSQL)
```

### Design Principles

1. **Deterministic Orchestration (Tools-as-Agents):**
   - Instead of unconstrained agent-to-agent loops (prone to latency spikes and drift), a centralized orchestrator plans a deterministic workflow and validates every step with typed Pydantic contracts (`AgentRequest` / `AgentResponse`).
2. **Parallel Specialist Tools:**
   - **Price & Technicals:** Alpha Vantage (with `yfinance` fallback) computing price change, EMA20, EMA50, RSI14, and trend hint.
   - **Financial News:** Recent articles retrieved from NewsAPI.
   - **Market Sentiment:** Reddit search as the primary source, with graceful fallback to Yahoo Finance headlines and a built-in financial lexicon when Reddit blocks cloud IPs (transparently surfaced in the response `note`).
   - All three run concurrently via `asyncio.gather()` with per-agent timeouts and retries.
3. **Strict Synthesis & Safety Guardrails:**
   - The synthesis LLM returns strictly structured JSON (`{"verdict", "evidence"}`) validated against the supplied agent names — it cannot invent facts or numbers.
   - **Abstention & conflict guards:** Missing/incomplete evidence, provider errors, or contradicting directional signals automatically fall back to `INSUFFICIENT DATA`.
   - **Raw-output isolation & SSRF protection:** Unverified raw LLM outputs are stripped from public responses/traces, and outbound HTTP calls enforce an explicit host allowlist.

## Tech Stack

- **Backend & Protocols:** Python 3.11, FastAPI, Uvicorn, Pydantic, FastMCP (A2A + MCP)
- **LLM & Orchestration:** Google GenAI (`gemini-2.5-flash`), deterministic async executor
- **Data Sources:** Alpha Vantage (`yfinance` fallback), NewsAPI, Reddit (Yahoo Finance headline fallback + local lexicon)
- **Storage & Deployment:** PostgreSQL (Neon), SQLAlchemy (`psycopg2-binary`), Docker Compose, Render, GitHub Pages
- **Testing & Eval:** `pytest`, Node.js test runner (`eval/web.test.cjs`), GitHub Actions CI

## Local Development

Copy environment placeholders:

```powershell
Copy-Item .env.example .env
```

Edit `.env` and configure the keys you need:

```env
DB_URL=postgresql+psycopg2://USER:PASSWORD@HOST:PORT/DATABASE
NEWS_API_KEY=<your-key>
GOOGLE_API_KEY=<your-key>
ALPHAVANTAGE_API_KEY=<your-key>

# Optional: enable X-API-Key authentication for self-hosted deployments
AGENT_API_KEY=<optional-secret>
```

Run with Docker Compose:

```powershell
docker compose up --build
```

Check health and submit an A2A task:

```powershell
curl http://localhost:8000/health

curl -X POST http://localhost:8000/tasks `
  -H "Content-Type: application/json" `
  -d "{\"sessionId\":\"demo\",\"message\":{\"role\":\"user\",\"parts\":[{\"type\":\"text\",\"text\":\"Analyze AAPL\"}]}}"
```

*(If `AGENT_API_KEY` is set, include `-H "X-API-Key: <your-secret>"`.)*

## MCP Server

Run over stdio:

```powershell
python -m my_agent.mcp_server
```

Run over streamable HTTP:

```powershell
$env:MCP_TRANSPORT="streamable-http"
$env:MCP_PORT="8001"
python -m my_agent.mcp_server
```

MCP tools require the `api_key` argument only when `AGENT_API_KEY` is configured.

## Render Deployment

1. Create a Web Service on Render connected to this repository.
2. Provision a PostgreSQL database (Render Postgres or Neon) using the `postgresql+psycopg2://` SQLAlchemy URL format.
3. Configure environment variables:

```env
DB_URL=<postgresql+psycopg2://USER:PASSWORD@HOST:PORT/DATABASE>
NEWS_API_KEY=<your-key>
GOOGLE_API_KEY=<your-key>
ALPHAVANTAGE_API_KEY=<your-key>
GOOGLE_GENAI_USE_VERTEXAI=0
ROOT_SYNTHESIS_MODEL=gemini-2.5-flash
A2A_ENABLE_PUSH=0
A2A_PUBLIC_URL=https://mutli-agent-stock.onrender.com
RATE_LIMIT_REQUESTS=60
RATE_LIMIT_WINDOW_SECONDS=60

# Optional: omit to keep the demo public
# AGENT_API_KEY=<your-secret>
```

4. Deploy and verify `/health`.

## Tests & Evaluation

Requires Python 3.11+ and Node.js 20+:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r my_agent/requirements.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m pytest -q
node --test eval/web.test.cjs
.\.venv\Scripts\python.exe -m eval.run --out reports/offline-v2.json
```

The offline evaluation suite runs on deterministic fixtures — see [eval/results.md](eval/results.md) for methodology and metric definitions.
