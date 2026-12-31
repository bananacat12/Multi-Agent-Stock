# Stock Analysis Desk — System Context & Development History

> **Purpose of this document:** Single-file technical onboarding and historical record for engineers and AI coding agents continuing development on **Multi-Agent-Stock** (`Stock Analysis Desk`). Read this before modifying orchestration, guardrails, RAG pipelines, frontend contracts, or deployment configuration.

---

## 1. Production Topology & Live Endpoints

| Component | Location / URL | Notes |
|---|---|---|
| **GitHub Repository** | `https://github.com/bananacat12/Multi-Agent-Stock` | Publishing branch: `main` |
| **Frontend (GitHub Pages)** | `https://bananacat12.github.io/Multi-Agent-Stock/` | Static single-file `index.html` (institutional light theme, no API key required on public demo) |
| **Backend API (Render)** | `https://mutli-agent-stock.onrender.com` (`srv-d8ahtlcm0tmc73a3r150`) | Docker (`Dockerfile`), Python 3.11, FastAPI + Uvicorn, auto-deploys from `main` |
| **Health & Discovery** | `/health`, `/.well-known/agent.json` | Agent card exposes `authenticated` flag and `filings_qa` skill discovery |
| **Database (Neon)** | Neon PostgreSQL (`stock-desk-prod`, AWS `us-west-2` Oregon) | Connected via `DB_URL` using `postgresql+psycopg2://` |
| **SEC Filings Snapshot** | `/app/staging_index` (bundled in repo & Docker image) | Verified R13 snapshot (`STOCK_RAG_INDEX_SHA256=6a095321433d15764fe7081a67e4a8e4cd4469e22b1dbaee5eaf94f2eb2763e8`) |

---

## 2. System Architecture

The system supports **two research modes** routed through a single A2A async task API (`POST /tasks` → `GET /tasks/{task_id}`):

### Mode A — Market Analysis (`mode = "market"`, default)
1. **Input & Planning (`my_agent/orchestration/planner.py`):** Sanitizes user text, resolves an unambiguous stock ticker (preserving symbols like `BRK.B`, `SHOP.TO`, `VNM.VN`), or asks for clarification if ambiguous.
2. **Parallel Execution (`my_agent/orchestration/executor.py`):** Runs 3 specialist tool-wrappers concurrently via `asyncio.gather()` with per-agent timeouts and retries:
   - **`price_agent` (`my_agent/price/tool.py`):** Alpha Vantage with `yfinance` fallback; computes latest price, `% change`, `EMA20`, `EMA50`, `RSI14`, and trend hint.
   - **`news_agent` (`my_agent/news/tool.py`):** NewsAPI (`newsapi.org`) recent articles.
   - **`reddit_sentiment_agent` (`my_agent/sentiment/tool.py`):** Reddit public JSON search as primary source; automatically falls back to Yahoo Finance headlines (`query1.finance.yahoo.com/v1/finance/search`) + built-in financial lexicon when Reddit blocks cloud IPs (surfaced transparently via `data.note`).
3. **Structured LLM Synthesis & Guardrails (`my_agent/agent.py`):**
   - Calls **DeepSeek (`deepseek-chat`)** when `DEEPSEEK_API_KEY` is configured (via `safe_post` to `api.deepseek.com`), falling back to **Google GenAI** (`GOOGLE_API_KEY` / `GEMINI_API_KEY`) when DeepSeek is not configured.
   - LLM must return strict JSON `{"verdict": "BUY|HOLD|SELL|INSUFFICIENT DATA", "evidence": [...]}` — it cannot author free-form numbers or facts.
   - **Abstention Guard:** Any failed/partial tool or missing provider key forces `INSUFFICIENT DATA` (`fallback / incomplete_tools` or `no_evidence`).
   - **Conflict Guard:** Contradicting directional signals between `price_agent` and `reddit_sentiment_agent` override `BUY`/`HOLD`/`SELL` to `INSUFFICIENT DATA` (`conflicting_evidence`).
   - **Raw-Output Isolation (`my_agent/memory/store.py`):** Unverified raw LLM outputs are stripped from REST, SSE, push notifications, and stored public outputs.

### Mode B — SEC Filings QA / RAG (`mode = "filings_qa"`)
1. **Feature Flag & Discovery:** Enabled only when `STOCK_RAG_ENABLED=1` and the snapshot at `STOCK_RAG_INDEX_DIR` matches `STOCK_RAG_INDEX_SHA256`. Advertised in `/.well-known/agent.json` (`skills[].id == "filings_qa"`), which dynamically reveals the mode switcher in `index.html`.
2. **Request Validation (`my_agent/orchestration/filings_request.py`):** Validates question length and optional structured filters (`ticker`, `form`, `period`, `periods`, `as_of`, `as_of_operator`).
3. **Retrieval & Strict Financial Verification (`my_agent/rag/`):**
   - Verified snapshot (`staging_index/chunks.jsonl`, `bm25.json`, `dense_embeddings.npy`, `index_manifest.json`).
   - Hard metadata filtering (`filters.py`), BM25 retrieval (`bm25.py`), temporal scope & filing-date cutoff enforcement (`temporal_scope.py`), numeric/currency/scale verification with `Decimal` (`financial_numbers.py`, `financial_claims.py`, `financial_comparison.py`, `metrics_verify.py`).
   - Public contract (`public_contract.py`, `public_evidence.py`, `service.py`) emits `filings-v1` schema with `status` (`answered` / `refused` / `clarify`), verbatim `quote` slices, `snapshot_id`, and allowlisted `sec.gov` EDGAR URLs.

### Protocols & Persistence
- **A2A HTTP Server (`my_agent/api/a2a.py`):** FastAPI with CORS, optional `X-API-Key` / Bearer auth (`my_agent/security/auth.py`, disabled when `AGENT_API_KEY` is unset), per-identity rate limiting (`my_agent/security/rate_limit.py`), REST polling, and SSE streaming (`/tasks/{task_id}/events`).
- **MCP Server (`my_agent/mcp_server.py`):** FastMCP exposing tools/resources/prompts over `stdio` or `streamable-http`.
- **PostgreSQL Schema (`my_agent/db/core.py`, `my_agent/memory/store.py`):** Tables `messages`, `facts`, `tasks`, `agent_traces` initialized lazily via SQLAlchemy (`psycopg2-binary`, `pool_pre_ping=True`).

---

## 3. Repository Module Map

```text
index.html                              # Production SPA (light institutional theme, Market + SEC QA)
Dockerfile                              # Python 3.11-slim + my_agent + staging_index + Uvicorn
README.md                               # Public English overview, live screenshots, setup, eval summary
docs/SYSTEM_CONTEXT.md                  # This file
assets/
  screenshot.png                        # Live Market Analysis screenshot (HOLD / llm)
  screenshot-sec-rag.png                # Live SEC Filings QA screenshot ($8.8B citation)
staging_index/                          # Verified R13 SEC filings snapshot (SHA-256 locked)
my_agent/
  agent.py                              # Root orchestrator, DeepSeek/Gemini synthesis, guardrails, filings routing
  api/a2a.py                            # FastAPI A2A server (POST /tasks, GET /tasks/{id}, SSE, agent card)
  mcp_server.py                         # FastMCP server entrypoint
  db/core.py                            # SQLAlchemy engine (DB_URL) & table DDL
  memory/store.py                       # Task/message/fact persistence & raw-output sanitization
  observability/tracing.py              # Structured JSON logger
  orchestration/
    contracts.py                        # Pydantic contracts (AgentRequest, AgentResponse, TaskRecord)
    planner.py                          # Deterministic query planner & ticker extraction
    executor.py                         # Async parallel executor with retries/timeouts/circuit breaker
    filings_request.py                  # SEC filings_qa request & filter validator
  price/tool.py                         # Alpha Vantage + yfinance technicals
  news/tool.py                          # NewsAPI client
  sentiment/tool.py                     # Reddit + Yahoo Finance headline fallback + local financial lexicon
  security/
    auth.py                             # Optional AGENT_API_KEY verification
    rate_limit.py                       # Sliding-window rate limiter
    http_client.py                      # SSRF outbound host allowlist (safe_get / safe_post)
  rag/                                  # 24 modules for SEC Filings QA (BM25, dense, hybrid, rerank, pgvector,
                                        #   citations, temporal scope, financial claims/comparisons, service)
  tests/                                # 196 offline unit, contract, guardrail, and regression tests
eval/
  web.test.cjs                          # Frontend market-analysis & no-X-API-Key tests
  web.phase3d.test.cjs                  # Frontend SEC Filings QA, XSS literal rendering & SEC URL allowlist tests
  results.md                            # 30-case offline evaluation report
  phase2_cases.json                     # Frozen Phase 2B suite (MUST remain LF line endings via .gitattributes)
```

---

## 4. Development History (Chronological)

1. **Phase 1 — Deterministic Multi-Agent Core:**
   - Replaced unconstrained agent loops with deterministic planner → parallel `price_agent`, `news_agent`, `reddit_sentiment_agent` → structured JSON synthesis.
   - Added FastAPI A2A server, FastMCP server, PostgreSQL task/trace persistence, SSRF host allowlist, rate limiting, and 30-case offline evaluation harness (`eval/run.py`, `eval/results.md`).
2. **Phase 2 — Guardrails, Isolation & Conflict Protection:**
   - Added strict abstention on incomplete tools, directional conflict guard (`price` vs `sentiment`), raw-output isolation across REST/SSE/push/DB, and DeepSeek pilot evaluation tooling (`eval/deepseek_client.py`).
3. **Phase 3 (Rounds 1–13) — SEC Filings QA (RAG) & Public Boundary Audit:**
   - Built 24-module SEC 10-K/10-Q MD&A RAG pipeline (`my_agent/rag/`) with BM25, dense embeddings, hybrid retrieval, reranking, pgvector store support, temporal cutoff enforcement, Decimal financial claim/delta verification, and strict citation checks.
   - Audited through Round 13 (`13A` gate, `13B` blind integrity, `3D` public boundary): `43/43` public-boundary contract cases, `31`-case Dev/Pilot smoke (`29/31` API/QA parity, `26/31` gold match).
   - Packaged verified R13 snapshot (`staging_index/`, SHA-256 `6a095321433d...`) on `staging-r13` (`00115d5c`).
4. **Production Hardening, UI Redesign & Full Release (`main`, Dec 30–31, 2026):**
   - `1c20b1f1`: Removed public API key input & `X-API-Key` requirement on frontend; deleted `AGENT_API_KEY` on Render so recruiters can test live immediately.
   - Provisioned dedicated Neon PostgreSQL (`stock-desk-prod`, AWS Oregon) replacing expired Render Free DB; pinned `postgresql+psycopg2://`.
   - `8fc9ccc8`: Added Yahoo Finance headline fallback + built-in financial lexicon in `my_agent/sentiment/tool.py` (resolved Reddit cloud-IP blocking and retired `sentim-api.herokuapp.com`).
   - `f1c2657d` → `602e775c` → `3cf1b6af`: Redesigned `index.html` into a clean institutional light theme with quick-ticker chips, color-coded Verdict/status badges, stacked sentiment bar, and human-readable Executive Synthesis bullets.
   - `08aa278b` → `70b9c69f`: Renamed GitHub repo from `Mutli-Agent-Stock` to `Multi-Agent-Stock`, updated Pages/About metadata, standardized `README.md` in English, and added sanitized provider error logging (preserved Codex's `9cca7fd7` `provider_status` allowlist).
   - `1d96e34a`: Added DeepSeek synthesis (`DEEPSEEK_API_KEY`, `deepseek-chat`, `api.deepseek.com` allowlisted) resolving Gemini free-tier `INVALID_ARGUMENT` 400 errors; verified live `Verdict: HOLD` with `Synthesis: llm`.
   - `8c47d54c` → `332fd869` → `f2fd3655`: Merged SEC Filings RAG (`staging-r13`) into `main`, integrated `filings_qa` mode into the light UI, enabled `STOCK_RAG_ENABLED=1` on Render, verified live SEC QA (`$8.8 billion` + verbatim citation + EDGAR link), documented R13 verification summary, and cleaned up temporary staging Render services.

---

## 5. Non-Negotiable Invariants (Do Not Break)

1. **SSRF Allowlist (`my_agent/security/http_client.py`):** Every outbound HTTP request must use `safe_get` / `safe_post` against `ALLOWED_HOSTS`. Never allow arbitrary user-supplied URLs.
2. **Zero Secret / Exception Leakage:** Never log `str(exc)` from LLM providers or print env var values. Only log allowlisted error classes, integer HTTP status codes, and `_SAFE_PROVIDER_ERROR_STATUSES`.
3. **XSS & SEC Link Safety (`index.html`):** All market text must be escaped via `escapeHtml()`. All SEC filings answers/quotes must be rendered via `document.createElement` + `textContent` (never `innerHTML`), and citation links must pass `safeSecUrl()` (`https://www.sec.gov/Archives/edgar/data/...`).
4. **Frozen LF Inputs (`.gitattributes`):** `eval/phase2_cases.json` MUST remain LF (`eol=lf`) so SHA-256 hash tests (`test_phase2c.py`, `test_raw_output_isolation.py`) pass on Windows and Linux.
5. **Truthful Guardrails & Metrics:** Never bypass `INSUFFICIENT DATA` abstention/conflict guards to force `BUY`/`SELL`, and never present Dev/Pilot or contract test scores as unseen holdout accuracy.

---

## 6. Environment Variables & Local Verification

### Production Environment Variables (Render `srv-d8ahtlcm0tmc73a3r150`)
- **Required:** `DB_URL` (`postgresql+psycopg2://...`), `DEEPSEEK_API_KEY`, `NEWS_API_KEY`, `ALPHAVANTAGE_API_KEY`
- **SEC Filings RAG:** `STOCK_RAG_ENABLED=1`, `STOCK_RAG_INDEX_DIR=/app/staging_index`, `STOCK_RAG_INDEX_SHA256=6a095321433d15764fe7081a67e4a8e4cd4469e22b1dbaee5eaf94f2eb2763e8`
- **Optional:** `DEEPSEEK_SYNTHESIS_MODEL` (default `deepseek-chat`), `GOOGLE_API_KEY` / `ROOT_SYNTHESIS_MODEL`, `AGENT_API_KEY` (omit for public demo), `RATE_LIMIT_REQUESTS` (default `60`), `RATE_LIMIT_WINDOW_SECONDS` (default `60`), `A2A_ENABLE_PUSH=0`, `A2A_PUBLIC_URL`

### Verification Commands
```powershell
# Python offline suite (196 tests)
.\.venv\Scripts\python.exe -m pytest -q my_agent/tests

# Frontend contract & security tests (6 tests)
node --test eval/web.test.cjs eval/web.phase3d.test.cjs
```

---

## 7. Known Limitations & Future Development Backlog

1. **Live Neon `pgvector` SEC Corpus Expansion:** Currently serves the verified static R13 snapshot (`/app/staging_index`). Next step: enable `pgvector` on Neon `stock-desk-prod`, schedule SEC EDGAR ingestion for top 10–20 S&P 500 tickers, and switch live retrieval to Hybrid (BM25 + Dense + Rerank).
2. **Unified "Deep Research" Mode:** Combine Market Analysis (Price + News + Sentiment) with latest SEC 10-K/10-Q highlights in a single query.
3. **SSE Streaming & Multi-Turn Follow-Ups:** Connect the existing backend `/tasks/{task_id}/events` SSE endpoint and PostgreSQL `messages`/`facts` memory to `index.html` for live agent progress and follow-up questions.
4. **Price Chart & Upgraded Sentiment:** Add a lightweight price/EMA chart to the `Price & Technicals` card; upgrade local lexicon sentiment scoring to FinBERT or batch structured LLM sentiment with before/after evaluation.
5. **Official Unseen Holdout & Blind Adjudication:** Collect and independently verify the 44-case unseen holdout set (25 EN, 19 VI, 26 clusters) per `eval/spec-phase3-holdout-blind.md` before publishing holdout accuracy figures.
6. **Observability Dashboard:** Expose read-only latency (p50/p95), fallback/abstention rate, and provider error rate metrics aggregated from `agent_traces`.
