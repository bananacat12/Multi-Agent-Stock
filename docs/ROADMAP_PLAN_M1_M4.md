# Multi-Agent-Stock — Complete Upgrade Plan (Milestones 1–4)

> **Target Branch / Baseline:** `origin/main` (`4de0c7d6`) · Worktree `feat/milestone-1-ux-realtime`  
> **System Context:** See `docs/SYSTEM_CONTEXT.md`  
> **Review Purpose:** Architecture, contract, security, and rollout plan for independent review (Astra Codex) prior to production merge and subsequent milestone execution.

---

## 0. Non-Negotiable System Invariants (Apply Across All 4 Milestones)

Every milestone MUST preserve these 5 production invariants without exception:

1. **SSRF Host Allowlist (`my_agent/security/http_client.py`):** Every outbound HTTP call (`safe_get` / `safe_post`) must target allowlisted hosts only. No user-supplied URLs or arbitrary redirects.
2. **Zero Secret / Exception / Raw-Output Leakage:**
   - Never log `str(exc)` from external LLM/market providers or print env vars.
   - All REST, SSE, push notification, and DB reads must pass `sanitize_task_output()` / `sanitize_task_row()` (`raw_output` stripped).
3. **Frontend XSS & SEC Link Safety (`index.html`):**
   - Market text/numbers escaped via `escapeHtml()`.
   - SEC Filings answers/quotes rendered strictly via `document.createElement` + `textContent` (never `innerHTML`), and citation links validated by `safeSecUrl()`.
4. **Truthful Guardrails & Metrics:**
   - Never bypass `INSUFFICIENT DATA` abstention (`incomplete_tools`, `no_evidence`) or directional conflict guard (`conflicting_evidence`).
   - Never report Dev/Pilot or contract test scores as unseen holdout accuracy.
5. **Frozen LF Inputs (`.gitattributes`):** `eval/phase2_cases.json` remains LF (`eol=lf`) so SHA-256 integrity tests pass on Windows and Linux.

---

## Milestone 1 — UX & Real-Time Streaming (**Status: Implemented Locally, Ready for Review & Deploy**)

**Goal:** Upgrade user experience on `index.html` + FastAPI A2A server without changing core guardrails or database schema.

### Scope & Exact Changes
1. **Per-Agent SSE Streaming (`my_agent/api/a2a.py`, `index.html`):**
   - Backend `/tasks/{task_id}/events`:
     - Poll interval reduced to `_SSE_POLL_INTERVAL_SECONDS = 0.35`.
     - Emits sanitized `event: agent` payloads (`task_id`, `agent_name`, `status`, `latency_ms`, `created_at`) as new rows appear in `agent_traces` while task is in `submitted`/`working`.
     - Preserves legacy single-event behavior when a client connects to an already-terminal task (`completed`/`partial`/`failed`), keeping `test_raw_output_isolation.py` 100% compatible.
     - Adds `Cache-Control: no-cache` and `X-Accel-Buffering: no` headers to prevent proxy buffering on Render.
   - Frontend `index.html`:
     - Adds `streamTask(taskId, onProgress)` using `EventSource`, rendering live step chips (`Price`, `News`, `Sentiment`, `Synthesis`) with per-agent latency.
     - Automatically falls back to `pollTask(taskId)` on `EventSource` error, timeout, or environments without `EventSource`.
2. **Mini Price + EMA20/EMA50 Chart (`my_agent/price/tool.py`, `my_agent/agent.py`, `index.html`):**
   - Backend `get_price()` (Alpha Vantage + `yfinance` paths) appends optional `series` (up to 45 recent trading days of `{date, close, ema20, ema50}`).
   - `_valid_price()` validates optional `series` via `_valid_price_series()` (rejects non-list, empty dates, NaN/Inf, or non-positive values; accepts `None` for backward compatibility).
   - Frontend `renderPriceChart(series)` draws a zero-dependency responsive inline SVG chart (`Close`, `EMA20`, `EMA50`, min/max labels, date range) inside `Price & Technicals`.
3. **Multi-Turn Follow-Up (`my_agent/orchestration/planner.py`, `index.html`):**
   - Frontend persists `activeSessionId` in `sessionStorage` and reuses it across turns (instead of `web-${Date.now()}` per request), adds a `Session Context` bar (`Context: AAPL`, quick follow-up chips, `New session` reset button) and an inline follow-up input bar below Executive Synthesis.
   - Backend `FOLLOW_UP` regex extended cleanly (`price and ema`, `technicals`, `refresh`, `market sentiment`) while preserving ambiguity rejection when `facts` has no ticker.

### Verification & Rollout Gate (M1)
- Automated: `199 passed` (`pytest -q my_agent/tests`, including `test_milestone1.py`) and `7/7 passed` (`node --test eval/web.test.cjs eval/web.phase3d.test.cjs`).
- Live smoke after merge to `main`: verify Render `/tasks/{id}/events` SSE headers & events, live SVG chart in `Price & Technicals`, and 2-turn follow-up (`AAPL` → `latest news`) reusing `sessionId`.
- **Risk / Rollback:** Purely additive; if SSE has proxy issues on Render, frontend auto-falls back to polling with zero downtime.

---

## Milestone 2 — SEC Filings RAG on Neon `pgvector` + Hybrid Retrieval (~1 Day)

**Goal:** Expand SEC Filings QA beyond the static R13 snapshot (`/app/staging_index`) to a curated 10–20 S&P 500 ticker corpus stored in Neon PostgreSQL (`stock-desk-prod`) with `pgvector` and Hybrid retrieval (BM25 + Dense + Rerank), while preserving strict citation/numeric verification and SHA-256 provenance.

### Architecture & Module Plan
1. **Neon `pgvector` Provisioning (`my_agent/rag/pgvector_store.py`, `my_agent/rag/sql/pgvector_init.sql`):**
   - Enable `CREATE EXTENSION IF NOT EXISTS vector;` on Neon `stock-desk-prod`.
   - Reuse existing `CollectionSpec`, `PgVectorIntegrityError`, and `pgvector_init.sql` provenance checks (`corpus_sha256`, `embedding_model`, `embedding_revision`, `embedding_dim`, `parser_version`, `index_version`).
   - Add an explicit collection activation pointer (or env var `STOCK_RAG_PGVECTOR_COLLECTION_ID`) so ingestion never partially mutates live traffic (blue/green collection swap).
2. **Automated SEC EDGAR Ingestion Pipeline (`my_agent/rag/sec_ingest.py`, `my_agent/rag/cli.py`):**
   - Curate 10–20 liquid S&P 500 tickers (`AAPL`, `MSFT`, `NVDA`, `TSLA`, `AMZN`, `META`, `GOOGL`, `JPM`, `AVGO`, `LLY`, etc.) — latest 10-K + recent 10-Q MD&A sections.
   - Respect SEC EDGAR fair-access rules (custom `User-Agent`, rate limit <= 5 req/sec, SHA-256 verification via `download_and_verify_filing`, allowlisted `sec.gov` host).
   - Run ingestion as an offline CLI / GitHub Actions scheduled job (never inside the Render web request path), outputting:
     - Verified manifest + chunks + BM25 index + normalized dense embeddings (`intfloat/multilingual-e5-*` or pinned encoder matching `CollectionSpec`).
     - Upsert into Neon `pgvector` under a new immutable `collection_id`.
3. **Live Hybrid Retrieval Switch (`my_agent/rag/service.py`, `my_agent/rag/hybrid.py`, `my_agent/rag/rerank.py`):**
   - Feature-flag backend selection via env vars:
     - `STOCK_RAG_BACKEND=snapshot|pgvector` (default `snapshot` for safe rollback).
     - `STOCK_RAG_RETRIEVER=bm25|hybrid` (default `bm25` until parity/latency verified on Render).
   - **Memory/Latency Guard for Render Free/Starter RAM:** Dense query encoding + cross-encoder reranking must stay within Render container RAM/CPU budget (evaluate lightweight ONNX/API embedding or fast lexical+dense RRF fusion before enabling heavy local torch models on Render).
   - Preserve `filings-v1` public contract, `temporal_scope.py` cutoff enforcement, `Decimal` claim/comparison verification, verbatim quote checks, and `safeSecUrl()`.

### Verification & Rollout Gate (M2)
- Parity tests (`my_agent/tests/test_phase3c_pgvector.py`, `test_phase3c_parity_regressions.py`, `test_phase3_hybrid_qa.py`) green against Neon staging/test schema.
- Measure p50/p95 query latency and container RSS memory under `hybrid` vs `bm25`.
- Rollout: deploy with `STOCK_RAG_BACKEND=snapshot` first → flip env var to `pgvector` + `hybrid` → instant rollback via env var if latency/RAM spikes.

---

## Milestone 3 — Deep Research Mode & Upgraded Sentiment (~0.5–1 Day)

**Goal:** Combine Market Analysis + SEC Filings highlights in a single "Deep Research" query, and upgrade sentiment scoring beyond the static keyword lexicon with measurable before/after evaluation.

### Architecture & Module Plan
1. **Unified "Deep Research" Mode (`mode = "deep_research"`):**
   - **API & Orchestration (`my_agent/api/a2a.py`, `my_agent/orchestration/filings_request.py`, `my_agent/agent.py`):**
     - Advertise `deep_research` skill in `/.well-known/agent.json` only when `STOCK_RAG_ENABLED=1` and `ready_filings_service()` succeeds.
     - Run Market Analysis (`price_agent`, `news_agent`, `reddit_sentiment_agent`) in parallel with a targeted SEC Filings MD&A lookup (`filings_agent`, bounded timeout) for the resolved ticker.
     - **Strict Separation of Guardrails:**
       - Market verdict (`BUY`/`HOLD`/`SELL`/`INSUFFICIENT DATA`) still obeys all existing Abstention + Conflict guards.
       - SEC Filings section remains independently verified (`filings-v1` schema, verbatim quotes, `sec.gov` EDGAR links) — never allow LLM to hallucinate or blend unverified numbers from filings into the market verdict.
       - If the ticker is not present in the SEC corpus, surface a clear `not_in_corpus` / `refused` status on the Filings panel without degrading the Market Analysis verdict.
   - **Frontend (`index.html`):**
     - Add `Deep Research (Market + SEC)` option in `#modeInput` when `deep_research` skill is discovered.
     - Render Executive Synthesis + 3 Market cards + a dedicated verified SEC Filings Highlights panel (still using `createElement` + `textContent` for SEC quotes).
2. **Upgraded Financial Sentiment (`my_agent/sentiment/tool.py` + `eval/`):**
   - Replace/augment `_rule_score()` with a configurable scorer (`SENTIMENT_SCORER=lexicon|llm_batch|finbert`):
     - **Recommended for Render RAM/cost:** `llm_batch` — single structured JSON call to DeepSeek (`deepseek-chat`, already allowlisted at `api.deepseek.com`) scoring all fetched headlines/posts in one batch (`[{"idx": 0, "label": "positive|neutral|negative", "score": -1..1}]`), with strict schema validation and automatic fallback to `_rule_score()` on provider failure/timeout.
     - Keep `finbert` optional for GPU/high-RAM deployments only (avoid 500MB+ PyTorch image bloat on Render).
   - **Offline Evaluation (`eval/sentiment_eval.py` + labeled benchmark dataset):**
     - Evaluate `lexicon` vs `llm_batch` (macro-F1, polarity accuracy, directional alignment, latency, cost) and publish results in `eval/results.md` before flipping default scorer in production.

### Verification & Rollout Gate (M3)
- Unit/contract tests for `deep_research` (partial SEC miss, ticker-not-in-corpus, XSS literal rendering, conflict guard preservation).
- Sentiment before/after eval report committed to `eval/results.md` with reproducible offline test fixtures.

---

## Milestone 4 — Observability Dashboard & `/metrics` Endpoint (~2–3 Hours)

**Goal:** Surface production health, agent latency, guardrail rates, and provider reliability directly from the existing `agent_traces` and `tasks` tables on Neon PostgreSQL.

### Architecture & Module Plan
1. **Read-Only Metrics Queries (`my_agent/memory/store.py`):**
   - Add `get_observability_metrics(window_hours: int = 24)` querying `agent_traces` and `tasks` (bounded time window, e.g. `1..168` hours, parameterized SQL):
     - Per-agent latency (`p50_ms`, `p95_ms`, `count`, `error_rate`) using PostgreSQL `PERCENTILE_CONT(0.5)` / `PERCENTILE_CONT(0.95)`.
     - Task synthesis breakdown (`llm` vs `fallback` vs `abstain` vs `clarify` vs `filings_qa`, plus top fallback reasons like `conflicting_evidence`, `incomplete_tools`, `provider_error`).
     - Provider error/degradation rates (sanitized status counts only — zero raw error strings or user prompts).
   - Add short TTL in-memory cache (e.g., 30s) to protect Neon from repeated dashboard refreshes.
   - Add index `CREATE INDEX IF NOT EXISTS idx_agent_traces_created_at ON agent_traces(created_at DESC);` (and `idx_tasks_created_at`).
2. **API Endpoint (`my_agent/api/a2a.py`):**
   - `GET /metrics?window_hours=24` (rate-limited via `require_api_key`, returns strictly aggregated numeric JSON — no PII, no prompts, no `raw_output`, no secret env values).
3. **Lightweight UI Drawer/Tab (`index.html`):**
   - Add a collapsible **System Metrics** drawer/tab in the header or console toolbar showing live p50/p95 latency table per agent, synthesis mode distribution bar (`llm` vs `fallback/abstain`), and 24h task success rate.

### Verification & Rollout Gate (M4)
- Unit tests verifying SQL aggregation shape, `window_hours` bounds validation (`1..168`), zero leakage of user prompts/`raw_output`, and graceful error handling if DB is temporarily unreachable.
- Live verification on Render `/metrics` against Neon `stock-desk-prod`.

---

## Key Review Questions for Astra Codex

1. **M1 SSE & Multi-Turn Safety:** Are there any edge cases in `a2a.py`'s `task_events` (e.g., trace ordering, DB connection load under concurrent SSE clients, or `EventSource` reconnect loops) that should be hardened before merging to `main`?
2. **M2 Render Resource Constraints:** Given Render's container memory limits, is `pgvector` + remote/API query embeddings (or ONNX quantized E5) preferable over bundling `sentence-transformers`/PyTorch in `Dockerfile`?
3. **M3 Deep Research Guardrail Boundary:** Should `deep_research` keep the Market Verdict strictly decoupled from SEC Filings (current plan), or allow SEC Filings signals to participate in the Conflict Guard?
4. **M3 Sentiment Scorer:** Confirm `llm_batch` via DeepSeek (with strict JSON schema validation + lexicon fallback) is the right trade-off vs local FinBERT for Render production.
5. **M4 `/metrics` Exposure:** Since the public demo runs with `AGENT_API_KEY` unset, is exposing aggregated 24h counts/latencies at `GET /metrics` acceptable under our public-boundary policy, or should it be gated by a separate `METRICS_ENABLED` flag?
