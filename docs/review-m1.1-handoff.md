# M1.1 production hardening handoff

**Recommendation: ready for independent review and staging verification.** Promotion to main remains blocked on target Neon DSN, provider compatibility and Render ingress verification. No deployment or production credential was used. See the Round 2 test note for the rejected placeholder-key call.

The A2A server validates input before accepting market tasks, fences task transitions, and bounds synchronous storage work. It serves projected progress and loads the full result at terminal status. The browser uses one cancellable workflow and deadline per session. Only a planner-resolved symbol can update the visible market context.

Market output adds optional **resolved_ticker**. REST continues to return result artifacts, and terminal SSE retains **task_id**, **status**, **output**, **trace_id**, and **error**. Already-terminal subscriptions emit one status event. The trace endpoint now returns task ID, agent name, status, latency and creation time. It omits internal payloads, errors and accounting fields. Terminal error values are allowlisted. The REST result retains the filings-v1 object under **data.filings**. Recursive raw-output stripping still runs before storage and on public reads.

## Finding resolution

| ID | Status | Cause and implementation | Regression evidence and residual scope |
|---|---|---|---|
| P0-01 | FIXED | The follow-up form reused the ticker parser. index.html:1830, 2152 submits literal follow-ups and takes context from the planner field emitted by agent.py:669. planner.py:54 distinguishes contextual intents from explicit symbols. | Literal follow-ups and reload in web.milestone11.test.cjs. Context, dotted/hyphenated and single-letter symbols in test_milestone11.py and test_phase1_regressions.py. |
| P0-02 | FIXED | The browser uses workflow identity and cancellation. create_task takes a transaction-scoped PostgreSQL advisory lock by conversation, writes explicit ticker intent and captures the facts for the accepted task. The background worker never writes ticker facts. | Local PostgreSQL 17 verified equal timestamps, reversed completion, duplicate rollback, and stale/terminal races. Context ordering follows successful DB acceptance. Reset rotates the browser session and historical rows are retained. |
| P0-03 | FIXED | Validation previously followed task acceptance and SSE had no deadline. api/a2a.py:171, 228, 349 and 407 implement validation, a workflow deadline, lazy read-time recovery and a monotonic stream deadline. memory/store.py:162, 278 guard terminal and stale transitions. | Tests cover no persistence for invalid input, disconnect, deadline, stale progress routing and storage failure. Tasks that are abandoned and never read stay in storage until read or handled by an operational cleanup policy. |
| P0-04 | FIXED | Anonymous clients previously supplied their bucket identity, and streams had no admission cap. api/a2a.py:61, 310 and security/rate_limit.py separate quota categories, cap streams and evict idle buckets. | Anonymous credential/header variation, bucket expiry, at-capacity stream and disconnect cleanup tests. Shared edges and process-local quota semantics need staging verification. |
| P1-01 | FIXED | SSE previously loaded full rows on a 350 ms cycle. memory/store.py:289 reads projected status, plan and trace columns. api/a2a.py:407 defaults to 850 ms and reads full output at terminal. db/core.py sets timeouts without expanding the pool. | Mock benchmarks below. Direct local PostgreSQL passed. Neon checkout behavior and SQL timing still require staging. |
| P1-02 | FIXED | Market persistence and trace recording ran on the event loop. db/worker.py:10, agent.py:565 and 630, orchestration/executor.py use five DB workers, 15 total admitted operations and five admitted progress reads across loops. Connections stay inside worker-owned transactions. | Slow mocked DB yields to the event loop. Saturation can reject DB work with a safe transient error. |
| P1-03 | FIXED | List length was a cursor. api/a2a.py:407 uses stable trace IDs and fills gaps from terminal results. Trace persistence happens before results return from executor. Read/write failures emit sanitized telemetry. | M1 stream test delivers trace ID 1 after ID 2 and sees each once. Terminal reconciliation tests cover a trace read failure at each terminal status. |
| P1-04 | FIXED | Core validation and JSON serialization depended on optional chart points. agent.py:104 and 160 validate core first, project chart points and omit malformed charts from a copy. | Parametrized invalid values, existing chart and empty series tests. Core corruption still rejects evidence. |
| P1-05 | FIXED | Alpha Vantage depended on JSON order and yfinance depended on provider row order. price/tool.py:101 sorts daily records, limits the lookback and aligns Alpha Vantage history to quote day. Payload metadata reports history_as_of. | M1 chart test shuffles 66 observations including a future point and compares EMA20/50 and RSI against independent recurrence/arithmetic. Existing mocked fallback tests check GBP versus GBp and invalid currency. |
| P1-06 | FIXED locally | Direct HTTP uses approved HTTPS destinations. The Yahoo SDK receives a guarded curl session and Gemini receives a pinned base URL and request hook. Automatic redirects are disabled. Yahoo GET/HEAD redirects are validated individually with a strict hop and time budget. Gemini redirects remain disabled. | Host policy and SDK wiring verified offline. Live Yahoo quote/cookie behavior and Gemini synthesis remain staging checks. |
| P1-07 | FIXED | SSE returned DB rows and traces returned stored payloads. api/a2a.py:290, 374 and 407 allowlist fields, preserve terminal result data and mask legacy errors. | Raw-output isolation suite still passes. Trace failure test verifies projected progress, legacy error masking and metadata removal. |
| P2-01 | FIXED | Intent matcher accepted singular technical only. planner.py:114 matches both. | Contextual market intent regression. |
| P2-02 | FIXED | Bare market matched news inside market sentiment. planner.py:114 gives that phrase sentiment meaning, supports contextual multi-intent and refresh. | Contextual market intent regression covers market sentiment, price and EMA, news and price, and refresh. |
| P2-03 | FIXED | Session ID included timestamp and Math.random. index.html:1249 uses randomUUID or getRandomValues. | Node Web Crypto test harness and secure session IDs in the JS suite. Session ID is correlation data. |
| P2-04 | FIXED | The browser restored only the previous ID. index.html:1259 stores validated ID, ticker and timestamp together and expires them after 24 hours. Access tolerates unavailable storage. | Reload, corruption, unavailable storage and reset regressions. Historical records remain isolated by ID. |
| P2-05 | FIXED | SSE and polling each had a separate timeout. index.html:1296, 1988 and 2027 share 65 seconds from initial POST, fall back once, and close the source and cancel fetches on reset. | Unsupported SSE, constructor error, malformed event, duplicate network errors, deadline and reset regressions. |
| P2-06 | FIXED | Chart coercion could turn invalid data into numeric SVG inputs. index.html:1548 validates point count, ISO dates, order and finite positive numbers. | JS rejects coercible, malformed and extreme values and tests finite coordinates for flat series. |
| P2-07 | FIXED | Every agent started as running. index.html:2112 renders pending states and only starts planned agents. Observed early events survive the plan. | JS single-agent plan and early-agent-event regression. |
| P2-08 | FIXED | Each workflow previously constructed a new breaker. orchestration/executor.py shares a resettable, locked breaker across market executor instances, with independent state per market agent. | Multi-instance breaker test and per-test fixture reset. Breaker state and cooldown are process-local. |

## Local verification

- Python used the existing environment at ../Multi-Agent-Stock/.venv/Scripts/python.exe. The requested worktree has no .venv. The neighbouring repository's source was not edited.
- Python command with provider keys and DB_URL cleared in the subprocess: `& ../Multi-Agent-Stock/.venv/Scripts/python.exe -m pytest -q --tb=short my_agent/tests`
- Frontend: `node --test eval/web.test.cjs eval/web.phase3d.test.cjs eval/web.milestone11.test.cjs`
- Syntax: `& ../Multi-Agent-Stock/.venv/Scripts/python.exe -m compileall -q my_agent`
- Whitespace: `git -c core.whitespace=cr-at-eol diff --check`. The A2A and store baseline blobs use CRLF.
- Frozen fixture: `git ls-files --eol eval/phase2_cases.json` reported LF in the index and worktree. SHA-256 is `9cc5a5b8b0fd5f2265729ff1493d157a6d3230c47102ec8effeb3cf3ee2a7c87`.
- Both patches were checked and applied to their respective Git trees using isolated temporary indices. Both reconstructed the same final tree. The M1.1-only whitespace check passed. The full patch preserves two intentional Markdown hard breaks inherited from the initial M1 roadmap.
- Final results: 252 Python and 18 JS passed, zero failed, skipped or errors. This adds 53 Python and 11 JS cases over the M1 counts. Compilation passed.

### Simulated SSE load

Direct local ASGI response execution, distinct synthetic peers staggered by 7 ms, ~2 ms simulated storage operations, three polls per stream and the configured 850 ms cadence. Counts refer to mocked application reads. The first two polls are working and the third is terminal.

| Clients | Progress / trace / full reads | Peak concurrent mock DB operations | Terminal p50 / p95 ms | Event-loop lag p95 ms | Completed / errors / timeouts |
|---:|---:|---:|---:|---:|---:|
| 1 | 3 / 3 / 1 | 1 | 1703.90 / 1703.90 | 15.07 | 1 / 0 / 0 |
| 5 | 15 / 15 / 5 | 5 | 1717.89 / 1718.86 | 13.89 | 5 / 0 / 0 |
| 10 | 30 / 30 / 10 | 5 | 1704.93 / 1717.64 | 14.40 | 10 / 0 / 0 |
| 20 | 60 / 60 / 20 | 5 | 1718.48 / 1727.54 | 14.42 | 20 / 0 / 0 |

After each run, active mock database calls and stream slots were both zero. Steady working-state reads are nominally 2 / 0.85 = 2.35 per second per subscriber versus baseline 2 / 0.35 = 5.71, ignoring operation latency. The terminal poll adds one full result read. RSS, live DB connections and Render/Neon performance are **NOT MEASURED**. Docker Desktop's Linux engine was unavailable.

## Configuration and rollback

| Setting | Default | Behavior |
|---|---:|---|
| SSE_ENABLED | 1 | Advertises and serves SSE. Setting 0 forces browser polling fallback. |
| SSE_POLL_INTERVAL_MS | 850 | Clamped to 10–5000. Poll cadence after each progress pass. |
| SSE_MAX_DURATION_SECONDS | 60 | Clamped to 1–120. Server-side stream deadline. Browser keeps its independent 65 s end-to-end deadline. |
| SSE_MAX_CONCURRENT | 20 | Clamped to 1–100 per process. |
| SSE_MAX_PER_CLIENT | 3 | Clamped to 1–20 per identity per process. |
| TASK_STALE_TIMEOUT_SECONDS | 120 | Clamped to 80–3600. Read-time stale threshold. Keep above the 55 s workflow deadline plus storage allowance. |
| RATE_LIMIT_REQUESTS | 60 | Submissions per identity per window, clamped to 1–1000. |
| RATE_LIMIT_POLL_REQUESTS | 180 | Poll and trace reads per identity per window, clamped to 1–1000. |
| RATE_LIMIT_SSE_REQUESTS | 30 | Stream admission requests per identity per window, clamped to 1–1000. |
| RATE_LIMIT_WINDOW_SECONDS | 60 | Clamped to 1–3600. |
| PRICE_SERIES_ENABLED | 1 | Set 0 to suppress chart series. Restart or wait for price cache expiration when changing settings. |
| A2A_ENABLE_PUSH | 0 | Push requires value 1 and a valid approved URL. |
| A2A_PUSH_URL | unset | Exact HTTPS endpoint for push. No URL userinfo, query, fragment, or nonstandard port. |

The app uses the ASGI peer established by the server. Application code does not read forwarded headers. If the deployment permits proxy header handling, restrict Uvicorn's forwarded trust to the controlled ingress that overwrites client-supplied forwarding values. Shared NATs/proxies may share anonymous quota. An authenticated installation has one configured key and one identity. Multiple workers have independent buckets, stream counters and breakers.

No schema migration is required. PostgreSQL uses existing task and facts tables plus a transaction-scoped advisory lock. The per-transaction timeouts no longer depend on a startup parameter. Stage against an isolated database using the intended direct or pooled DB_URL. Verify connection options, simultaneous ticker writes with reversed completion order, stale recovery racing a terminal commit and Postgres pool statistics under mixed market and SSE load. Verify ingress disconnect propagation and peer identities. Validate provider compatibility and enforce SDK egress before promotion. Roll back streaming by setting SSE_ENABLED=0 and charts with PRICE_SERIES_ENABLED=0. Roll back source with the reverse M1.1-only patch against the matching tree.

## Artifacts and inventory

- Spec: `C:/Users/DELL/OneDrive/Desktop/source_project/ai-projects/Multi-Agent-Stock-m1/docs/spec-m1.1-production-hardening.md`
- Handoff: `C:/Users/DELL/OneDrive/Desktop/source_project/ai-projects/Multi-Agent-Stock-m1/docs/review-m1.1-handoff.md`
- M1.1 delta: `C:/Users/DELL/.codex/m1.1-review/M1.1-only.patch`
- Full delta: `C:/Users/DELL/.codex/m1.1-review/M1-full-vs-4de0c7d6.patch`
- Mock benchmark: `C:/Users/DELL/.codex/m1.1-review/benchmark.py` and `benchmark.jsonl`
- Inventory, diff statistics and latest Git status: `C:/Users/DELL/.codex/m1.1-review/inventory.txt`

## Gemini review follow-up

| Finding | Disposition |
|---|---|
| NEW-P1-01 | Confirmed startup options were present. Replaced them with transaction-local statement and lock timeouts. PostgreSQL 17 direct connection verified; Neon PgBouncer remains a staging check. |
| NEW-P1-02 | Confirmed instantaneous rejection at capacity. Bounded async wait, separate progress admission, and retry on temporary SSE saturation. Mixed-load mock exercised the resulting behavior. |
| RESIDUAL-P0-02 | Confirmed timestamp ties and background context reads could diverge. The task acceptance transaction now serializes ticker selection and captures the facts for that task. No provider work holds the advisory lock. |
| RESIDUAL-P1-06 | Confirmed both SDK-owned paths. The production market adapters now enforce endpoint and redirect policy at the actual app-supplied transport boundary. SDK/provider live compatibility is still unverified. |
| NEW-P2-01 | Confirmed local-day versus UTC mismatch. Yahoo history now uses the UTC cutoff used by evidence validation. |
| NEW-P2-02 | Confirmed market non-string parts returned the filings error. The request parser now emits a mode-specific code. |

The disposable PostgreSQL 17 instance listened on loopback only. The integration script verified transaction-local timeouts, context acquisition with identical timestamps, reversed terminal completion, duplicate rollback, literal and ambiguous follow-ups, and 16 concurrent stale-recovery/terminal commits. Both race winners were observed. The terminal task state remained stable in each trial.

The follow-up mock benchmark used 20 simultaneous streams and five simulated market writers, each with five writes and 120 ms per storage operation. It recorded 60 progress, 60 trace, 20 full-output reads and 25 writes. All 20 streams and five writer jobs completed. Peak simulated DB concurrency was 5. Zero stream slots and mock DB operations remained active. Terminal p50/p95 were 5.22/6.98 s and event-loop lag p95 was 14.90 ms. These counts exclude transaction setup commands. No live Neon throughput, RSS or Render ingress behavior was measured.

Reproduction scripts are in the external artifact directory as postgres-check.py and benchmark-mixed.py. Run the former only against a disposable local database, as it creates tables and temporarily changes the default task timestamp.

## Gemini Round 2 follow-up

Both reviewed patches and the source before these changes matched tree 6bc300a8ede4be9f796366cd291d21e731d9dcee. The Round 2 review reported no known P0 issue or blocker to moving the branch to staging.

- **R2-P1-01:** The installed yfinance does request redirects in its cookie/crumb flow. The guarded session now follows at most three validated HTTPS redirects for GET/HEAD, within a shared request deadline. It does not replay POSTs or propagate caller headers and payload to the redirect target. Requests on the shared curl session are serialized. A mocked transport test runs the installed yfinance history path through a cookie redirect and returns a validated quote. The installed Gemini SDK was exercised through generate_content with mocked transport, including a successful result and a redirect that was not followed.
- **R2-P2-01:** The mixed benchmark counts mock storage operations. Follow-up instrumentation on disposable PostgreSQL 17 measured a submitted -> working -> completed stream with three progress SELECTs, three trace SELECTs, one terminal SELECT and seven SET LOCAL batches. This count covers cursor submissions, excluding driver pre-ping, BEGIN/COMMIT and unrelated fixture transactions. A nonterminal poll therefore submits two reads and two timeout batches with the current design. Neon RTT and pool behavior were not measured. Reproduce locally with the external sse-sql-check.py and its recorded sse-sql-check.jsonl.
- **Test note:** The first Gemini SDK smoke test intercepted httpx while the installed SDK selected httpx2. One real request using a placeholder key was rejected with HTTP 400. The regression harness now intercepts both transport variants and blocks socket connections. No real credentials were used.
- **Merge gate:** Ready for staging review. Before merging to main, verify Neon with the deployed DSN type, provider fallbacks in the staging image and Render client identity/disconnect behavior. No merge or deployment was performed.

### Render public ingress

The Docker entry point disables Uvicorn proxy-header rewriting so the app can inspect the original socket peer. On Render, requests to the service's platform hostname from a private ingress peer use a valid public CF-Connecting-IP only when it agrees with the first X-Forwarded-For entry. Unverified headers share a fallback ingress bucket. Other deployments and direct public peers use the socket address. This policy assumes the Render web service's private network is trusted. Stream acquire and release logs record the process-wide active slot count and omit client IPs.
