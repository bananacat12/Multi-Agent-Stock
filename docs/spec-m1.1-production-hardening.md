# M1.1 Production Hardening

| Findings | Current behavior and cause | Change and acceptance |
|---|---|---|
| P0-01, P2-01–02 | Follow-up form reinterprets short words as symbols. Intent patterns overlap and miss plurals. | Pass query text to planner. Publish the validated resolution. Test context, ambiguous symbols and single-agent selection. |
| P0-02, P2-03–05 | Session and transport state are mutable across requests. SSE and polling each own a timeout. | Bind work to a cancellable session generation and one deadline. Keep validated session context across reloads. Serialize market task acceptance per conversation in PostgreSQL and carry its captured ticker facts through execution. Test reset and delayed callbacks. |
| P0-03–04, P1-01–03, P1-07 | Tasks persist before validation. Streams poll full rows indefinitely with offset-based trace delivery and shared request quotas. | Validate before storage, bound workflow and stream lifetimes, recover stale rows conditionally, project progress and deduplicate trace identities. Use bounded async storage workers and independent quotas. Test terminal paths, disconnect, DB faults and trace order. |
| P1-04–06, P2-06 | Optional chart data can reject core evidence. Alpha Vantage trusts JSON order. Direct transport policies vary. | Validate chart independently, sort and bound historical observations, and tighten transport destination checks. Test reference indicators and chart/transport boundaries offline. |
| P2-07–08 | All progress chips start running. Executor breaker state lives per task. | Render known plan and observed results. Share bounded breaker state across market workflows. Test initial and single-agent progress and breaker cooldown. |

The market flow remains task acceptance, planner, parallel tool validation, guarded synthesis and sanitized terminal output. REST polling and terminal SSE retain their result contract. SEC QA keeps filings-v1, temporal verification and literal evidence rendering. The additive market field is resolved_ticker from the planner.

Verify with the full Python and JS suites, frozen fixture integrity, local mocked progress load and patch review. Roll back streaming via SSE_ENABLED=0. Roll back the source via the M1.1-only patch in reverse against the completed tree. No production migration is planned.
