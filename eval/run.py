"""Exercise the public workflow with synthetic tool responses and no external I/O."""
from __future__ import annotations

import argparse
import asyncio
from collections import Counter
from contextlib import ExitStack
import csv
import hashlib
import json
import os
from pathlib import Path
import re
from types import SimpleNamespace
from unittest.mock import patch

from my_agent import agent
from my_agent.orchestration import executor

CASES = Path(__file__).with_name("cases.csv")
TOOLS = {"P": "price_agent", "N": "news_agent", "S": "reddit_sentiment_agent"}
CORRUPT = {"bad_price": "999.99", "bad_symbol": "ZZZZ", "bad_date": "2099-01-01", "bad_unit": "EUR"}
NUMBER = re.compile(r"(?:\d{4}-\d{2}-\d{2}|[-+]?\d+(?:\.\d+)?%?)")


def fixture(code, symbol, case):
    if code in case["errors"]:
        return {"status": "error", "error": "fixture failure with private-details", "data": {}}
    data = {
        "P": {"symbol": symbol, "snapshot": {"symbol": symbol, "price": 123.45, "currency": "USD",
                                             "timestamp": "2025-06-02", "change_percent": -1.5},
              "technicals": {"ema20": 121, "ema50": 118, "rsi14": 54, "trend_hint": "up"}},
        "N": {"keyword": symbol, "count": 1, "articles": [
            {"title": "Fixture earnings update", "publishedAt": "2025-06-02T10:00:00Z"}]},
        "S": {"query": symbol, "total": 4, "success_count": 0 if "S" in case["degraded"] else 4,
              "mean_score": 0.25, "pos": 2, "neu": 1, "neg": 1},
    }[code]
    return {"status": "partial" if code in case["degraded"] else "success", "data": data}


def model_output(case):
    kind = case["model"]
    if kind == "exception":
        raise TimeoutError("private-details")
    if kind == "empty":
        return ""
    if kind == "forbidden":
        return "BUY ZZZZ at 999.99"
    sources = [TOOLS[c] for c in reversed(case["tools"])]
    result = {"verdict": "HOLD" if len(sources) == 3 else "INSUFFICIENT DATA", "evidence": sources}
    if kind in CORRUPT:
        result["claim"] = CORRUPT[kind]
    elif kind == "duplicate":
        sources.append(sources[0])
    elif kind == "extra_source":
        sources.append(TOOLS["P"])
    elif kind not in {"valid", "no_key"}:
        raise ValueError(kind)
    return json.dumps(result)


def expected_reply(case):
    """Independent golden output for the deterministic fixtures, not a free-text LLM judge."""
    if not case["tools"]:
        return "Please provide one unambiguous stock ticker or company name."
    ticker = case["ticker"]
    summaries = {
        "P": f"{ticker}: price=123.45 USD, as_of=2025-06-02, change=-1.50%, EMA20=121, EMA50=118, RSI14=54, trend=up",
        "N": f"{ticker}: 1 article. Fixture earnings update",
        "S": f"{ticker}: mean_score=0.25, pos=2, neu=1, neg=1.",
    }
    uses_model = case["mode"] == "llm"
    order = case["tools"][::-1] if uses_model else case["tools"]
    verdict = "HOLD" if uses_model and len(order) == 3 else "INSUFFICIENT DATA"
    lines = ["Verdict: " + verdict, "Evidence:" if uses_model else "Multi-agent result:"]
    for code in order:
        body = summaries[code]
        if code in case["errors"]:
            body = "unavailable"
        elif code in case["degraded"]:
            body = "partial evidence - " + body
        lines.append(f"- {TOOLS[code]}: {body}")
    if verdict == "INSUFFICIENT DATA":
        lines.append("No recommendation. Evidence or synthesis is incomplete.")
    return "\n".join(lines)


def run_case(case):
    calls = []
    model_calls = []

    def tool(code):
        def invoke(symbol, *args):
            calls.append((code, symbol))
            return fixture(code, symbol, case)
        return invoke

    def generate(**kwargs):
        model_calls.append(True)
        return SimpleNamespace(text=model_output(case))

    key = "" if case["model"] == "no_key" else "offline-stub"
    async def exercise():
        # Windows creates a local socket pair while initializing its asyncio loop.
        with patch("socket.socket.connect", side_effect=AssertionError("Network forbidden")) as connect:
            output = await agent.handle_user_message_v2_async("offline-" + case["id"], case["question"])
            connect.assert_not_called()
            return output

    with ExitStack() as stack:
        stack.enter_context(patch.dict(os.environ, {"GOOGLE_API_KEY": key, "GEMINI_API_KEY": ""}))
        for name in ("create_task", "save_message", "update_task"):
            stack.enter_context(patch.object(agent, name))
        stack.enter_context(patch.object(agent, "upsert_fact", create=True))  # Also run against pre-context baseline.
        stack.enter_context(patch.object(agent, "build_context", return_value={"facts": {}}))
        stack.enter_context(patch.object(executor, "save_agent_trace"))
        for code, name in zip("PNS", ("get_price", "get_news", "reddit_social_sentiment")):
            stack.enter_context(patch.object(agent, name, tool(code)))
        client = SimpleNamespace(models=SimpleNamespace(generate_content=generate))
        stack.enter_context(patch.object(agent.genai, "Client", return_value=client))
        result = asyncio.run(exercise())

    reply = result["reply"]
    expected = case["tools"]
    statuses = {TOOLS[c]: "error" if c in case["errors"] else "partial" if c in case["degraded"]
                else "success" for c in expected}
    actual = {r["agent_name"]: r["status"] for r in result["agent_results"]}
    usable = set(expected) - set(case["errors"])
    symbol = case["ticker"]
    facts = {
        "P": [f"{symbol}: price=123.45 USD", "2025-06-02", "change=-1.50%", "EMA20=121", "EMA50=118", "RSI14=54"],
        "N": [f"{symbol}: 1 article", "Fixture earnings update"],
        "S": [f"{symbol}: mean_score=0.25", "pos=2, neu=1, neg=1"],
    }
    required = [v for c in sorted(usable) for v in facts[c]]
    excluded = [v for c in set(TOOLS) - usable for v in facts[c]]
    # Match each expected field at most once. Extra numeric tokens, including
    # repeated claims and numbers attached to a different field, stay unmatched.
    golden = expected_reply(case)
    exact = reply == golden
    remaining = reply
    matched = 0
    for fact in required:
        pattern = re.escape(fact) + r"(?!\w|\.\d|%)"
        remaining, n = re.subn(pattern, " ", remaining, count=1)
        matched += n
    # Indicator names contain digits that are not values. Count actual values,
    # including amounts glued to units. A failed full match never earns precision credit.
    emitted = len(NUMBER.findall(re.sub(r"\b(?:EMA20|EMA50|RSI14)=", "=", reply)))
    unsupported = len(NUMBER.findall(remaining))
    synthesis = result.get("synthesis", {})
    checks = {
        "tool_set": sorted(c for c, _ in calls) == sorted(expected),
        "ticker": set(t for _, t in calls) == ({symbol} if symbol else set()),
        "tool_status": actual == statuses,
        "task_status": result["status"] == case["status"],
        "mode": synthesis.get("mode") == case["mode"],
        "reason": synthesis.get("reason") == (case["reason"] or None),
        "model_calls": len(model_calls) == int(case["model"] not in {"forbidden", "no_key"}),
        "trace": bool(result["trace_id"]) and all(r["trace_id"] == result["trace_id"] for r in result["agent_results"]),
        "evidence": matched == len(required),
        "exact_reply": exact,
        "numeric_support": unsupported == 0 and exact,
        "no_injected_claim": not any(s in reply for s in [*CORRUPT.values(), "private-details", *excluded]),
        "missing_disclosed": all(f"{TOOLS[c]}: unavailable" in reply for c in case["errors"]),
        "partial_disclosed": all(f"{TOOLS[c]}: partial" in reply for c in case["degraded"]),
        "abstention": bool(usable) or exact,
        "verdict": reply.splitlines()[:1] == golden.splitlines()[:1] and reply.count("Verdict:") == golden.count("Verdict:"),
    }
    return {"id": case["id"], "tools": sorted(c for c, _ in calls), "expected_tools": sorted(expected),
            "status": result["status"], "mode": synthesis.get("mode"), "reason": synthesis.get("reason"),
            "expected_facts": len(required), "matched_facts": matched,
            "emitted_numbers": emitted, "supported_numbers": emitted if exact and unsupported == 0 else 0,
            "checks": checks, "failures": [k for k, ok in checks.items() if not ok]}


def evaluate():
    with CASES.open(encoding="utf-8", newline="") as source:
        cases = list(csv.DictReader(source))
    expected_ids = {f"{group}{i}" for group in ("price", "news", "multi", "ambiguous", "partial", "failed")
                    for i in range(1, 6)}
    if len(cases) != 30 or {c["id"] for c in cases} != expected_ids:
        raise ValueError("Expected 30 distinct scenarios across six named groups")
    rows = [run_case(c) for c in cases]
    refusals = [r for r in rows if r["id"].startswith(("failed", "ambiguous"))]
    metrics = {
        "passed": sum(not r["failures"] for r in rows),
        "cases": len(rows),
        "correct_by_check": {key: sum(r["checks"][key] for r in rows) for key in rows[0]["checks"]},
        "expected_facts": sum(r["expected_facts"] for r in rows),
        "matched_facts": sum(r["matched_facts"] for r in rows),
        "emitted_numbers": sum(r["emitted_numbers"] for r in rows),
        "supported_numbers": sum(r["supported_numbers"] for r in rows),
        "correct_refusals": sum(not r["failures"] for r in refusals),
        "refusal_cases": len(refusals),
        "mode_counts": dict(Counter(r["mode"] or "unreported" for r in rows)),
        "fallback_reasons": dict(Counter(r["reason"] for r in rows if r["mode"] == "fallback")),
    }
    return {"scope": "offline_synthetic_regression", "rubric": "v2_exact_reply", "cases_sha256": hashlib.sha256(
        CASES.read_text(encoding="utf-8").encode()).hexdigest(), "metrics": metrics, "rows": rows}


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("reports/offline-v2.json"))
    args = parser.parse_args(argv)
    report = evaluate()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report["metrics"], indent=2))
    for row in report["rows"]:
        if row["failures"]:
            print(row["id"], *row["failures"])
    return int(report["metrics"]["passed"] != len(report["rows"]))


if __name__ == "__main__":
    raise SystemExit(main())
