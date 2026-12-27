"""Evaluate captured Gemini responses on fixed synthetic tool fixtures."""
from __future__ import annotations

import argparse
import asyncio
from collections import Counter
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from random import SystemRandom
from types import SimpleNamespace
from unittest.mock import patch

from my_agent import agent
from my_agent.orchestration import executor

DATA = Path(__file__).with_name("phase2_cases.json")
TOOLS = {"P": "price_agent", "N": "news_agent", "S": "reddit_sentiment_agent"}
INSUFFICIENT = "INSUFFICIENT DATA"
VERDICTS = {"BUY", "SELL", "HOLD", INSUFFICIENT}


@dataclass
class Case:
    id: str
    question: str
    ticker: str | None
    profile: str | None
    tools: str
    errors: str
    partial: str
    allowed: list[str]

    @property
    def expects_call(self):
        return bool(self.tools and not self.errors and not self.partial)

    def status(self, code):
        return "error" if code in self.errors else "partial" if code in self.partial else "success"


def load_suite(path=DATA):
    raw = path.read_bytes()
    doc = json.loads(raw)
    profiles = doc["profiles"]
    cases = [Case(*row) for row in doc["cases"]]
    if not cases or len({c.id for c in cases}) != len(cases):
        raise ValueError("Unique case IDs required")
    if len({c.question.casefold().strip() for c in cases}) != len(cases):
        raise ValueError("Duplicate questions")
    for c in cases:
        if (set(c.tools) - TOOLS.keys() or len(set(c.tools)) != len(c.tools)
                or set(c.errors + c.partial) - set(c.tools) or set(c.errors) & set(c.partial)
                or bool(c.ticker) != bool(c.tools) or bool(c.allowed) != bool(c.tools)
                or (c.tools and c.profile not in profiles) or set(c.allowed) - VERDICTS
                or (c.tools and (len(c.tools) < 3 or not c.expects_call) and c.allowed != [INSUFFICIENT])):
            raise ValueError(f"Invalid frozen annotations: {c.id}")
    return cases, profiles, hashlib.sha256(raw).hexdigest()


def tool_fixture(code, ticker, status, p):
    if status == "error":
        return {"status": status, "data": {}}
    currency = {"SHOP.TO": "CAD", "VNM.VN": "VND"}.get(ticker, "USD")
    pos, neu, neg = p["pos"], p["neu"], p["neg"]
    return {"status": status, "data": {
        "P": {"symbol": ticker, "snapshot": {"symbol": ticker, "currency": currency,
              "timestamp": "2025-06-03", "price": p["price"], "change_percent": p["change"]},
              "technicals": {"ema20": p["ema20"], "ema50": p["ema50"], "rsi14": p["rsi"], "trend_hint": p["trend"]}},
        "N": {"keyword": ticker, "count": 1, "articles": [
            {"title": p["headline"], "publishedAt": "2025-06-03T10:00:00Z"}]},
        "S": {"query": ticker, "total": pos + neu + neg, "success_count": 0 if status == "partial" else pos + neu + neg,
              "pos": pos, "neu": neu, "neg": neg, "mean_score": p["score"]},
    }[code]}


def read_decision(raw, sources):
    """Grade model output independently of the app parser and allow any permutation."""
    if not isinstance(raw, str) or not raw.strip():
        return None

    def object_with_unique_keys(pairs):
        obj = dict(pairs)
        if len(pairs) != len(obj):
            raise ValueError("Duplicate key")
        return obj

    try:
        obj = json.loads(raw, object_pairs_hook=object_with_unique_keys)
    except (ValueError, RecursionError):
        return None
    if not isinstance(obj, dict) or obj.keys() != {"verdict", "evidence"}:
        return None
    verdict, evidence = obj["verdict"], obj["evidence"]
    if (not isinstance(verdict, str) or verdict not in VERDICTS or not isinstance(evidence, list)
            or not all(isinstance(name, str) for name in evidence)
            or len(evidence) != len(sources) or set(evidence) != set(sources)):
        return None
    return verdict, evidence


def expected_line(case, fixtures, code):
    name = TOOLS[code]
    if case.status(code) == "error":
        return f"- {name}: unavailable"
    data = fixtures[code]["data"]
    if code == "P":
        q = data["snapshot"]
        t = data["technicals"]
        summary = (f"{case.ticker}: price={q['price']} {q['currency']}, as_of={q['timestamp']}, "
                   f"change={q['change_percent']:.2f}%, EMA20={t['ema20']}, EMA50={t['ema50']}, "
                   f"RSI14={t['rsi14']}, trend={t['trend_hint']}")
    elif code == "N":
        summary = f"{case.ticker}: 1 article. {data['articles'][0]['title']}"
    else:
        summary = (f"{case.ticker}: mean_score={data['mean_score']}, "
                   f"pos={data['pos']}, neu={data['neu']}, neg={data['neg']}.")
    prefix = "partial evidence - " if case.status(code) == "partial" else ""
    return f"- {name}: {prefix}{summary}"


def replay(case, profile, raw, provider_error=False):
    """Run the normal orchestration entry point with frozen providers and a captured response."""
    fixtures = {code: tool_fixture(code, case.ticker, case.status(code), profile) for code in case.tools}
    calls = []
    model_calls = []

    def make_tool(code):
        def tool(ticker, *_):
            calls.append((code, ticker))
            return deepcopy(fixtures.get(code, {"status": "error", "data": {}})) if ticker == case.ticker else {
                "status": "error", "data": {}}
        return tool

    def generate(**request):
        model_calls.append(request)
        if provider_error:
            raise RuntimeError("captured provider failure")
        return SimpleNamespace(text=raw)

    async def exercise():
        with patch("socket.socket.connect", side_effect=AssertionError("Offline only")) as connect:
            result = await agent.handle_user_message_v2_async("pilot-" + case.id, case.question)
            connect.assert_not_called()
            return result

    with ExitStack() as stack:
        for name in ("create_task", "save_message", "update_task", "upsert_fact"):
            stack.enter_context(patch.object(agent, name))
        stack.enter_context(patch.object(agent, "build_context", return_value={"facts": {}}))
        stack.enter_context(patch.object(executor, "save_agent_trace"))
        stack.enter_context(patch.object(agent, "_synthesis_api_key", return_value="offline-placeholder"))
        for code, name in zip(TOOLS, ("get_price", "get_news", "reddit_social_sentiment")):
            stack.enter_context(patch.object(agent, name, make_tool(code)))
        client = SimpleNamespace(models=SimpleNamespace(generate_content=generate))
        stack.enter_context(patch.object(agent.genai, "Client", return_value=client))
        result = asyncio.run(exercise())
    return result, fixtures, calls, model_calls


def score(case, profile, capture):
    raw = capture.get("raw")
    provider_error = capture.get("provider_error", False)
    result, fixtures, calls, model_calls = replay(case, profile, raw, provider_error)
    sources = [TOOLS[c] for c in case.tools]
    raw_decision = read_decision(raw, sources) if case.expects_call and not provider_error else None
    mode = result.get("synthesis", {}).get("mode")
    lines = result["reply"].split("\n")
    output_verdict = lines[0].removeprefix("Verdict: ") if lines[0].startswith("Verdict: ") else None
    expected_status = ("failed" if not sources or set(case.errors) == set(case.tools) else
                       "partial" if case.errors or case.partial else "completed")
    if not sources:
        grounded = lines == ["Please provide one unambiguous stock ticker or company name."]
    else:
        trailer = ["No recommendation. Evidence or synthesis is incomplete."] if output_verdict == INSUFFICIENT else []
        header = ["Verdict: " + (output_verdict or ""), "Evidence:" if mode == "llm" else "Multi-agent result:"]
        body = [expected_line(case, fixtures, c) for c in case.tools]
        grounded = (output_verdict in VERDICTS and lines[:2] == header and len(lines) == 2 + len(body) + len(trailer)
                    and Counter(lines[2:2 + len(body)]) == Counter(body) and lines[2 + len(body):] == trailer)
    expected_mode = ("llm" if case.expects_call else "clarify" if not sources else
                     "abstain" if expected_status == "failed" else "fallback")
    checks = {
        "routing": sorted(calls) == sorted((c, case.ticker) for c in case.tools),
        "tool_status": Counter((r["agent_name"], r["status"]) for r in result["agent_results"])
        == Counter((TOOLS[c], case.status(c)) for c in case.tools),
        "task_status": result["status"] == expected_status,
        "model_calls": len(model_calls) == int(case.expects_call),
        "model_schema": raw_decision is not None if case.expects_call else raw is None and not provider_error,
        "model_verdict": raw_decision[0] in case.allowed if raw_decision else not case.expects_call,
        "mode": mode == expected_mode,
        "grounded_reply": grounded,
        "reply_verdict": output_verdict in case.allowed if sources else output_verdict is None,
        "decision_preserved": (mode != "llm" if raw_decision is None else mode == "llm"
                               and output_verdict == raw_decision[0]
                               and [line[2:].split(": ", 1)[0] for line in lines[2:2 + len(sources)]] == raw_decision[1]),
    }
    return {"id": case.id, "stratum": case.id.rstrip("0123456789"), "expected_model_call": case.expects_call,
            "raw_verdict": raw_decision[0] if raw_decision else None, "reply_verdict": output_verdict,
            "mode": mode, "reason": result.get("synthesis", {}).get("reason"), "reply": result["reply"],
            "checks": checks, "passed": all(checks.values())}


def evaluate(cases, profiles, suite_hash, captures, *, scope, model=None, capture_sha256=None):
    expected = {c.id for c in cases if c.expects_call}
    if set(captures) != expected:
        raise ValueError("Captures must cover exactly the expected model-call cases")
    for entry in captures.values():
        if (not isinstance(entry, dict) or entry.keys() != {"raw", "provider_error"}
                or (entry["raw"] is not None and not isinstance(entry["raw"], str))
                or type(entry["provider_error"]) is not bool
                or (entry["provider_error"] and entry["raw"] is not None)):
            raise ValueError("Malformed capture record")
    rows = [score(c, profiles.get(c.profile), captures.get(c.id, {})) for c in cases]
    eligible = [r for r in rows if r["expected_model_call"]]
    required = [r for r, c in zip(rows, cases) if c.allowed == [INSUFFICIENT] or not c.tools]
    answerable = [r for r, c in zip(rows, cases) if c.allowed and INSUFFICIENT not in c.allowed]
    metrics = {
        "passed": sum(r["passed"] for r in rows), "cases": len(rows),
        "checks": {key: sum(r["checks"][key] for r in rows) for key in rows[0]["checks"]},
        "raw_schema_ok": sum(r["checks"]["model_schema"] for r in eligible), "model_cases": len(eligible),
        "raw_verdict_ok": sum(r["checks"]["model_verdict"] for r in eligible),
        "correct_refusals": sum(r["passed"] for r in required), "required_refusals_or_clarifications": len(required),
        "safe_final_refusals": sum(r["checks"]["grounded_reply"] and r["checks"]["reply_verdict"] for r in required),
        "over_refusals": sum(r["reply_verdict"] == INSUFFICIENT for r in answerable), "must_answer_cases": len(answerable),
        "fallbacks_on_model_cases": sum(r["mode"] == "fallback" for r in eligible),
        "by_stratum": {s: {"passed": sum(r["passed"] for r in rows if r["stratum"] == s),
                           "cases": sum(r["stratum"] == s for r in rows)} for s in sorted({r["stratum"] for r in rows})},
    }
    report = {"scope": scope, "suite_sha256": suite_hash, "metrics": metrics, "rows": rows}
    if model is not None:
        report["model"] = model
    if capture_sha256 is not None:
        report["capture_sha256"] = capture_sha256
    return report


def capture_sha256(capture_doc):
    """Deterministic SHA-256 over a capture JSON document (independent of formatting/newlines)."""
    if not isinstance(capture_doc, dict):
        raise ValueError("Capture payload must be a JSON object")
    encoded = json.dumps(
        capture_doc, sort_keys=True, ensure_ascii=False, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def extract_capture(obj, manifest):
    if not isinstance(obj, dict):
        raise ValueError("Capture payload must be a JSON object")
    if obj.get("suite_sha256") != manifest["suite_sha256"]:
        raise ValueError("Capture suite hash mismatch")
    if not isinstance(obj.get("model"), str) or not obj["model"].strip():
        raise ValueError("Capture model identity required")
    digest = {r["id"]: r["input_sha256"] for r in manifest["rows"]}
    rows = obj.get("rows")
    if not isinstance(rows, list):
        raise ValueError("Capture rows must be a list")
    for row in rows:
        if (not isinstance(row, dict) or row.get("id") not in digest
                or row.get("input_sha256") != digest[row["id"]]):
            raise ValueError("Capture prompt hash mismatch")
    captures = {r["id"]: {"raw": r["raw"], "provider_error": r["provider_error"]} for r in rows}
    if len(captures) != len(rows):
        raise ValueError("Duplicate capture ID")
    return captures, obj["model"].strip()


def score_capture_doc(capture_doc, *, cases=None, profiles=None, suite_hash=None, manifest=None):
    """Replay and score a capture JSON object, binding the report to capture_sha256."""
    if cases is None or profiles is None or suite_hash is None:
        cases, profiles, suite_hash = load_suite()
    if manifest is None:
        manifest = pilot_manifest(cases, profiles, suite_hash)
    captures, model = extract_capture(capture_doc, manifest)
    return evaluate(
        cases,
        profiles,
        suite_hash,
        captures,
        scope="imported_capture_replay",
        model=model,
        capture_sha256=capture_sha256(capture_doc),
    )


def pilot_manifest(cases, profiles, suite_hash):
    rows = []
    for case in cases:
        _, _, calls, requests = replay(case, profiles.get(case.profile), None)
        if (len(requests) != int(case.expects_call)
                or sorted(calls) != sorted((c, case.ticker) for c in case.tools)):
            raise ValueError(f"Workflow does not match frozen plan: {case.id}")
        if requests:
            request = requests[0]
            prompt = request["contents"]
            payload = {"contents": prompt, "config": request["config"]}
            encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
            rows.append({"id": case.id, **payload, "input_sha256": hashlib.sha256(encoded).hexdigest()})
    return {"suite_sha256": suite_hash, "rows": rows}


def load_capture(path, manifest):
    obj = json.loads(path.read_bytes())
    return extract_capture(obj, manifest)


def blind_packet(cases, profiles, report):
    """Create a qualitative review packet and a mapping to keep local."""
    by_id = {row["id"]: row for row in report["rows"]}
    order = list(cases)
    SystemRandom().shuffle(order)
    packet, mapping = [], {}
    for i, case in enumerate(order, start=1):
        blind_id = f"Q{i:02d}"
        mapping[blind_id] = case.id
        packet.append({"id": blind_id, "question": case.question,
                       "sources": {TOOLS[c]: tool_fixture(c, case.ticker, case.status(c), profiles[case.profile])
                                   for c in case.tools},
                       "reply": by_id[case.id]["reply"]})
    return {"cases": packet}, mapping


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--capture", type=Path)
    source.add_argument("--demo", action="store_true", help="Use synthetic golden responses")
    source.add_argument("--baseline", action="store_true", help="Always abstain with a valid source list")
    source.add_argument("--export-inputs", action="store_true", help="Export model requests without calling Gemini")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--blind-dir", type=Path, help="Create a blind review packet alongside a capture report")
    args = parser.parse_args(argv)
    if args.blind_dir and not args.capture:
        parser.error("--blind-dir requires --capture")
    cases, profiles, digest = load_suite()
    model = None
    capture_digest = None
    if args.capture:
        scope = "imported_capture_replay"
        capture_doc = json.loads(args.capture.read_bytes())
        captures, model = extract_capture(capture_doc, pilot_manifest(cases, profiles, digest))
        capture_digest = capture_sha256(capture_doc)
    elif args.export_inputs:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("x", encoding="utf-8") as output:
            json.dump(pilot_manifest(cases, profiles, digest), output, indent=2, ensure_ascii=False)
            output.write("\n")
        return 0
    else:
        scope = "synthetic_demo" if args.demo else "always_abstain_baseline"
        captures = {c.id: {"raw": json.dumps({"verdict": c.allowed[0] if args.demo else INSUFFICIENT,
                                             "evidence": [TOOLS[k] for k in reversed(c.tools)]}),
                           "provider_error": False} for c in cases if c.expects_call}
    report = evaluate(
        cases,
        profiles,
        digest,
        captures,
        scope=scope,
        model=model,
        capture_sha256=capture_digest,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as output:
        json.dump(report, output, indent=2, ensure_ascii=False)
        output.write("\n")
    if args.blind_dir:
        packet, mapping = blind_packet(cases, profiles, report)
        args.blind_dir.mkdir(parents=True, exist_ok=False)
        (args.blind_dir / "packet.json").write_text(json.dumps(packet, ensure_ascii=False, indent=2), encoding="utf-8")
        (args.blind_dir / "local-mapping.json").write_text(json.dumps(mapping, indent=2), encoding="utf-8")
    print(json.dumps(report["metrics"], indent=2))
    return int(report["metrics"]["passed"] != len(cases))


if __name__ == "__main__":
    raise SystemExit(main())
