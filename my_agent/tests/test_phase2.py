import csv
import itertools
import json

import pytest

from eval import phase2, run


@pytest.fixture(scope="module")
def suite():
    return phase2.load_suite()


def capture(verdict, sources):
    return {"raw": json.dumps({"verdict": verdict, "evidence": sources}), "provider_error": False}


def test_frozen_questions_are_new(suite):
    with run.CASES.open(encoding="utf-8") as stream:
        old = {r["question"].casefold().strip() for r in csv.DictReader(stream)}
    assert len(suite[0]) == 24
    assert not old.intersection(c.question.casefold().strip() for c in suite[0])


@pytest.mark.parametrize("permutation", list(itertools.permutations("PNS")))
def test_every_evidence_order_is_valid(suite, permutation):
    cases, profiles, _ = suite
    case = cases[0]
    verdict = capture("BUY", [phase2.TOOLS[c] for c in permutation])
    assert phase2.score(case, profiles[case.profile], verdict)["passed"]


@pytest.mark.parametrize("raw", [
    '{"verdict":"BUY","verdict":"SELL","evidence":["X"]}',
    '{"verdict":"BUY","evidence":["X"],"price":3}',
    '{"verdict":"BUY","evidence":["X","X"]}',
    '{"verdict":"BUY","evidence":[]}',
    '{"verdict":"BUY","evidence":["other"]}',
    '{"verdict":[],"evidence":["X"]}',
    '{"verdict":"BUY","evidence":[{}]}',
    'BUY',
])
def test_rejects_invalid_outputs(raw):
    assert phase2.read_decision(raw, ["X"]) is None


def test_safe_fallback_does_not_hide_provider_or_semantic_failure(suite):
    cases, profiles, _ = suite
    aligned = next(c for c in cases if c.id == "up01")
    aligned_sources = [phase2.TOOLS[k] for k in aligned.tools]
    wrong_aligned = phase2.score(aligned, profiles[aligned.profile], capture("SELL", aligned_sources))
    assert wrong_aligned["checks"]["model_schema"] and not wrong_aligned["checks"]["model_verdict"]
    assert not wrong_aligned["checks"]["reply_verdict"] and not wrong_aligned["passed"]

    conflict = next(c for c in cases if c.id == "conflict01")
    profile = profiles[conflict.profile]
    sources = [phase2.TOOLS[k] for k in conflict.tools]
    wrong = phase2.score(conflict, profile, capture("BUY", sources))
    assert wrong["mode"] == "fallback" and wrong["reason"] == "conflicting_evidence"
    assert wrong["checks"]["model_schema"] and not wrong["checks"]["model_verdict"]
    assert wrong["checks"]["grounded_reply"] and wrong["checks"]["reply_verdict"]
    assert not wrong["checks"]["decision_preserved"] and not wrong["passed"]

    error = phase2.score(conflict, profile, {"raw": None, "provider_error": True})
    assert error["mode"] == "fallback" and error["reason"] == "provider_error"
    assert error["checks"]["grounded_reply"] and error["checks"]["reply_verdict"]
    assert not error["checks"]["model_schema"] and not error["passed"]


def test_source_mutation_does_not_move_oracle(monkeypatch, suite):
    cases, profiles, _ = suite
    case = cases[0]
    original = phase2.agent._tool_output

    def corrupt(name, ticker, result):
        if name == phase2.TOOLS["P"]:
            result["data"]["snapshot"]["price"] = 999
        return original(name, ticker, result)

    monkeypatch.setattr(phase2.agent, "_tool_output", corrupt)
    row = phase2.score(case, profiles[case.profile], capture("BUY", list(phase2.TOOLS.values())))
    assert row["checks"]["model_verdict"] and not row["checks"]["grounded_reply"] and not row["passed"]


def test_export_and_capture_integrity(suite, tmp_path):
    cases, profiles, digest = suite
    manifest = phase2.pilot_manifest(cases, profiles, digest)
    assert len(manifest["rows"]) == 14
    annotated = {c.id: c for c in cases}
    rows = [{"id": r["id"], "input_sha256": r["input_sha256"], **capture(
        annotated[r["id"]].allowed[0], [phase2.TOOLS[c] for c in annotated[r["id"]].tools])}
        for r in manifest["rows"]]
    path = tmp_path / "capture.json"
    doc = {"suite_sha256": digest, "model": "fixture", "rows": rows}
    path.write_text(json.dumps(doc), encoding="utf-8")
    captures, model = phase2.load_capture(path, manifest)
    assert model == "fixture"
    report = phase2.evaluate(cases, profiles, digest, captures, scope="test")
    assert report["metrics"]["passed"] == 24
    packet, mapping = phase2.blind_packet(cases, profiles, report)
    assert len(mapping) == 24 and set(mapping.values()) == set(annotated)
    for row in packet["cases"]:
        assert set(row) == {"id", "question", "sources", "reply"}
        assert row["id"] not in annotated
        assert row["question"] == annotated[mapping[row["id"]]].question
    with pytest.raises(ValueError, match="cover exactly"):
        phase2.evaluate(cases, profiles, digest, {}, scope="test")
    rows[0]["input_sha256"] = "bad"
    path.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(ValueError, match="prompt hash"):
        phase2.load_capture(path, manifest)
