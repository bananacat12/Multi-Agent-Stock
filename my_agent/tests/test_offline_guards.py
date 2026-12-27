import json

import pytest

from eval import run
from my_agent import agent
from my_agent.orchestration.contracts import AgentResponse
from my_agent.orchestration.planner import build_plan


def response(name):
    return AgentResponse(agent_name=name, trace_id="t", task_id="task", request_id="r",
                         conversation_id="c", status="success", data={"text": "from tool"})


@pytest.mark.parametrize("raw", [
    "BUY at 4000",
    '{"verdict":"HOLD","verdict":"SELL","evidence":["price_agent"]}',
    '{"verdict":"BUY","evidence":["price_agent"]}',
    '{"verdict":"INSUFFICIENT DATA","evidence":[]}',
    '{"verdict":"INSUFFICIENT DATA","evidence":[{}]}',
    '{"verdict":"INSUFFICIENT DATA","evidence":["price_agent"],"price":999}',
    '{"verdict":"INSUFFICIENT DATA","evidence":["wrong_agent"]}',
    '{"verdict":"INSUFFICIENT DATA","evidence":["price_agent","price_agent"]}',
    'null',
])
def test_untrusted_model_cannot_set_facts_or_override_incomplete_coverage(raw):
    with pytest.raises(ValueError):
        agent._decode_decision(raw, [response("price_agent")])


def test_decision_can_reorder_but_not_rewrite_evidence():
    rows = [response(name) for name in run.TOOLS.values()]
    raw = json.dumps({"verdict": "HOLD", "evidence": [r.agent_name for r in reversed(rows)]})
    assert agent._decode_decision(raw, rows) == ("HOLD", rows[::-1])


@pytest.mark.parametrize("change", [
    {"price": float("nan")}, {"price": 0}, {"symbol": "MSFT"}, {"timestamp": ""}, {"currency": None},
])
def test_bad_price_snapshot_is_not_published(change):
    result = run.fixture("P", "AAPL", {"errors": "", "degraded": ""})
    result["data"]["snapshot"].update(change)
    output = agent._tool_output("price_agent", "AAPL", result)
    assert output["tool_result"]["status"] == "error"
    assert "123.45" not in output["text"]


def test_empty_news_is_not_full_evidence():
    news = {"status": "success", "data": {"count": 0, "keyword": "TSLA", "articles": []}}
    assert agent._tool_output("news_agent", "TSLA", news)["tool_result"]["status"] == "partial"


def test_ambiguous_symbols_do_not_reuse_previous_ticker():
    assert not build_plan("c", "t", "r", "TSLA vs $NVDA", facts={"ticker": "META"})
    assert build_plan("c", "t", "r", "tin mới", facts={"ticker": "META"})[0].payload["ticker"] == "META"


def test_scorer_rejects_extra_unsupported_number(monkeypatch):
    original = agent._render
    monkeypatch.setattr(agent, "_render", lambda *a, **kw: original(*a, **kw) + " other=321.76")
    case = dict(id="guard", question="price TSLA", ticker="TSLA", tools="P", errors="", degraded="",
                model="valid", status="completed", mode="llm", reason="")
    row = run.run_case(case)
    assert row["matched_facts"] == row["expected_facts"]
    assert set(row["failures"]) == {"numeric_support", "exact_reply"}
    assert row["supported_numbers"] == 0 < row["emitted_numbers"]
