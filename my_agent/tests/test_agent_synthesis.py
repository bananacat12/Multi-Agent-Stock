import io
import logging

import pytest

from my_agent.agent import _safe_provider_error_status, _summarize_results, _synthesize
from my_agent.orchestration.contracts import AgentResponse
from my_agent.observability.tracing import JsonFormatter


def response(agent_name="price_agent"):
    return AgentResponse(
        request_id="request",
        trace_id="trace",
        task_id="task",
        conversation_id="conv",
        agent_name=agent_name,
        status="success",
        data={"text": "TSLA: price=100 USD, change=1.00%, trend=Uptrend"},
        latency_ms=10,
    )


def test_safe_provider_error_status_allows_known_enum_only():
    assert _safe_provider_error_status(Exception()) == "unknown"
    error_type = type("ProviderError", (Exception,), {"status": "INVALID_ARGUMENT"})
    assert _safe_provider_error_status(error_type()) == "INVALID_ARGUMENT"
    error_type = type("ProviderError", (Exception,), {"status": "permission_denied"})
    assert _safe_provider_error_status(error_type()) == "PERMISSION_DENIED"
    error_type = type("ProviderError", (Exception,), {"status": "secret-bearing-provider-message"})
    assert _safe_provider_error_status(error_type()) == "unknown"


@pytest.mark.asyncio
async def test_synthesis_provider_log_contains_only_safe_status(monkeypatch):
    class ProviderError(Exception):
        code = 400
        status = "INVALID_ARGUMENT"
        message = "private provider detail"
        details = {"error": {"message": "private provider detail"}}

    def fail(*args, **kwargs):
        raise ProviderError("private provider detail")

    monkeypatch.setenv("GOOGLE_API_KEY", "test-key")
    monkeypatch.setattr("my_agent.agent._call_synthesis_llm", fail)
    stream = io.StringIO()
    logger = logging.Logger("test_synthesis_provider_log")
    handler = logging.StreamHandler(stream)
    handler.setFormatter(JsonFormatter())
    logger.addHandler(handler)
    monkeypatch.setattr("my_agent.agent.get_logger", lambda: logger)

    _, mode, reason, _ = await _synthesize("analyze TSLA", [response()])
    logged = stream.getvalue()

    assert mode == "fallback"
    assert reason == "provider_error"
    assert "type=ProviderError status=400 provider_status=INVALID_ARGUMENT" in logged
    assert "private provider detail" not in logged


@pytest.mark.asyncio
async def test_summarize_results_uses_llm_when_api_key_exists(monkeypatch):
    class FakeModels:
        def generate_content(self, model, contents, config):
            assert config["response_mime_type"] == "application/json"
            assert model == "test-model"
            assert "Subagent results JSON" in contents

            class Result:
                text = '{"verdict":"INSUFFICIENT DATA","evidence":["price_agent"]}'

            return Result()

    class FakeClient:
        def __init__(self, api_key, *, vertexai, http_options):
            assert vertexai is False
            assert http_options.base_url == "https://generativelanguage.googleapis.com"
            assert http_options.client_args["follow_redirects"] is False
            assert api_key == "test-key"
            self.models = FakeModels()

    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    monkeypatch.setenv("GOOGLE_API_KEY", "test-key")
    monkeypatch.setenv("ROOT_SYNTHESIS_MODEL", "test-model")
    monkeypatch.setattr("my_agent.agent.genai.Client", FakeClient)

    reply = await _summarize_results("analyze TSLA", [response()])

    assert reply.startswith("Verdict: INSUFFICIENT DATA\nEvidence:")
    assert "TSLA: price=100 USD" in reply


@pytest.mark.asyncio
async def test_summarize_results_uses_deepseek_when_configured(monkeypatch):
    class FakeResponse:
        def raise_for_status(self):
            return None

        def json(self):
            return {
                "choices": [
                    {"message": {"content": '{"verdict":"INSUFFICIENT DATA","evidence":["price_agent"]}'}}
                ]
            }

    def fake_post(url, *, json, headers, timeout, allow_redirects):
        assert url == "https://api.deepseek.com/chat/completions"
        assert json["model"] == "deepseek-chat"
        assert json["response_format"] == {"type": "json_object"}
        assert headers["Authorization"] == "Bearer ds-test-key"
        assert allow_redirects is False
        return FakeResponse()

    monkeypatch.setenv("DEEPSEEK_API_KEY", "ds-test-key")
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.setattr("my_agent.agent.safe_post", fake_post)

    reply = await _summarize_results("analyze TSLA", [response()])

    assert reply.startswith("Verdict: INSUFFICIENT DATA\nEvidence:")
    assert "TSLA: price=100 USD" in reply


@pytest.mark.asyncio
async def test_summarize_results_falls_back_without_api_key(monkeypatch):
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    reply = await _summarize_results("analyze TSLA", [response()])

    assert "Multi-agent result:" in reply
    assert "price_agent" in reply
