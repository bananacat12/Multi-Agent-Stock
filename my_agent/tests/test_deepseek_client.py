from unittest.mock import Mock

from eval import capture_phase2b, deepseek_client, phase2


def response(code, body=None):
    result = Mock(status_code=code)
    result.json.return_value = body
    return result


def test_deepseek_json_usage_and_503_retry():
    cases, profiles, digest = phase2.load_suite()
    request = phase2.pilot_manifest(cases, profiles, digest)["rows"][0]
    raw = '{"verdict":"BUY","evidence":["price_agent","news_agent","reddit_sentiment_agent"]}'
    body = {"model": deepseek_client.MODEL, "choices": [{"message": {"content": raw}}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 30, "total_tokens": 130,
                      "prompt_cache_hit_tokens": 20, "completion_tokens_details": {"reasoning_tokens": 5}}}
    session = Mock()
    first = response(503)
    session.post.side_effect = [first, response(200, body)]
    with deepseek_client.DeepSeekClient(api_key="mock-key", session=session) as client:
        result = capture_phase2b.capture(
            client, deepseek_client.MODEL, {"suite_sha256": digest, "rows": [request]},
            retry_policy=capture_phase2b.RetryPolicy.retry_503(backoff_ms=0),
        )
    row = result["rows"][0]
    assert row["raw"] == raw and not row["provider_error"]
    assert [a["http_code"] for a in row["attempts"]] == [503, 200]
    assert row["usage"] == {"prompt_token_count": 100, "cached_content_token_count": 20,
                            "total_token_count": 130, "thoughts_token_count": 5, "candidates_token_count": 25}
    assert phase2.score(cases[0], profiles[cases[0].profile],
                        {"raw": row["raw"], "provider_error": False})["passed"]
    assert session.post.call_count == 2
    for call in session.post.call_args_list:
        assert call.args == (deepseek_client.ENDPOINT,)
        assert call.kwargs["json"]["response_format"] == {"type": "json_object"}
        assert call.kwargs["json"]["messages"] == [{"role": "user", "content": request["contents"]}]
        assert call.kwargs["json"]["thinking"] == {"type": "disabled"}
        assert not call.kwargs["allow_redirects"]
    first.json.assert_not_called()
    session.close.assert_called_once()


def test_deepseek_503_baseline_captures_error_once():
    session = Mock()
    session.post.return_value = response(503)
    manifest = {"suite_sha256": "test", "rows": [
        {"id": "a", "input_sha256": "test", "contents": "Return JSON", "config": {"response_mime_type": "application/json"}}
    ]}
    client = deepseek_client.DeepSeekClient(api_key="mock-key", session=session)
    row = capture_phase2b.capture(client, deepseek_client.MODEL, manifest)["rows"][0]
    assert row["provider_error"] and row["http_code"] == 503 and row["usage"] is None
    assert not row["retried"]
    session.post.assert_called_once()


def test_deepseek_missing_usage_and_token_types():
    assert deepseek_client.normalize_usage(None) is None
    assert deepseek_client.normalize_usage({"prompt_tokens": True}) is None
    assert deepseek_client.normalize_usage({"prompt_tokens": 10}) == {"prompt_token_count": 10}
    assert deepseek_client.normalize_usage({"completion_tokens": 2, "completion_tokens_details": {
        "reasoning_tokens": 3}}) is None
