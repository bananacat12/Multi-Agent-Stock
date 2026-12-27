"""DeepSeek transport for the existing Phase 2 capture interface."""
from types import SimpleNamespace

import requests
from google.genai.errors import APIError

ENDPOINT = "https://api.deepseek.com/chat/completions"
MODEL = "deepseek-flash"
REQUEST_PROFILE = {
    "provider": "deepseek", "model": MODEL, "response_format": {"type": "json_object"},
    "thinking": {"type": "disabled"}, "max_tokens": 256,
}


def normalize_usage(raw):
    if not isinstance(raw, dict):
        return None

    def count(value):
        return value if type(value) is int and value >= 0 else None

    out = {}
    for src, dest in (("prompt_tokens", "prompt_token_count"), ("total_tokens", "total_token_count"),
                      ("prompt_cache_hit_tokens", "cached_content_token_count")):
        n = count(raw.get(src))
        if n is not None:
            out[dest] = n
    detail = raw.get("completion_tokens_details")
    thoughts = count(detail.get("reasoning_tokens")) if isinstance(detail, dict) else None
    completion = count(raw.get("completion_tokens"))
    if completion is not None:
        if thoughts is None:
            out["candidates_token_count"] = completion
        elif thoughts <= completion:
            out["thoughts_token_count"] = thoughts
            out["candidates_token_count"] = completion - thoughts
    return out or None


class DeepSeekClient:
    """Expose one HTTP attempt per call. The capture runner owns retries."""

    def __init__(self, *, api_key, session=None):
        self._session = requests.Session() if session is None else session
        self._key = api_key
        self.models = self

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self._session.close()

    def generate_content(self, *, model, contents, config):
        if model != MODEL or config.get("response_mime_type") != "application/json":
            raise ValueError("Unexpected model or response format")
        http = config.get("http_options")
        timeout_ms = getattr(http, "timeout", None)
        if type(timeout_ms) is not int or timeout_ms <= 0:
            raise ValueError("Explicit HTTP timeout required")
        body = {k: v for k, v in REQUEST_PROFILE.items() if k != "provider"}
        body["messages"] = [{"role": "user", "content": contents}]
        response = self._session.post(
            ENDPOINT, json=body, headers={"Authorization": "Bearer " + self._key},
            timeout=timeout_ms / 1000, allow_redirects=False,
        )
        if response.status_code != 200:
            raise APIError(response.status_code, {"error": {"message": "DeepSeek request failed"}})
        obj = response.json()
        choices = obj.get("choices", [])
        text = choices[0]["message"].get("content") if choices else None
        return SimpleNamespace(
            text=text if isinstance(text, str) else None,
            model_version=obj.get("model"),
            sdk_http_response=SimpleNamespace(status_code=response.status_code),
            usage_metadata=normalize_usage(obj.get("usage")),
        )
