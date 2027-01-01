from __future__ import annotations

import os
from datetime import datetime, timedelta, timezone

from ..orchestration.contracts import normalize_tool_result, model_to_dict
from ..orchestration.resilience import (
    ResilientCache,
    make_cache_key,
    provider_breaker,
    set_last_telemetry,
)
from ..security.http_client import safe_get

news_cache = ResilientCache(maxsize=100, success_ttl_s=300.0, error_ttl_s=20.0)


def get_news(keyword: str, days: int = 3) -> dict:
    """Return recent financial news for a keyword using NewsAPI."""
    clean_keyword = (keyword or "").strip().upper()
    if not clean_keyword:
        set_last_telemetry("news_agent", {
            "provider_used": "none",
            "cache_hit": False,
            "fallback_reason": "invalid_input",
            "data_age": None,
        })
        return model_to_dict(normalize_tool_result({"status": "error", "error_message": "Missing keyword."}))

    api_key = os.getenv("NEWS_API_KEY")
    if not api_key:
        set_last_telemetry("news_agent", {
            "provider_used": "none",
            "cache_hit": False,
            "fallback_reason": "newsapi_missing_key",
            "data_age": None,
        })
        return model_to_dict(normalize_tool_result({"status": "error", "error_message": "Missing NEWS_API_KEY."}))

    clean_days = int(days)
    cache_key = make_cache_key("newsapi", clean_keyword, {"days": clean_days})

    def _load() -> tuple[dict, dict, bool]:
        if not provider_breaker.allow("newsapi"):
            return (
                model_to_dict(normalize_tool_result({"status": "error", "error_message": "News provider unavailable."})),
                {"provider_used": "none", "fallback_reason": "newsapi_circuit_open"},
                False,
            )

        url = "https://newsapi.org/v2/everything"
        params = {
            "q": clean_keyword,
            "language": "en",
            "sortBy": "publishedAt",
            "pageSize": 5,
            "from": (datetime.now(timezone.utc) - timedelta(days=clean_days)).strftime("%Y-%m-%d"),
            "apiKey": api_key,
        }

        try:
            res = safe_get(url, params=params, timeout=10)
            res.raise_for_status()
            data = res.json()
        except Exception:
            provider_breaker.record_failure("newsapi")
            return (
                model_to_dict(normalize_tool_result({"status": "error", "error_message": "News provider unavailable."})),
                {"provider_used": "none", "fallback_reason": "newsapi_error"},
                True,
            )

        if data.get("status") != "ok":
            provider_breaker.record_failure("newsapi")
            return (
                model_to_dict(
                    normalize_tool_result({"status": "error", "error_message": "News request rejected."})
                ),
                {"provider_used": "none", "fallback_reason": "newsapi_error"},
                True,
            )

        articles = [
            {
                "title": article.get("title"),
                "source": article.get("source", {}).get("name"),
                "url": article.get("url"),
                "publishedAt": article.get("publishedAt"),
                "description": article.get("description"),
            }
            for article in data.get("articles", [])
        ]

        provider_breaker.record_success("newsapi")
        payload = model_to_dict(
            normalize_tool_result(
                {
                    "status": "success",
                    "data": {
                        "keyword": clean_keyword,
                        "count": len(articles),
                        "articles": articles,
                    },
                }
            )
        )
        return payload, {"provider_used": "newsapi", "fallback_reason": None}, False

    result, telemetry = news_cache.get_or_load(cache_key, _load)
    set_last_telemetry("news_agent", telemetry)
    return result
