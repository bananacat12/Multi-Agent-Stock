from __future__ import annotations

import os
import re
import time
from typing import Any, Dict, List

from ..orchestration.contracts import model_to_dict, normalize_tool_result
from ..orchestration.resilience import (
    ResilientCache,
    make_cache_key,
    provider_breaker,
    set_last_telemetry,
)
from ..security.http_client import safe_get, safe_post

sentiment_cache = ResilientCache(maxsize=100, success_ttl_s=300.0, error_ttl_s=20.0)

RD_TIMEOUT = int(os.getenv("RD_TIMEOUT", "10"))
SENTI_TIMEOUT = int(os.getenv("SENTI_TIMEOUT", "10"))
SENTI_SLEEP_MS = int(os.getenv("SENTI_SLEEP_MS", "120"))
SENTI_ENDPOINT = os.getenv("SENTI_ENDPOINT", "")
REDDIT_SUBS_CSV = os.getenv("REDDIT_SUBS", "stocks,wallstreetbets,investing")
MIN_SUCCESS = int(os.getenv("SENTI_MIN_SUCCESS", "5"))
SENTI_RETRY = int(os.getenv("SENTI_RETRY", "1"))


def _safe(value: Any):
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, list):
        return [_safe(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _safe(item) for key, item in value.items()}
    return str(value)


def _dedup_keep_order(texts: List[str]) -> List[str]:
    seen = set()
    output = []
    for text in texts:
        cleaned = (text or "").strip()
        if not cleaned or cleaned in seen:
            continue
        seen.add(cleaned)
        output.append(cleaned)
    return output


def _fetch_reddit(query: str, limit: int) -> List[str]:
    subs = [sub.strip() for sub in (REDDIT_SUBS_CSV or "").split(",") if sub.strip()]
    subs = subs or ["stocks", "wallstreetbets", "investing"]
    per_sub = max(1, min(max(1, limit) // max(1, len(subs)), 25))
    headers = {"User-Agent": "adk-reddit-sentiment/1.0"}
    texts: List[str] = []

    for sub in subs:
        url = f"https://www.reddit.com/r/{sub}/search.json?q={query}&restrict_sr=1&sort=new&limit={per_sub}"
        try:
            response = safe_get(url, headers=headers, timeout=RD_TIMEOUT)
            if response.status_code == 429:
                time.sleep(1.0)
                continue
            response.raise_for_status()
            children = (response.json().get("data", {}) or {}).get("children", []) or []
            for child in children:
                data = child.get("data", {}) or {}
                title = (data.get("title") or "").strip()
                selftext = (data.get("selftext") or "").strip()
                text = title if title else selftext
                if text:
                    texts.append(text)
        except Exception:
            continue

    return _dedup_keep_order(texts)


def _fetch_yahoo_news_titles(query: str, limit: int) -> List[str]:
    url = "https://query1.finance.yahoo.com/v1/finance/search"
    params = {"q": query, "newsCount": max(1, min(limit, 20)), "quotesCount": 0}
    headers = {"User-Agent": "Mozilla/5.0"}
    try:
        response = safe_get(url, params=params, headers=headers, timeout=RD_TIMEOUT)
        response.raise_for_status()
        items = response.json().get("news") or []
    except Exception:
        return []
    texts = [(item.get("title") or "").strip() for item in items if isinstance(item, dict)]
    return _dedup_keep_order(texts)[:limit]


def _sentim_once(text: str, endpoint: str) -> Dict[str, Any]:
    url = endpoint.rstrip("/") + "/"
    headers = {"Accept": "application/json", "Content-Type": "application/json"}
    response = safe_post(url, json={"text": text}, headers=headers, timeout=SENTI_TIMEOUT)
    response.raise_for_status()
    result = response.json().get("result")
    if not isinstance(result, dict) or result.get("type") not in ("positive", "negative", "neutral"):
        raise ValueError("Invalid sentiment label")
    score = result.get("polarity")
    if type(score) not in (int, float) or not -1 <= score <= 1:
        raise ValueError("Invalid sentiment score")
    return {"label": result["type"], "score": float(score)}


def _sentim(text: str, endpoint: str) -> Dict[str, Any]:
    last_error = None
    for attempt in range(max(1, SENTI_RETRY)):
        try:
            return _sentim_once(text, endpoint)
        except Exception as exc:
            last_error = exc
            time.sleep(min(0.2 * (2**attempt), 2.0))
    raise last_error or RuntimeError("Sentim failed")


_POS = {
    "bull",
    "bullish",
    "buy",
    "bought",
    "call",
    "calls",
    "upgrade",
    "rally",
    "beat",
    "beats",
    "breakout",
    "support",
    "ath",
    "moon",
    "strong",
    "surge",
    "surges",
    "green",
    "gain",
    "gains",
    "rise",
    "rises",
    "higher",
    "outperform",
    "growth",
    "profit",
    "profits",
    "record",
    "recover",
    "recovers",
    "led",
    "lead",
    "leads",
}
_NEG = {
    "bear",
    "bearish",
    "sell",
    "sold",
    "put",
    "puts",
    "downgrade",
    "dump",
    "miss",
    "misses",
    "breakdown",
    "resistance",
    "crash",
    "tank",
    "weak",
    "red",
    "fud",
    "drop",
    "drops",
    "fall",
    "falls",
    "lower",
    "slip",
    "slips",
    "downside",
    "loss",
    "losses",
    "risk",
    "risks",
    "warn",
    "warns",
    "cut",
    "cuts",
    "decline",
    "declines",
    "underperform",
    "concern",
    "concerns",
}
_WORD_RE = re.compile(r"[a-z]+")


def _rule_score(text: str) -> float:
    tokens = set(_WORD_RE.findall((text or "").lower()))
    score = len(tokens & _POS) - len(tokens & _NEG)
    if score > 0:
        return min(1.0, 0.2 * score)
    if score < 0:
        return max(-1.0, 0.2 * score)
    return 0.0


def _score_local(texts: List[str]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for text in texts:
        score = _rule_score(text)
        label = "positive" if score > 0.05 else ("negative" if score < -0.05 else "neutral")
        rows.append({"text": text, "label": label, "score": score})
    return rows


def reddit_social_sentiment(
    query: str,
    max_items: int = 60,
    endpoint: str = "",
    min_success: int = 0,
    degraded_mode: bool = True,
) -> Dict[str, Any]:
    """Collect Reddit posts (with Yahoo Finance headline fallback) and score sentiment."""
    clean_query = (query or "").strip().upper()
    if not clean_query or clean_query == "UNKNOWN":
        set_last_telemetry("reddit_sentiment_agent", {
            "provider_used": "none",
            "cache_hit": False,
            "fallback_reason": "invalid_input",
            "data_age": None,
        })
        return model_to_dict(normalize_tool_result({"status": "error", "error_message": "Missing query."}))

    item_count = max(1, min(int(max_items or 60), 60))
    sentim_endpoint = (endpoint or SENTI_ENDPOINT).strip()
    cache_key = make_cache_key(
        "sentiment",
        clean_query,
        {
            "max_items": item_count,
            "endpoint_set": bool(sentim_endpoint),
            "min_success": int(min_success or 0),
            "degraded_mode": bool(degraded_mode),
        },
    )

    def _load() -> tuple[Dict[str, Any], Dict[str, Any], bool]:
        source = "reddit"
        source_note: str | None = None
        fallback_reason: str | None = None
        texts: List[str] = []

        if not provider_breaker.allow("reddit"):
            fallback_reason = "reddit_circuit_open"
        else:
            texts = _fetch_reddit(clean_query, item_count)
            if texts:
                provider_breaker.record_success("reddit")
            else:
                provider_breaker.record_failure("reddit")
                fallback_reason = "reddit_unavailable"

        if not texts:
            if not provider_breaker.allow("yahoo_news"):
                return (
                    model_to_dict(
                        normalize_tool_result(
                            {
                                "status": "error",
                                "error_message": "No matching Reddit posts were found.",
                                "data": {"source": "reddit", "total": 0},
                            }
                        )
                    ),
                    {"provider_used": "none", "fallback_reason": "yahoo_news_circuit_open"},
                    False,
                )
            texts = _fetch_yahoo_news_titles(clean_query, item_count)
            if texts:
                provider_breaker.record_success("yahoo_news")
                source = "yahoo_news_fallback"
                source_note = "Reddit unavailable; scored from Yahoo Finance headlines."
            else:
                provider_breaker.record_failure("yahoo_news")

        if not texts:
            return (
                model_to_dict(
                    normalize_tool_result(
                        {
                            "status": "error",
                            "error_message": "No matching Reddit posts were found.",
                            "data": {"source": "reddit", "total": 0},
                        }
                    )
                ),
                {"provider_used": "none", "fallback_reason": fallback_reason or "reddit_unavailable"},
                True,
            )

        if not sentim_endpoint:
            local_rows = _score_local(texts[:item_count])
            note = source_note or "Scored with built-in financial lexicon."
            payload = _summary_payload("success", clean_query, local_rows, len(local_rows), 0, [], note, source=source)
            return payload, {"provider_used": source, "fallback_reason": fallback_reason}, False

        results: List[Dict[str, Any]] = []
        errors: List[str] = []
        consecutive_errors = 0

        for index, text in enumerate(texts[:item_count]):
            try:
                result = _sentim(text, sentim_endpoint)
                results.append({"text": text, "label": result["label"], "score": result["score"]})
                consecutive_errors = 0
            except Exception:
                errors.append("sentiment_provider_error")
                results.append({"text": text, "label": "neutral", "score": 0.0, "error": "sentiment_provider_error"})
                consecutive_errors += 1
                if degraded_mode and consecutive_errors >= 3:
                    break
            if index + 1 < len(texts) and SENTI_SLEEP_MS > 0:
                time.sleep(SENTI_SLEEP_MS / 1000.0)

        valid = [result for result in results if "error" not in result]
        minimum_success = int(min_success or 0) or MIN_SUCCESS

        if len(valid) < minimum_success:
            if not degraded_mode:
                return (
                    model_to_dict(
                        normalize_tool_result(
                            {
                                "status": "error",
                                "error_message": f"Not enough valid sentiment samples (ok={len(valid)} < min={minimum_success}).",
                                "data": {
                                    "source": source,
                                    "total": len(results),
                                    "success_count": len(valid),
                                    "failed_count": len(results) - len(valid),
                                },
                            }
                        )
                    ),
                    {"provider_used": "none", "fallback_reason": "sentim_fallback_lexicon"},
                    True,
                )
            fallback = _score_local(texts[:item_count])
            note = f"{source_note} Used rule-based fallback." if source_note else "Used rule-based fallback."
            payload = _summary_payload("partial", clean_query, fallback, 0, len(results), errors, note, source=source)
            return payload, {"provider_used": "local_lexicon", "fallback_reason": "sentim_fallback_lexicon"}, False

        payload = _summary_payload("success", clean_query, valid, len(valid), len(results) - len(valid), errors, source_note, source=source)
        return payload, {"provider_used": "sentim", "fallback_reason": fallback_reason}, False

    result, telemetry = sentiment_cache.get_or_load(cache_key, _load)
    set_last_telemetry("reddit_sentiment_agent", telemetry)
    return result


def _summary_payload(
    status: str,
    query: str,
    rows: list[dict[str, Any]],
    success_count: int,
    failed_count: int,
    errors: list[str],
    note: str | None,
    source: str = "reddit",
) -> Dict[str, Any]:
    pos = sum(1 for row in rows if row["label"] == "positive")
    neg = sum(1 for row in rows if row["label"] == "negative")
    neu = sum(1 for row in rows if row["label"] == "neutral")
    mean = sum(float(row["score"]) for row in rows) / max(1, len(rows))
    top_pos = sorted(rows, key=lambda row: row["score"], reverse=True)[:3]
    top_neg = sorted(rows, key=lambda row: row["score"])[:3]
    return model_to_dict(
        normalize_tool_result(
            {
                "status": status,
                "data": {
                    "source": source,
                    "query": query,
                    "total": len(rows),
                    "success_count": success_count,
                    "failed_count": failed_count,
                    "mean_score": round(mean, 3),
                    "pos": int(pos),
                    "neu": int(neu),
                    "neg": int(neg),
                    "top_pos": _safe(top_pos),
                    "top_neg": _safe(top_neg),
                    "samples": _safe(rows[:10]),
                    "errors": _safe(errors),
                    "note": note,
                },
            }
        )
    )
