from __future__ import annotations

import re
import unicodedata
from typing import Any

from .contracts import AgentRequest

COMMON_TICKERS = {
    "APPLE": "AAPL",
    "MICROSOFT": "MSFT",
    "GOOGLE": "GOOGL",
    "ALPHABET": "GOOGL",
    "AMAZON": "AMZN",
    "TESLA": "TSLA",
    "NVIDIA": "NVDA",
    "META": "META",
    "FACEBOOK": "META",
    "NETFLIX": "NFLX",
}

AGENT_TIMEOUTS = {
    "price_agent": 20.0,
    "news_agent": 20.0,
    "reddit_sentiment_agent": 35.0,
}


def sanitize_user_text(text: str, max_chars: int = 1000) -> str:
    normalized = " ".join((text or "").split())
    if len(text or "") > max_chars or "\x00" in normalized:
        raise ValueError("Yeu cau qua dai, vui long tom tat duoi 1000 ky tu.")
    return normalized


def _normalize(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", text) if not unicodedata.combining(c)).translate(
        str.maketrans("đĐ", "dD")
    )


# Use the same whole-token grammar as the web form. Unrecognized free text
# must never be truncated into a different security or override conversation facts.
SYMBOL = re.compile(r"[A-Z]{1,5}(?:[.-][A-Z]{1,3})?", re.ASCII)
KNOWN = set(COMMON_TICKERS.values()) | {"AMD", "IBM", "GOOG", "FPT", "VNM", "SHOP"}
FOLLOW_UP = re.compile(
    r"(?:(?:any|latest|more|full) )?(?:news|price(?: and ema)?|stock price|technicals?|ema|rsi|"
    r"(?:market |reddit )?sentiment|reddit|refresh|update|"
    r"tin(?: moi(?: nhat)?)?|gia(?: co phieu)?|how much is it|what about it)"
    r"(?: please| today| now)?", re.IGNORECASE
)


def _contextual(text: str) -> bool:
    normalized = _normalize(text).lower().rstrip("?! .")
    parts = re.split(r"\s+(?:and|va)\s+|\s*[,;&+]\s*", normalized)
    return bool(FOLLOW_UP.fullmatch(normalized) or all(FOLLOW_UP.fullmatch(part) for part in parts))


def _tickers(text: str) -> set[str] | None:
    """None means invalid or ambiguous input. An empty set permits a contextual follow-up."""
    if _contextual(text):
        return set()
    symbols = set()
    tokens = re.split(r"[\s,;!?()]+", text)
    prose = _normalize(re.sub(r"\$[^\s,;!?()]+", " ", text)).lower()
    if re.search(r"\b(or|vs|versus|hay|compare|so sanh)\b", prose):
        return None
    # An unknown short word joined to a ticker may be a second symbol. Permit
    # combinations of intents, but never silently select one side of a comparison.
    joined = bool(re.search(r"\b(and|va)\b|[,;&+]", prose))
    unresolved = False
    for token in filter(None, tokens):
        explicit = token.startswith("$")
        word = token[1:] if explicit else token
        if any(ch.isdigit() for ch in word) and not re.fullmatch(r"(?:rsi|ema)[0-9]+", token, re.I):
            return None
        if "$" in word or "/" in word:
            return None
        if explicit or "." in word or "-" in word:
            if not explicit and not word.isupper():
                if re.fullmatch(r"[a-z]+-[a-z]+", word) and not SYMBOL.fullmatch(word.upper()):
                    continue
                return None
            if not word.isascii() or not SYMBOL.fullmatch(word.upper()):
                return None
            symbols.add(word.upper())
        elif word.isascii():
            upper = word.upper()
            if upper in COMMON_TICKERS:
                symbols.add(COMMON_TICKERS[upper])
            elif upper in KNOWN:
                symbols.add(upper)
            elif SYMBOL.fullmatch(upper) and upper not in {
                "PRICE", "NEWS", "TIN", "MOI", "GIA", "STOCK", "RSI", "EMA", "USD",
                "BUY", "SELL", "HOLD", "AND", "OR", "VS", "ANY", "MUCH", "HOW", "IS", "IT",
                "I", "FOR", "THE", "WHAT", "TODAY", "NOW", "SHOW", "ME", "ABOUT", "VA", "CAM",
                "XUC", "PHAN", "TICH", "CO", "PHIEU", "Y", "KIEN", "NEN", "MUA", "BAN", "KHONG",
            }:
                if word.isupper() and not joined:
                    symbols.add(upper)
                else:
                    unresolved = True
    if joined and unresolved:
        return None
    return symbols


def extract_ticker(text: str) -> str | None:
    symbols = _tickers(text)
    return next(iter(symbols)) if symbols and len(symbols) == 1 else None


def _selected_agents(text: str) -> list[str]:
    lower = _normalize(text).lower()
    lower = re.sub(r"\bdanh gia\b", " ", lower)
    lower = re.sub(r"\bmarket\s+sentiment\b", "sentiment", lower)
    intents = {
        "price_agent": r"\b(price|gia|rsi\d*|ema\d*|technicals?|how much)\b",
        "news_agent": r"\b(news|tin|articles?|market)\b",
        "reddit_sentiment_agent": r"\b(sentiment|reddit|cam xuc|y kien)\b",
    }
    if re.search(r"\b(refresh|update)\b", lower):
        return list(intents)
    return [name for name, pattern in intents.items() if re.search(pattern, lower)] or list(intents)


def build_plan(
    conversation_id: str,
    task_id: str,
    trace_id: str,
    user_text: str,
    facts: dict[str, str] | None = None,
) -> list[AgentRequest]:
    clean_text = sanitize_user_text(user_text)
    symbols = _tickers(clean_text)
    if symbols is None or len(symbols) > 1:
        return []
    ticker = next(iter(symbols), None)
    if not ticker and _contextual(clean_text):
        ticker = (facts or {}).get("ticker")
    if not isinstance(ticker, str) or not SYMBOL.fullmatch(ticker):
        return []

    agents = _selected_agents(re.sub(r"\$\S+", "", clean_text))
    requests: list[AgentRequest] = []

    for agent_name in agents:
        payload: dict[str, Any] = {"user_text": clean_text, "ticker": ticker}
        if agent_name == "price_agent":
            payload.update({"symbol": ticker, "period": "1mo", "interval": "1d"})
        elif agent_name == "news_agent":
            payload.update({"keyword": ticker if ticker != "UNKNOWN" else clean_text, "days": 3})
        elif agent_name == "reddit_sentiment_agent":
            payload.update({"query": ticker, "max_items": 60})
        requests.append(
            AgentRequest(
                trace_id=trace_id,
                task_id=task_id,
                conversation_id=conversation_id,
                agent_name=agent_name,  # type: ignore[arg-type]
                payload=payload,
                timeout_s=AGENT_TIMEOUTS[agent_name],
            )
        )
    return requests
