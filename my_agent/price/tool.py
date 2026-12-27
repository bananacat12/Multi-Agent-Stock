from __future__ import annotations

import math
import os
from typing import Any, Dict, Literal

import pandas as pd
import requests
import yfinance as yf
from cachetools import TTLCache, cached

from ..orchestration.contracts import model_to_dict, normalize_tool_result

price_cache = TTLCache(maxsize=100, ttl=300)
AV_BASE = "https://www.alphavantage.co/query"

Interval = Literal["1d"]
Period = Literal["1mo", "3mo"]


def ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False).mean()


def rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0).rolling(period, min_periods=1).mean()
    loss = -delta.clip(upper=0).rolling(period, min_periods=1).mean()
    rs = gain / loss
    rsi_series = 100 - (100 / (1 + rs))
    rsi_series = rsi_series.where(loss != 0, 100.0)
    rsi_series = rsi_series.where((gain != 0) | (loss != 0), 50.0)
    return rsi_series


# Preserve case: GBp (pence) must never be silently interpreted as GBP.
SUPPORTED_CURRENCIES = frozenset(
    "USD CAD VND EUR GBP HKD JPY AUD SGD CHF CNY KRW TWD INR THB NZD BRL MXN SEK NOK DKK ZAR".split()
)


def _currency(value: Any) -> str:
    if not isinstance(value, str) or value not in SUPPORTED_CURRENCIES:
        raise ValueError("Unverified quote currency")
    return value


def _yf_currency(ticker, symbol: str) -> str:
    metadata = getattr(ticker, "history_metadata", None) or {}
    if metadata.get("symbol", symbol) != symbol:
        raise ValueError("Inconsistent quote symbol")
    value = metadata.get("currency")
    if not value:
        value = (getattr(ticker, "fast_info", None) or {}).get("currency")
    return _currency(value)


@cached(cache=price_cache)
def get_price(symbol: str, period: Period = "1mo", interval: Interval = "1d") -> Dict[str, Any]:
    clean_symbol = (symbol or "").strip().upper()
    if not clean_symbol or clean_symbol == "UNKNOWN":
        return model_to_dict(normalize_tool_result({"status": "error", "error_message": "Missing stock symbol."}))

    api_key = os.getenv("ALPHAVANTAGE_API_KEY")
    if api_key:
        try:
            # Lấy giá hiện tại
            quote_resp = requests.get(AV_BASE, params={
                "function": "GLOBAL_QUOTE",
                "symbol": clean_symbol,
                "apikey": api_key
            }, timeout=10)
            quote_resp.raise_for_status()
            quote = quote_resp.json().get("Global Quote", {})
            if quote and quote.get("01. symbol") == clean_symbol:
                # GLOBAL_QUOTE has no reliable currency. Use only a matching OVERVIEW.
                overview_resp = requests.get(AV_BASE, params={
                    "function": "OVERVIEW", "symbol": clean_symbol, "apikey": api_key
                }, timeout=10)
                overview_resp.raise_for_status()
                overview = overview_resp.json()
                if overview.get("Symbol") != clean_symbol:
                    raise ValueError("Unverified quote symbol")
                currency = _currency(overview.get("Currency"))
                # Lấy lịch sử để tính EMA/RSI
                hist_resp = requests.get(AV_BASE, params={
                    "function": "TIME_SERIES_DAILY",
                    "symbol": clean_symbol,
                    "outputsize": "compact",
                    "apikey": api_key
                }, timeout=10)
                hist_resp.raise_for_status()
                history = hist_resp.json()
                if history.get("Meta Data", {}).get("2. Symbol", clean_symbol) != clean_symbol:
                    raise ValueError("Inconsistent history symbol")
                hist_data = history.get("Time Series (Daily)", {})
                if hist_data:
                    closes = [float(v["4. close"]) for v in list(hist_data.values())[:60]]
                    close = pd.Series(list(reversed(closes)), dtype=float)
                    ema20 = float(ema(close, 20).iloc[-1])
                    ema50 = float(ema(close, 50).iloc[-1])
                    rsi14 = float(rsi(close, 14).iloc[-1])

                    trend = "Uptrend (EMA20 > EMA50)" if ema20 > ema50 else "Downtrend (EMA20 < EMA50)"
                    if rsi14 > 70:
                        trend += " | Overbought RSI>70"
                    elif rsi14 < 30:
                        trend += " | Oversold RSI<30"

                    price = float(quote["05. price"])
                    change = float(quote["09. change"])
                    change_pct = float(quote["10. change percent"].removesuffix("%"))
                    if price <= 0 or not all(math.isfinite(x) for x in (price, change, change_pct)):
                        raise ValueError("Invalid quote")

                    return model_to_dict(normalize_tool_result({
                        "status": "success",
                        "data": {
                            "symbol": clean_symbol,
                            "snapshot": {
                                "symbol": clean_symbol,
                                "price": price,
                                "currency": currency,
                                "change": change,
                                "change_percent": change_pct,
                                "timestamp": quote.get("07. latest trading day", ""),
                            },
                            "technicals": {
                                "ema20": ema20,
                                "ema50": ema50,
                                "rsi14": rsi14,
                                "trend_hint": trend,
                            },
                            "meta": {"period": period, "interval": interval, "rows": len(closes)},
                        },
                    }))
        except Exception:
            # Error details can include a request URL with its API key.
            pass

    # Fallback to yfinance if Alpha Vantage failed, returned empty, or key was missing
    try:
        ticker = yf.Ticker(clean_symbol)
        hist = ticker.history(period="3mo", interval="1d")
        if len(hist) < 2:
            return model_to_dict(normalize_tool_result({
                "status": "error",
                "error_message": "No quote history available."
            }))

        currency = _yf_currency(ticker, clean_symbol)
        close_series = hist['Close'].tail(60)
        price = float(close_series.iloc[-1])
        prev = float(close_series.iloc[-2])
        if not all(math.isfinite(x) and x > 0 for x in (price, prev)):
            raise ValueError("Invalid close")
        change = price - prev
        change_pct = (change / prev) * 100
        timestamp = close_series.index[-1].strftime("%Y-%m-%d")

        close = pd.Series(close_series.values, dtype=float)
        ema20 = float(ema(close, 20).iloc[-1])
        ema50 = float(ema(close, 50).iloc[-1])
        rsi14 = float(rsi(close, 14).iloc[-1])

        trend = "Uptrend (EMA20 > EMA50)" if ema20 > ema50 else "Downtrend (EMA20 < EMA50)"
        if rsi14 > 70:
            trend += " | Overbought RSI>70"
        elif rsi14 < 30:
            trend += " | Oversold RSI<30"

        return model_to_dict(normalize_tool_result({
            "status": "success",
            "data": {
                "symbol": clean_symbol,
                "snapshot": {
                    "symbol": clean_symbol,
                    "price": price,
                    "currency": currency,
                    "change": change,
                    "change_percent": change_pct,
                    "timestamp": timestamp,
                },
                "technicals": {
                    "ema20": ema20,
                    "ema50": ema50,
                    "rsi14": rsi14,
                    "trend_hint": trend,
                },
                "meta": {"period": period, "interval": interval, "rows": len(close_series)},
            },
        }))
    except Exception:
        return model_to_dict(normalize_tool_result({
            "status": "error",
            "error_message": "Verified price unavailable."
        }))