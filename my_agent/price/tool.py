from __future__ import annotations

import math
import os
from datetime import date, datetime, timezone
from threading import Lock
from time import monotonic
from typing import Any, Dict, Literal
from urllib.parse import urljoin

import pandas as pd
import yfinance as yf
from curl_cffi.requests import Session

from ..security.http_client import safe_get, validate_destination
from ..orchestration.contracts import model_to_dict, normalize_tool_result
from ..orchestration.planner import SYMBOL
from ..orchestration.resilience import (
    ResilientCache,
    make_cache_key,
    provider_breaker,
    set_last_telemetry,
)

price_cache = ResilientCache(maxsize=100, success_ttl_s=300.0, error_ttl_s=20.0)
AV_BASE = "https://www.alphavantage.co/query"

_YAHOO_HOSTS = frozenset({
    "fc.yahoo.com", "query1.finance.yahoo.com", "query2.finance.yahoo.com",
    "guce.yahoo.com", "consent.yahoo.com", "finance.yahoo.com",
})


class _YahooSession(Session):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._request_lock = Lock()

    def request(self, method, url, **kwargs):
        method = method.upper()
        follow = kwargs.get("allow_redirects") is not False and method in {"GET", "HEAD"}
        timeout = kwargs.get("timeout") or 10
        deadline = monotonic() + timeout
        if not self._request_lock.acquire(timeout=timeout):
            raise TimeoutError("Yahoo request queue deadline exceeded")
        try:
            for hop in range(4):
                validate_destination(url, _YAHOO_HOSTS)
                remaining = deadline - monotonic()
                if remaining <= 0:
                    raise TimeoutError("Yahoo request deadline exceeded")
                response = super().request(method, url, **{
                    **kwargs, "allow_redirects": False, "timeout": remaining,
                })
                location = response.headers.get("location")
                if not follow or response.status_code not in {301, 302, 303, 307, 308} or not location:
                    return response
                if hop == 3:
                    raise PermissionError("Yahoo redirect limit exceeded")
                url = urljoin(response.url or url, location)
                # The cookie jar determines which cookies apply to the new URL.
                # Never carry per-request headers, credentials or payload across a hop.
                kwargs = {}
        finally:
            self._request_lock.release()


_yahoo_session = _YahooSession(impersonate="chrome")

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


def _build_price_series(
    dates: list[str],
    close: pd.Series,
    ema20_series: pd.Series,
    ema50_series: pd.Series,
    max_points: int = 45,
) -> list[dict[str, Any]]:
    points: list[dict[str, Any]] = []
    start = max(0, len(dates) - max_points)
    for idx in range(start, len(dates)):
        c_val = round(float(close.iloc[idx]), 4)
        e20_val = round(float(ema20_series.iloc[idx]), 4)
        e50_val = round(float(ema50_series.iloc[idx]), 4)
        if all(math.isfinite(x) and x > 0 for x in (c_val, e20_val, e50_val)):
            points.append({
                "date": str(dates[idx]),
                "close": c_val,
                "ema20": e20_val,
                "ema50": e50_val,
            })
    return points if len(points) == len(dates) - start else []


# Preserve case: GBp (pence) must never be silently interpreted as GBP.
SUPPORTED_CURRENCIES = frozenset(
    "USD CAD VND EUR GBP HKD JPY AUD SGD CHF CNY KRW TWD INR THB NZD BRL MXN SEK NOK DKK ZAR".split()
)


def _trading_day(value: str) -> date:
    day = date.fromisoformat(value)
    if day.isoformat() != value:
        raise ValueError("Invalid history date")
    return day


def _historical_close(value: Any) -> float:
    if isinstance(value, bool):
        raise ValueError("Invalid historical close")
    amount = float(value)
    if not math.isfinite(amount) or not 0 < amount < 1e100:
        raise ValueError("Invalid historical close")
    return amount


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


def get_price(symbol: str, period: Period = "1mo", interval: Interval = "1d") -> Dict[str, Any]:
    clean_symbol = (symbol or "").strip().upper()
    if not SYMBOL.fullmatch(clean_symbol):
        set_last_telemetry("price_agent", {
            "provider_used": "none",
            "cache_hit": False,
            "fallback_reason": "invalid_input",
            "data_age": None,
        })
        return model_to_dict(normalize_tool_result({"status": "error", "error_message": "Missing stock symbol."}))

    series_enabled = os.getenv("PRICE_SERIES_ENABLED", "1") == "1"
    cache_key = make_cache_key(
        "price",
        clean_symbol,
        {"period": period, "interval": interval, "series_enabled": series_enabled},
    )

    def _load() -> tuple[Dict[str, Any], Dict[str, Any], bool]:
        fallback_reason: str | None = None
        api_key = os.getenv("ALPHAVANTAGE_API_KEY")
        if api_key:
            if not provider_breaker.allow("alphavantage"):
                fallback_reason = "alphavantage_circuit_open"
            else:
                try:
                    # Lấy giá hiện tại
                    quote_resp = safe_get(AV_BASE, params={
                        "function": "GLOBAL_QUOTE",
                        "symbol": clean_symbol,
                        "apikey": api_key
                    }, timeout=10)
                    quote_resp.raise_for_status()
                    quote = quote_resp.json().get("Global Quote", {})
                    if quote and quote.get("01. symbol") == clean_symbol:
                        # GLOBAL_QUOTE has no reliable currency. Use only a matching OVERVIEW.
                        overview_resp = safe_get(AV_BASE, params={
                            "function": "OVERVIEW", "symbol": clean_symbol, "apikey": api_key
                        }, timeout=10)
                        overview_resp.raise_for_status()
                        overview = overview_resp.json()
                        if overview.get("Symbol") != clean_symbol:
                            raise ValueError("Unverified quote symbol")
                        currency = _currency(overview.get("Currency"))
                        # Lấy lịch sử để tính EMA/RSI
                        hist_resp = safe_get(AV_BASE, params={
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
                            as_of = _trading_day(quote["07. latest trading day"])
                            history_rows = [(_trading_day(day), val) for day, val in hist_data.items()]
                            recent_items = sorted((day, val) for day, val in history_rows if day <= as_of)[-60:]
                            if len(recent_items) < 2:
                                raise ValueError("Insufficient history")
                            dates = [day.isoformat() for day, _ in recent_items]
                            closes = [_historical_close(val["4. close"]) for _, val in recent_items]
                            close = pd.Series(closes, dtype=float)
                            ema20_series = ema(close, 20)
                            ema50_series = ema(close, 50)
                            ema20 = float(ema20_series.iloc[-1])
                            ema50 = float(ema50_series.iloc[-1])
                            rsi14 = float(rsi(close, 14).iloc[-1])
                            series = (_build_price_series(dates, close, ema20_series, ema50_series)
                                      if series_enabled else [])

                            trend = "Uptrend (EMA20 > EMA50)" if ema20 > ema50 else "Downtrend (EMA20 < EMA50)"
                            if rsi14 > 70:
                                trend += " | Overbought RSI>70"
                            elif rsi14 < 30:
                                trend += " | Oversold RSI<30"

                            price = _historical_close(quote["05. price"])
                            change = float(quote["09. change"])
                            change_pct = float(quote["10. change percent"].removesuffix("%"))
                            if price <= 0 or not all(math.isfinite(x) for x in (price, change, change_pct)):
                                raise ValueError("Invalid quote")

                            provider_breaker.record_success("alphavantage")
                            payload = model_to_dict(normalize_tool_result({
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
                                    "series": series,
                                    "meta": {"period": period, "interval": interval, "rows": len(closes), "history_as_of": dates[-1]},
                                },
                            }))
                            return payload, {"provider_used": "alphavantage", "fallback_reason": None}, False
                    provider_breaker.record_failure("alphavantage")
                    fallback_reason = "alphavantage_error"
                except Exception:
                    # Error details can include a request URL with its API key.
                    provider_breaker.record_failure("alphavantage")
                    fallback_reason = "alphavantage_error"
        else:
            fallback_reason = "alphavantage_missing_key"

        # Fallback to yfinance if Alpha Vantage failed, returned empty, circuit opened, or key was missing
        if not provider_breaker.allow("yfinance"):
            return (
                model_to_dict(normalize_tool_result({
                    "status": "error",
                    "error_message": "Verified price unavailable."
                })),
                {"provider_used": "none", "fallback_reason": "yfinance_circuit_open"},
                False,
            )

        try:
            ticker = yf.Ticker(clean_symbol, session=_yahoo_session)
            hist = ticker.history(period="3mo", interval="1d")
            if len(hist) < 2:
                provider_breaker.record_failure("yfinance")
                return (
                    model_to_dict(normalize_tool_result({
                        "status": "error",
                        "error_message": "No quote history available."
                    })),
                    {"provider_used": "none", "fallback_reason": fallback_reason or "yfinance_error"},
                    True,
                )

            currency = _yf_currency(ticker, clean_symbol)
            close_series = hist["Close"].sort_index()
            close_series = close_series[close_series.index.date <= datetime.now(timezone.utc).date()].tail(60)
            if len(close_series) < 2 or len(set(close_series.index.date)) != len(close_series):
                raise ValueError("Invalid history dates")
            price = _historical_close(close_series.iloc[-1])
            prev = _historical_close(close_series.iloc[-2])
            if not all(math.isfinite(x) and x > 0 for x in (price, prev)):
                raise ValueError("Invalid close")
            change = price - prev
            change_pct = (change / prev) * 100
            timestamp = close_series.index[-1].strftime("%Y-%m-%d")

            close = pd.Series([_historical_close(value) for value in close_series], dtype=float)
            dates = [idx.strftime("%Y-%m-%d") for idx in close_series.index]
            ema20_series = ema(close, 20)
            ema50_series = ema(close, 50)
            ema20 = float(ema20_series.iloc[-1])
            ema50 = float(ema50_series.iloc[-1])
            rsi14 = float(rsi(close, 14).iloc[-1])
            series = (_build_price_series(dates, close, ema20_series, ema50_series)
                      if series_enabled else [])

            trend = "Uptrend (EMA20 > EMA50)" if ema20 > ema50 else "Downtrend (EMA20 < EMA50)"
            if rsi14 > 70:
                trend += " | Overbought RSI>70"
            elif rsi14 < 30:
                trend += " | Oversold RSI<30"

            provider_breaker.record_success("yfinance")
            payload = model_to_dict(normalize_tool_result({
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
                    "series": series,
                    "meta": {"period": period, "interval": interval, "rows": len(close_series), "history_as_of": dates[-1]},
                },
            }))
            return payload, {"provider_used": "yfinance", "fallback_reason": fallback_reason}, False
        except Exception:
            provider_breaker.record_failure("yfinance")
            return (
                model_to_dict(normalize_tool_result({
                    "status": "error",
                    "error_message": "Verified price unavailable."
                })),
                {"provider_used": "none", "fallback_reason": fallback_reason or "yfinance_error"},
                True,
            )

    result, telemetry = price_cache.get_or_load(cache_key, _load)
    set_last_telemetry("price_agent", telemetry)
    return result