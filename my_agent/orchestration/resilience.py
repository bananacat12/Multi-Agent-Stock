from __future__ import annotations

from collections import OrderedDict
import copy
from dataclasses import dataclass, field
import math
import os
from threading import Event, Lock, local
import time
from typing import Any, Callable, Tuple

_telemetry_local = local()


def set_last_telemetry(agent_name: str, telemetry: dict[str, Any] | None) -> None:
    store = getattr(_telemetry_local, "by_agent", None)
    if store is None:
        store = {}
        _telemetry_local.by_agent = store
    store[agent_name] = sanitize_telemetry(telemetry)


def get_last_telemetry(agent_name: str) -> dict[str, Any] | None:
    store = getattr(_telemetry_local, "by_agent", None)
    if not isinstance(store, dict):
        return None
    val = store.get(agent_name)
    return dict(val) if isinstance(val, dict) else None


def pop_last_telemetry(agent_name: str) -> dict[str, Any] | None:
    store = getattr(_telemetry_local, "by_agent", None)
    if not isinstance(store, dict):
        return None
    val = store.pop(agent_name, None)
    return dict(val) if isinstance(val, dict) else None

CacheKey = Tuple[str, str, Tuple[Tuple[str, Any], ...]]

ALLOWED_PROVIDERS = frozenset({
    "alphavantage",
    "yfinance",
    "newsapi",
    "reddit",
    "yahoo_news_fallback",
    "sentim",
    "local_lexicon",
    "none",
})

ALLOWED_FALLBACK_REASONS = frozenset({
    "alphavantage_missing_key",
    "alphavantage_error",
    "alphavantage_circuit_open",
    "yfinance_circuit_open",
    "yfinance_error",
    "newsapi_missing_key",
    "newsapi_error",
    "newsapi_circuit_open",
    "reddit_unavailable",
    "reddit_circuit_open",
    "yahoo_news_circuit_open",
    "sentim_fallback_lexicon",
    "circuit_open",
    "coalesce_timeout",
    "invalid_input",
    "none",
})


def _env_float(name: str, default: float, *, minimum: float = 0.0, maximum: float = 86400.0) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = float(raw)
    except ValueError:
        return default
    if not math.isfinite(value):
        return default
    return max(minimum, min(maximum, value))


def make_cache_key(provider: str, ticker: str, params: dict[str, Any] | None = None) -> CacheKey:
    clean_provider = (provider or "").strip().lower()
    clean_ticker = (ticker or "").strip().upper()
    normalized = tuple(sorted((str(k), v) for k, v in (params or {}).items()))
    return (clean_provider, clean_ticker, normalized)


def sanitize_telemetry(raw: dict[str, Any] | None) -> dict[str, Any]:
    """Return a strictly allowlisted telemetry payload safe for logs, traces, and public reads."""
    source = raw if isinstance(raw, dict) else {}

    provider = source.get("provider_used")
    provider_used = provider if isinstance(provider, str) and provider in ALLOWED_PROVIDERS else "none"

    cache_hit = bool(source.get("cache_hit", False))

    reason = source.get("fallback_reason")
    if reason is None:
        fallback_reason: str | None = None
    elif isinstance(reason, str) and reason in ALLOWED_FALLBACK_REASONS:
        fallback_reason = None if reason == "none" else reason
    else:
        fallback_reason = None

    age_raw = source.get("data_age")
    if isinstance(age_raw, (int, float)) and not isinstance(age_raw, bool) and math.isfinite(age_raw) and age_raw >= 0:
        data_age: float | None = round(float(age_raw), 1)
    else:
        data_age = None

    return {
        "provider_used": provider_used,
        "cache_hit": cache_hit,
        "fallback_reason": fallback_reason,
        "data_age": data_age,
    }


@dataclass
class ProviderCircuitBreaker:
    failure_threshold: int = 3
    reset_after_s: float = 60.0
    failures: dict[str, int] = field(default_factory=dict)
    opened_at: dict[str, float] = field(default_factory=dict)
    lock: Any = field(default_factory=Lock)

    def _enabled(self) -> bool:
        return os.getenv("PROVIDER_BREAKER_ENABLED", "1") != "0"

    def allow(self, provider: str) -> bool:
        if not self._enabled():
            return True
        with self.lock:
            opened = self.opened_at.get(provider)
            if opened is None:
                return True
            if time.monotonic() - opened >= self.reset_after_s:
                # Half-open probe: re-stamp opened_at so concurrent callers wait until probe completes.
                self.opened_at[provider] = time.monotonic()
                return True
            return False

    def record_success(self, provider: str) -> None:
        with self.lock:
            self.failures.pop(provider, None)
            self.opened_at.pop(provider, None)

    def record_failure(self, provider: str) -> None:
        if not self._enabled():
            return
        with self.lock:
            count = min(self.failures.get(provider, 0) + 1, self.failure_threshold)
            self.failures[provider] = count
            if count >= self.failure_threshold:
                self.opened_at[provider] = time.monotonic()

    def reset(self) -> None:
        with self.lock:
            self.failures.clear()
            self.opened_at.clear()


provider_breaker = ProviderCircuitBreaker()


@dataclass
class _CacheEntry:
    value: dict[str, Any]
    telemetry: dict[str, Any]
    fetched_at: float
    expires_at: float


@dataclass
class _Flight:
    done: Event = field(default_factory=Event)
    result: dict[str, Any] | None = None
    telemetry: dict[str, Any] | None = None
    fetched_at: float = 0.0
    exception: BaseException | None = None


class ResilientCache:
    """Thread-safe split-TTL cache with single-flight coalescing and strict truthfulness."""

    def __init__(
        self,
        *,
        maxsize: int = 100,
        success_ttl_s: float = 300.0,
        error_ttl_s: float = 20.0,
        flight_timeout_s: float = 25.0,
        success_ttl_env: str = "PROVIDER_CACHE_SUCCESS_TTL_S",
        error_ttl_env: str = "PROVIDER_CACHE_ERROR_TTL_S",
    ) -> None:
        self.maxsize = max(1, int(maxsize))
        self.default_success_ttl_s = float(success_ttl_s)
        self.default_error_ttl_s = float(error_ttl_s)
        self.flight_timeout_s = float(flight_timeout_s)
        self.success_ttl_env = success_ttl_env
        self.error_ttl_env = error_ttl_env
        self._entries: OrderedDict[CacheKey, _CacheEntry] = OrderedDict()
        self._in_flight: dict[CacheKey, _Flight] = {}
        self._lock = Lock()

    def _success_ttl(self) -> float:
        return _env_float(self.success_ttl_env, self.default_success_ttl_s)

    def _error_ttl(self) -> float:
        return _env_float(self.error_ttl_env, self.default_error_ttl_s)

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)

    def __contains__(self, key: object) -> bool:
        with self._lock:
            entry = self._entries.get(key)  # type: ignore[arg-type]
            if entry is None:
                return False
            if time.monotonic() >= entry.expires_at:
                self._entries.pop(key, None)  # type: ignore[arg-type]
                return False
            return True

    def get_or_load(
        self,
        key: CacheKey,
        loader: Callable[[], tuple[dict[str, Any], dict[str, Any], bool]],
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        now = time.monotonic()
        with self._lock:
            entry = self._entries.get(key)
            if entry is not None:
                if now < entry.expires_at:
                    self._entries.move_to_end(key)
                    status = entry.value.get("status")
                    age = round(max(0.0, now - entry.fetched_at), 1) if status in ("success", "partial") else None
                    tel = sanitize_telemetry({**entry.telemetry, "cache_hit": True, "data_age": age})
                    return copy.deepcopy(entry.value), tel
                # Expired entry is evicted immediately — never serve stale data as success.
                self._entries.pop(key, None)

            existing = self._in_flight.get(key)
            if existing is not None:
                flight = existing
                is_leader = False
            else:
                flight = _Flight()
                self._in_flight[key] = flight
                is_leader = True

        if is_leader:
            try:
                result, raw_telemetry, cacheable_error = loader()
                fetched_at = time.monotonic()
                status = result.get("status") if isinstance(result, dict) else "error"
                data_age = 0.0 if status in ("success", "partial") else None
                base_telemetry = sanitize_telemetry({
                    **(raw_telemetry if isinstance(raw_telemetry, dict) else {}),
                    "cache_hit": False,
                    "data_age": data_age,
                })
                stored_result = copy.deepcopy(result)

                flight.result = stored_result
                flight.telemetry = dict(base_telemetry)
                flight.fetched_at = fetched_at

                ttl = 0.0
                if status in ("success", "partial"):
                    ttl = self._success_ttl()
                elif status == "error" and cacheable_error:
                    ttl = self._error_ttl()

                if ttl > 0.0:
                    with self._lock:
                        self._entries[key] = _CacheEntry(
                            value=copy.deepcopy(stored_result),
                            telemetry=dict(base_telemetry),
                            fetched_at=fetched_at,
                            expires_at=fetched_at + ttl,
                        )
                        self._entries.move_to_end(key)
                        while len(self._entries) > self.maxsize:
                            self._entries.popitem(last=False)

                return copy.deepcopy(stored_result), base_telemetry
            except BaseException as exc:
                flight.exception = exc
                raise
            finally:
                with self._lock:
                    if self._in_flight.get(key) is flight:
                        self._in_flight.pop(key, None)
                flight.done.set()

        # Follower path: wait for leader, never write to cache, never return None.
        completed = flight.done.wait(timeout=self.flight_timeout_s)
        if not completed:
            timeout_result = {
                "status": "error",
                "data": {},
                "error": "Provider request timed out.",
            }
            timeout_tel = sanitize_telemetry({
                "provider_used": "none",
                "cache_hit": False,
                "fallback_reason": "coalesce_timeout",
                "data_age": None,
            })
            return timeout_result, timeout_tel

        if flight.exception is not None:
            raise flight.exception

        if flight.result is None:
            fallback_result = {
                "status": "error",
                "data": {},
                "error": "Provider unavailable.",
            }
            fallback_tel = sanitize_telemetry({
                "provider_used": "none",
                "cache_hit": False,
                "fallback_reason": None,
                "data_age": None,
            })
            return fallback_result, fallback_tel

        status = flight.result.get("status") if isinstance(flight.result, dict) else "error"
        age = round(max(0.0, time.monotonic() - flight.fetched_at), 1) if status in ("success", "partial") else None
        follower_tel = sanitize_telemetry({
            **(flight.telemetry or {}),
            "cache_hit": True,
            "data_age": age,
        })
        return copy.deepcopy(flight.result), follower_tel
