from __future__ import annotations

from collections import OrderedDict
import os
import threading
import time
from dataclasses import dataclass, field


class RateLimitExceeded(Exception):
    pass


def int_setting(name: str, default: int, minimum: int, maximum: int) -> int:
    try:
        value = int(os.getenv(name, str(default)))
    except ValueError:
        value = default
    return min(max(value, minimum), maximum)


def rate_limit_requests() -> int:
    return int_setting("RATE_LIMIT_REQUESTS", 60, 1, 1000)


def rate_limit_window_seconds() -> int:
    return int_setting("RATE_LIMIT_WINDOW_SECONDS", 60, 1, 3600)


@dataclass
class InMemoryRateLimiter:
    requests: int
    window_seconds: int
    buckets: OrderedDict[str, list[float]] = field(default_factory=OrderedDict)
    max_buckets: int = 4096
    lock: threading.Lock = field(default_factory=threading.Lock)

    def check(self, identity: str) -> None:
        with self.lock:
            now = time.monotonic()
            window_start = now - self.window_seconds
            while self.buckets:
                oldest = next(iter(self.buckets.values()))
                if oldest[-1] > window_start:
                    break
                self.buckets.popitem(last=False)
            if identity not in self.buckets and len(self.buckets) >= self.max_buckets:
                raise RateLimitExceeded("Rate limit exceeded.")
            timestamps = [ts for ts in self.buckets.get(identity, []) if ts > window_start]
            if len(timestamps) >= self.requests:
                self.buckets[identity] = timestamps
                raise RateLimitExceeded("Rate limit exceeded.")
            timestamps.append(now)
            self.buckets[identity] = timestamps
            self.buckets.move_to_end(identity)

    def reset(self) -> None:
        with self.lock:
            self.buckets.clear()


_limiters: dict[str, InMemoryRateLimiter] = {}
_config_lock = threading.Lock()


def get_rate_limiter(category: str = "tasks") -> InMemoryRateLimiter:
    requests = {
        "tasks": rate_limit_requests(),
        "poll": int_setting("RATE_LIMIT_POLL_REQUESTS", 180, 1, 1000),
        "sse": int_setting("RATE_LIMIT_SSE_REQUESTS", 30, 1, 1000),
    }[category]
    window_seconds = rate_limit_window_seconds()
    with _config_lock:
        limiter = _limiters.get(category)
        if limiter is None or (limiter.requests, limiter.window_seconds) != (requests, window_seconds):
            limiter = InMemoryRateLimiter(requests=requests, window_seconds=window_seconds)
            _limiters[category] = limiter
        return limiter


def check_rate_limit(identity: str | None, category: str = "tasks") -> None:
    get_rate_limiter(category).check(identity or "anonymous")
