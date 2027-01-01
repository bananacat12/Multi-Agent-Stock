from __future__ import annotations

import sys
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parents[1]
PARENT_DIR = PACKAGE_DIR.parent

if str(PARENT_DIR) not in sys.path:
    sys.path.insert(0, str(PARENT_DIR))


import pytest


@pytest.fixture(autouse=True)
def isolate_resilience_state():
    from my_agent.news.tool import news_cache
    from my_agent.orchestration.executor import market_breaker
    from my_agent.orchestration.resilience import provider_breaker
    from my_agent.price.tool import price_cache
    from my_agent.sentiment.tool import sentiment_cache

    def _reset() -> None:
        market_breaker.reset()
        provider_breaker.reset()
        price_cache.clear()
        news_cache.clear()
        sentiment_cache.clear()

    _reset()
    yield
    _reset()
