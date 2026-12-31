from __future__ import annotations

from urllib.parse import urlparse

import requests

ALLOWED_HOSTS = {
    "api.deepseek.com",
    "www.alphavantage.co",
    "www.sec.gov",
    "sec.gov",
    "newsapi.org",
    "www.reddit.com",
    "sentim-api.herokuapp.com",
    "query1.finance.yahoo.com",
    "query2.finance.yahoo.com",
}


def validate_destination(url: str, hosts=ALLOWED_HOSTS) -> None:
    target = urlparse(url)
    if (target.scheme != "https" or target.hostname not in hosts
            or target.port not in (None, 443) or target.username is not None
            or target.password is not None):
        raise PermissionError("Blocked outbound destination")


def safe_get(url: str, **kwargs):
    validate_destination(url)
    kwargs.setdefault("timeout", 10)
    kwargs["allow_redirects"] = False
    return requests.get(url, **kwargs)


def safe_post(url: str, **kwargs):
    validate_destination(url)
    kwargs.setdefault("timeout", 10)
    kwargs["allow_redirects"] = False
    return requests.post(url, **kwargs)
