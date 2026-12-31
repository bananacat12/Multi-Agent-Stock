"""Resolve anonymous buckets at the Render public ingress trust boundary."""
import os
from ipaddress import ip_address, ip_network

from starlette.requests import Request

_RENDER_PEER_NETWORKS = tuple(ip_network(cidr) for cidr in (
    "10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16",
))


def _parse_ip(value: str):
    try:
        return ip_address(value.strip())
    except ValueError:
        return None


def anonymous_peer(request: Request) -> str:
    peer = request.client.host if request.client else "unknown"
    render_host = os.getenv("RENDER_EXTERNAL_HOSTNAME")
    address = _parse_ip(peer)
    if (os.getenv("RENDER") != "true" or not render_host or address is None
            or not any(address in net for net in _RENDER_PEER_NETWORKS)):
        return peer

    # Only use edge metadata on the public Render hostname. If either header
    # is missing or disagrees, keep a single bounded bucket for the ingress.
    connecting = request.headers.getlist("cf-connecting-ip")
    forwarded = request.headers.getlist("x-forwarded-for")
    if request.url.hostname != render_host or len(connecting) != 1 or len(forwarded) != 1:
        return "render-ingress"
    client = _parse_ip(connecting[0])
    if client is None or not client.is_global or client != _parse_ip(forwarded[0].partition(",")[0]):
        return "render-ingress"
    return client.compressed
