"""LAN-only camera URL validation and credential masking helpers."""

from __future__ import annotations

import ipaddress
import socket
from urllib.parse import urlparse, urlunparse

ALLOWED_SCHEMES = {"rtsp", "http", "https"}


def _is_lan_ip(ip_obj: ipaddress.IPv4Address | ipaddress.IPv6Address, allow_loopback: bool) -> bool:
    if ip_obj.is_unspecified or ip_obj.is_multicast:
        return False
    if ip_obj.is_loopback:
        return allow_loopback
    if ip_obj.is_link_local:
        # Block cloud metadata endpoint 169.254.169.254 explicitly
        if str(ip_obj) == "169.254.169.254":
            return False
        return True
    return ip_obj.is_private


def validate_lan_camera_url(url: str, *, allow_loopback: bool = True, resolve_dns: bool = True) -> str:
    """Validate that a camera endpoint uses an allowed scheme and resolves only to LAN addresses.

    Rejects public internet targets, file://, metadata endpoints, and malformed URLs.
    """
    raw = (url or "").strip()
    if not raw:
        raise ValueError("Camera URL must not be empty.")
    parsed = urlparse(raw)
    scheme = (parsed.scheme or "").lower()
    if scheme not in ALLOWED_SCHEMES:
        raise ValueError(f"Unsupported camera URL scheme {scheme!r}; allowed: {sorted(ALLOWED_SCHEMES)}.")
    host = parsed.hostname
    if not host:
        raise ValueError("Camera URL must include a valid LAN host or IP address.")

    # Direct IP literal check first
    try:
        ip_obj = ipaddress.ip_address(host)
    except ValueError:
        ip_obj = None

    if ip_obj is not None:
        if not _is_lan_ip(ip_obj, allow_loopback=allow_loopback):
            raise ValueError(f"Camera host {host!r} is not a permitted LAN address.")
        return raw

    host_lower = host.lower()
    if host_lower in ("localhost", "localhost.localdomain"):
        if not allow_loopback:
            raise ValueError("Loopback camera URLs are disabled.")
        return raw

    if not resolve_dns:
        if host_lower.endswith(".local") or host_lower.endswith(".lan"):
            return raw
        raise ValueError(f"Camera host {host!r} must be a private LAN IP or .local/.lan hostname.")

    try:
        infos = socket.getaddrinfo(host, parsed.port or (554 if scheme == "rtsp" else 80), type=socket.SOCK_STREAM)
    except OSError as exc:
        raise ValueError(f"Could not resolve LAN camera hostname {host!r}: {exc}") from exc

    if not infos:
        raise ValueError(f"Camera hostname {host!r} did not resolve to any address.")

    for info in infos:
        addr_str = info[4][0]
        try:
            resolved_ip = ipaddress.ip_address(addr_str)
        except ValueError as exc:
            raise ValueError(f"Invalid resolved address {addr_str!r} for {host!r}.") from exc
        if not _is_lan_ip(resolved_ip, allow_loopback=allow_loopback):
            raise ValueError(f"Camera host {host!r} resolves to non-LAN address {addr_str!r}.")

    return raw


def redact_url(url: str) -> str:
    """Mask any embedded username/password in a camera URL before logging or returning via API."""
    if not url:
        return ""
    parsed = urlparse(url)
    if parsed.username is None and parsed.password is None:
        return url
    host = parsed.hostname or ""
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    netloc = f"***@{host}"
    if parsed.port is not None:
        netloc = f"{netloc}:{parsed.port}"
    return urlunparse((parsed.scheme, netloc, parsed.path, parsed.params, parsed.query, parsed.fragment))
