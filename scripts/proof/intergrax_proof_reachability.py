# © Artur Czarnecki. All rights reserved.

"""Shared TCP/HTTP reachability probes for qualification and proof harnesses."""

from __future__ import annotations

import http.client
import socket
import urllib.error
import urllib.parse
import urllib.request


def tcp_reachable(host: str, port: int, timeout_seconds: float = 2.0) -> bool:
    """Return whether a TCP connection to ``host:port`` succeeds within the timeout."""
    try:
        with socket.create_connection((host, port), timeout=timeout_seconds):
            return True
    except (OSError, UnicodeError):  # UnicodeError: a host name that IDNA cannot encode
        return False


def redis_reachable(redis_url: str) -> bool:
    """Return whether the host and port of ``redis_url`` accept a TCP connection.

    A malformed URL is unreachable; it never raises, because the URL may hold a password.
    """
    try:
        parts = urllib.parse.urlsplit(redis_url)
        host, port = parts.hostname or "127.0.0.1", parts.port or 6379
    except ValueError:
        return False
    return tcp_reachable(host, port)


def without_credentials(url: str) -> str:
    """Return ``url`` without its userinfo; raises ``ValueError`` for a malformed URL."""
    parts = urllib.parse.urlsplit(url)
    return urllib.parse.urlunsplit(parts._replace(netloc=parts.netloc.rpartition("@")[2]))


def http_reachable(url: str, timeout_seconds: float = 3.0) -> bool:
    """Return whether ``url`` responds with an HTTP status in the 2xx–4xx range.

    Credentials in ``url`` are dropped before the probe, and no failure propagates: the URL may
    hold a secret that a traceback would print.
    """
    try:
        with urllib.request.urlopen(without_credentials(url), timeout=timeout_seconds) as response:
            return 200 <= int(response.status) < 500
    except urllib.error.HTTPError as error:
        return 200 <= error.code < 500
    except (OSError, http.client.HTTPException, ValueError):
        return False
