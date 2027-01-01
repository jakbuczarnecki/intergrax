# © Artur Czarnecki. All rights reserved.

"""One authenticated HTTP exchange of a read-only connection (SFP-S9-03).

Built on the platform's guarded ``httpx`` client, with no redirect, no proxy from the environment and a
bounded answer. Nothing is raised here: a failure comes back as a code without any text of the library,
the system or the credential, so no exception chain and no frame of a caller can carry them.
"""

from __future__ import annotations

import base64
import logging
import re
import time
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from urllib.parse import quote

import httpx
from intergrax.contracts.background_egress_guard import BackgroundEgressRefusedError
from intergrax.utils.egress_http_clients import build_egress_client

from .connection_egress import Endpoint

MAX_ANSWER_BYTES = 5 * 1024 * 1024
_CREDENTIAL = re.compile(r"[\x21-\x7e]{1,8192}")
_WINDOW = 8
# The HTTP libraries log response headers and addresses; a system may repeat the credential in them.
_WIRE_LOGGERS = ("httpx", "httpcore.connection", "httpcore.http11", "httpcore.http2")


@dataclass(frozen=True, slots=True)
class Answer:
    status: int
    body: bytes


@dataclass(frozen=True, slots=True)
class Failure:
    code: str
    message: str


def carries_credential(text: str, credential: str) -> bool:
    """Whether ``text`` holds a part of the credential, plain, URL-encoded, hex or base64."""
    raw = credential.encode("utf-8")
    forms = (credential, quote(credential, safe=""), raw.hex(), base64.b64encode(raw).decode("ascii").rstrip("="))
    return any(form[at : at + _WINDOW] in text for form in forms for at in range(max(1, len(form) - _WINDOW + 1)))


class _WithoutCredential(logging.Filter):
    def __init__(self, credential: str) -> None:
        super().__init__()
        self._credential = credential

    def filter(self, record: logging.LogRecord) -> bool:
        return not carries_credential(record.getMessage(), self._credential)


@contextmanager
def _guarded_logs(credential: str) -> Iterator[None]:
    guard = _WithoutCredential(credential)
    loggers = [logging.getLogger(name) for name in _WIRE_LOGGERS]
    for logger in loggers:
        logger.addFilter(guard)
    try:
        yield
    finally:
        for logger in loggers:
            logger.removeFilter(guard)


def exchange(
    endpoint: Endpoint,
    address: str,
    method: str,
    path: str,
    query: Mapping[str, str],
    credential: str,
    timeout_seconds: float,
) -> Answer | Failure:
    """Send one request to the pinned ``address`` under the name of ``endpoint``."""
    if not _CREDENTIAL.fullmatch(credential):
        return Failure("sfx.connector.credential_unusable", "the credential is no header value; enter it again")
    if carries_credential(path, credential) or any(carries_credential(item, credential) for item in query.values()):
        return Failure("sfx.connector.credential_in_address", "a request address would carry the credential")
    netloc = f"[{address}]" if ":" in address else address
    host = endpoint.host
    headers = {
        "Host": host.canonical_authority(),
        "Authorization": f"Bearer {credential}",
        "Accept": "application/json",
        "Accept-Encoding": "identity",
    }
    if method == "POST":
        headers["Content-Type"] = "application/json"
    try:
        with (
            _guarded_logs(credential),
            build_egress_client(timeout=timeout_seconds, follow_redirects=False, trust_env=False) as client,
        ):
            deadline = time.monotonic() + timeout_seconds
            with client.stream(
                method,
                f"{host.scheme}://{netloc}:{host.port}{path}",
                params=dict(query) or None,
                headers=headers,
                content=b"{}" if method == "POST" else None,
                extensions={"sni_hostname": host.hostname},
            ) as response:
                body = bytearray()
                for chunk in response.iter_bytes():
                    body.extend(chunk)
                    if len(body) > MAX_ANSWER_BYTES:
                        return Failure("sfx.connector.answer_too_large", "the system answers with too much data")
                    if time.monotonic() > deadline:
                        return Failure("sfx.connector.timeout", "the system did not finish its answer in time")
                return Answer(status=response.status_code, body=bytes(body))
    except httpx.TimeoutException:
        return Failure("sfx.connector.timeout", "the system did not answer in time")
    except (httpx.HTTPError, httpx.InvalidURL):
        return Failure("sfx.connector.unreachable", "the system could not be reached or its answer is no HTTP")
    except BackgroundEgressRefusedError:
        return Failure("sfx.connection.egress_denied", "outbound calls are refused in this execution context")
