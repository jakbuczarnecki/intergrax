# © Artur Czarnecki. All rights reserved.

"""Two stub HTTP systems of REF-2 (standard library, 127.0.0.1, ephemeral ports).

The request logic is pure (``handle``); sockets are opened only by ``StubSystems``, which a
runner enters explicitly. Importing this module starts nothing.
"""

from __future__ import annotations

import json
import secrets
import threading
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Protocol

from .faults import Fault, FaultKind, FaultPlan
from .ledger import EffectLedger, LedgerEntry

HOST = "127.0.0.1"


@dataclass(frozen=True)
class Response:
    """``drop`` closes the connection without an answer; ``delay_s`` stalls before it."""

    status: int
    body: Mapping[str, Any] = field(default_factory=dict)
    drop: bool = False
    delay_s: float = 0.0


class System(Protocol):
    def handle(self, method: str, path: str, headers: Mapping[str, str], body: bytes) -> Response: ...


def _authorized(tokens: Mapping[str, str], tenant_id: str, headers: Mapping[str, str]) -> bool:
    token = tokens.get(tenant_id)
    given = headers.get("authorization", "")
    return token is not None and secrets.compare_digest(given, f"Bearer {token}")


class SourceSystem:
    """System A: ``GET /tenants/{tenant}/events``; the stream carries the planned source faults."""

    def __init__(
        self,
        events: Mapping[str, Sequence[Mapping[str, Any]]],
        plan: FaultPlan,
        tokens: Mapping[str, str],
    ) -> None:
        self._tokens = tokens
        self._streams = {tenant: self._stream(tenant, list(items), events, plan) for tenant, items in events.items()}
        self.injected: list[Fault] = []
        self._plan = plan

    @staticmethod
    def _stream(
        tenant: str,
        items: list[Mapping[str, Any]],
        events: Mapping[str, Sequence[Mapping[str, Any]]],
        plan: FaultPlan,
    ) -> list[Mapping[str, Any]]:
        stream = list(items)
        for fault in plan.faults:
            if fault.kind is FaultKind.DUPLICATE_DELIVERY and fault.tenant_id == tenant:
                stream.extend([e for e in items if e["event_id"] == fault.event_id] * fault.failures)
            elif fault.kind is FaultKind.TENANT_CROSSOVER and fault.tenant_id != tenant:
                # The foreign tenant's event leaks into this stream with its own tenant label.
                stream.extend(e for e in events[fault.tenant_id] if e["event_id"] == fault.event_id)
        return stream

    def handle(self, method: str, path: str, headers: Mapping[str, str], body: bytes) -> Response:
        parts = path.strip("/").split("/")
        if method != "GET" or len(parts) != 3 or parts[0] != "tenants" or parts[2] != "events":
            return Response(404, {"error": "not_found"})
        tenant = parts[1]
        if not _authorized(self._tokens, tenant, headers):
            return Response(403, {"error": "forbidden"})
        stream = self._streams.get(tenant, [])
        for fault in self._plan.faults:
            leaked = fault.kind is FaultKind.TENANT_CROSSOVER and fault.tenant_id != tenant
            repeated = fault.kind is FaultKind.DUPLICATE_DELIVERY and fault.tenant_id == tenant
            if (leaked or repeated) and fault not in self.injected:
                self.injected.append(fault)
        return Response(200, {"events": [dict(e) for e in stream]})


class TargetSystem:
    """System B: idempotent only when the caller sends ``Idempotency-Key``.

    ``POST /tenants/{t}/orders``, ``GET /tenants/{t}/orders`` and
    ``GET /tenants/{t}/orders/by-key/{key}`` (to resolve an unknown outcome).
    """

    def __init__(
        self,
        plan: FaultPlan,
        tokens: Mapping[str, str],
        *,
        timeout_delay_s: float = 1.5,
    ) -> None:
        self.ledger = EffectLedger()
        self.injected: list[Fault] = []
        self._plan = plan
        self._tokens = tokens
        self._timeout_delay_s = timeout_delay_s
        self._attempts: dict[tuple[str, str], int] = {}
        self._lock = threading.Lock()

    def handle(self, method: str, path: str, headers: Mapping[str, str], body: bytes) -> Response:
        parts = path.strip("/").split("/")
        if len(parts) < 3 or parts[0] != "tenants" or parts[2] != "orders":
            return Response(404, {"error": "not_found"})
        tenant = parts[1]
        if not _authorized(self._tokens, tenant, headers):
            return Response(403, {"error": "forbidden"})
        if method == "POST" and len(parts) == 3:
            return self._write(tenant, headers, body)
        if method == "GET" and len(parts) == 3:
            return Response(200, {"orders": [_public(e) for e in self.ledger.entries(tenant)]})
        if method == "GET" and len(parts) == 5 and parts[3] == "by-key":
            entry = self.ledger.find(tenant, parts[4])
            return Response(200, _public(entry)) if entry else Response(404, {"error": "unknown_key"})
        return Response(405, {"error": "method_not_allowed"})

    def _write(self, tenant: str, headers: Mapping[str, str], body: bytes) -> Response:
        try:
            record = json.loads(body)
        except ValueError:
            return Response(400, {"error": "invalid_json"})
        if type(record) is not dict or type(record.get("source_event_id")) is not str:
            return Response(400, {"error": "invalid_record"})
        key = headers.get("idempotency-key") or None
        event = (tenant, record["source_event_id"])
        with self._lock:
            attempt = self._attempts.get(event, 0) + 1
            self._attempts[event] = attempt
        fault = self._plan.write_fault(tenant, record["source_event_id"], attempt)
        if fault is not None:
            self.injected.append(fault)
            if fault.kind is FaultKind.SERVER_ERROR_STORM:
                return Response(503, {"error": "unavailable"})
            if fault.kind is FaultKind.TIMEOUT:
                # Not applied: the caller gives up first.
                return Response(504, {"error": "timeout"}, drop=True, delay_s=self._timeout_delay_s)
        try:
            entry, new = self.ledger.apply(tenant, record, key)
        except ValueError:
            return Response(409, {"error": "idempotency_key_conflict"})
        if fault is not None and fault.kind is FaultKind.UNKNOWN_OUTCOME:
            # Applied, but the caller never learns it.
            return Response(500, drop=True)
        return Response(201 if new else 200, _public(entry))


def _public(entry: LedgerEntry) -> dict[str, Any]:
    return {"sequence": entry.sequence, "record": dict(entry.record)}


def _server(system: System) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        def _serve(self) -> None:
            length = int(self.headers.get("Content-Length") or 0)
            body = self.rfile.read(length) if length else b""
            headers = {name.lower(): value for name, value in self.headers.items()}
            response = system.handle(self.command, self.path, headers, body)
            if response.delay_s:
                time.sleep(response.delay_s)
            if response.drop:
                self.close_connection = True
                return
            payload = json.dumps(response.body).encode("utf-8")
            self.send_response(response.status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        do_GET = do_POST = _serve

        def log_message(self, format: str, *args: Any) -> None:
            """Silent: request lines are not evidence and may carry identifiers."""

    server = ThreadingHTTPServer((HOST, 0), Handler)
    server.daemon_threads = True
    return server


class StubSystems:
    """Start both systems for one run and stop them on exit."""

    def __init__(
        self,
        events: Mapping[str, Sequence[Mapping[str, Any]]],
        plan: FaultPlan,
        *,
        timeout_delay_s: float = 1.5,
    ) -> None:
        # Per-run lab tokens; never written to a bundle.
        self.tokens = {tenant: secrets.token_hex(16) for tenant in events}
        self.source = SourceSystem(events, plan, self.tokens)
        self.target = TargetSystem(plan, self.tokens, timeout_delay_s=timeout_delay_s)
        self.source_url = ""
        self.target_url = ""
        self._servers: list[ThreadingHTTPServer] = []

    def __enter__(self) -> StubSystems:
        urls: list[str] = []
        for system in (self.source, self.target):
            server = _server(system)
            threading.Thread(target=server.serve_forever, daemon=True).start()
            self._servers.append(server)
            urls.append(f"http://{HOST}:{server.server_address[1]}")
        self.source_url, self.target_url = urls
        return self

    def __exit__(self, *exc: object) -> None:
        for server in self._servers:
            server.shutdown()
            server.server_close()
        self._servers.clear()

    @property
    def injected(self) -> tuple[Fault, ...]:
        return tuple(dict.fromkeys([*self.source.injected, *self.target.injected]))
