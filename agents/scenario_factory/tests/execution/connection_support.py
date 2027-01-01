# © Artur Czarnecki. All rights reserved.

"""A synthetic customer system on 127.0.0.1 and the platform doubles of a read-only connection."""

from __future__ import annotations

import json
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

from intergrax.contracts.capability_catalog import CapabilityKind
from intergrax.distributed.contracts.rate_limiter import DistributedRateLimiter, RateLimitResult
from intergrax.integrations.contracts.base import IntegrationCategory
from intergrax.integrations.credentials.secrets_store_resolver import SecretsStoreCredentialResolver
from intergrax.runtime.vendor_knowledge.models import JsonValue
from intergrax.runtime.vendor_knowledge.tenant_connections import (
    TenantConnection,
    TenantConnectionAdministrativeStatus,
)

from agents.scenario_factory.execution.connection_link import ConnectionPlatform
from agents.scenario_factory.execution.integration_failures import FaultKind
from agents.scenario_factory.execution.read_only_connection import (
    ReadOnlyRequest,
    ReadOnlySession,
    open_read_only,
)
from agents.scenario_factory.resolution.inventory import DataSet, SystemInventory, SystemOperation
from agents.scenario_factory.resolution.system_match import CustomerSystem, ProviderClaim, build_system_inventory
from agents.scenario_factory.tests.execution.test_sfx_integration_failures import PagedSystem
from agents.scenario_factory.tests.resolution.support import AUTHOR, NOW, catalog, specification

TOKEN = "Zq7wK2mXv9Lp4Rt6Yb3Nc8Hd1Fs5Ga0"
HOST = "erp.test-system.example"
SECRET_REF = "secretref:erp/readonly"


@dataclass
class System:
    """What the customer system does; every request it receives is recorded."""

    token: str = TOKEN
    write_status: dict[str, int] = field(default_factory=dict)
    write_delay: float = 0.0
    read_status: int | None = None
    read_body: bytes | None = None
    extra_headers: dict[str, str] = field(default_factory=dict)
    echo: str = ""
    pages: PagedSystem = field(default_factory=lambda: PagedSystem(None))
    requests: list[tuple[str, str]] = field(default_factory=list)
    release: threading.Event = field(default_factory=threading.Event)

    def answer(self, method: str, target: str, authorization: str) -> tuple[int, bytes]:
        parts = urlsplit(target)
        self.requests.append((method, parts.path))
        if authorization != f"Bearer {self.token}":
            return 401, f"bad credential {authorization}".encode()
        if method != "GET":
            if self.write_delay:
                self.release.wait(self.write_delay)
            return self.write_status.get(parts.path, 403), f"no write {self.echo}".encode()
        if self.read_status is not None:
            return self.read_status, f"failure {self.echo}".encode()
        if self.read_body is not None:
            return 200, self.read_body
        return self.page(parse_qs(parts.query).get("cursor", [None])[0])

    def page(self, cursor: str | None) -> tuple[int, bytes]:
        fault = self.pages.fault
        if fault in (FaultKind.TIMEOUT, FaultKind.ERROR_STORM):
            self.release.wait(2.0)
            return 500, b"late"
        if fault is FaultKind.EXPIRED_CREDENTIAL:
            return 401, b"expired"
        page = self.pages.read_page(cursor)
        document = {
            "api_version": page.api_version,
            "schema_version": page.schema_version,
            "total": page.total,
            "next_cursor": page.next_cursor,
            "records": [{**{name: "x" for name in item.field_names}, "id": item.record_id} for item in page.records],
        }
        return 200, json.dumps(document).encode()


def _handler(system: System) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return None

        def _serve(self) -> None:
            self.rfile.read(int(self.headers.get("Content-Length") or 0))
            status, body = system.answer(self.command, self.path, self.headers.get("Authorization", ""))
            try:
                self.send_response(status)
                for name, value in system.extra_headers.items():
                    self.send_header(name, value)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            except (ConnectionError, TimeoutError):
                return

        do_GET = do_POST = _serve

    return Handler


@contextmanager
def serving(system: System) -> Iterator[int]:
    server = ThreadingHTTPServer(("127.0.0.1", 0), _handler(system))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server.server_address[1]
    finally:
        system.release.set()
        server.shutdown()
        server.server_close()
        thread.join()


class Connections:
    def __init__(self, *items: TenantConnection) -> None:
        self.items = {(item.tenant_id, item.connection_ref): item for item in items}

    def create(self, connection: TenantConnection) -> None:
        self.items[(connection.tenant_id, connection.connection_ref)] = connection

    def get(self, *, tenant_id: str, connection_ref: str) -> TenantConnection | None:
        return self.items.get((tenant_id, connection_ref))

    def update(self, connection: TenantConnection, *, expected_configuration_version: int) -> None:
        self.create(connection)

    def list(
        self,
        *,
        tenant_id: str,
        limit: int = 100,
        administrative_status: TenantConnectionAdministrativeStatus | None = None,
    ) -> tuple[TenantConnection, ...]:
        return tuple(self.items.values())

    def change(self, **fields: object) -> None:
        for key, item in self.items.items():
            self.items[key] = item.model_copy(update=fields)


class Secrets:
    def __init__(self, values: dict[str, str]) -> None:
        self.values = values

    def get_secret(self, path: str, *, version: str | None = None) -> str:
        return self.values[path]

    def put_secret(self, path: str, value: str) -> None:
        self.values[path] = value

    def delete_secret(self, path: str) -> None:
        self.values.pop(path, None)


class Limiter(DistributedRateLimiter):
    def __init__(self) -> None:
        self.calls = 0
        self.limit: int | None = None

    def acquire(self, *, tenant_id: str, key: str, capacity: int, refill_rate_per_second: float) -> RateLimitResult:
        self.calls += 1
        allowed = self.limit is None or self.calls <= self.limit
        return RateLimitResult(allowed, 0.0, 0.0 if allowed else 1.5)


def inventory() -> SystemInventory:
    system = CustomerSystem(
        system_id="erp",
        name="Acme ERP",
        product="ERP 7",
        integration_ids=("erp",),
        data=(DataSet(data_id="orders", description="sales orders", classification="CONFIDENTIAL"),),
        operations=(
            SystemOperation(operation_id="read_invoices", access="READ", data_id="orders"),
            SystemOperation(operation_id="read_orders", access="READ", data_id="orders"),
            SystemOperation(operation_id="update_order", access="WRITE", data_id="orders"),
        ),
    )
    claim = ProviderClaim(
        system_id="erp",
        operation_ids=("read_orders", "update_order"),
        kind=CapabilityKind.TOOL,
        logical_id="erp.read_orders",
        evidence_ref="evidence/erp",
    )
    return build_system_inventory(
        specification(
            integrations_required=[{"integration_id": "erp", "purpose": "synthetic", "direction": "INBOUND"}]
        ),
        (system,),
        (claim,),
        catalog(),
        artifact_id="inventory-1",
        version=1,
        created_at=NOW,
        created_by=AUTHOR,
    )


class Bench:
    def __init__(self, system: System, port: int) -> None:
        self.system = system
        self.port = port
        self.inventory = inventory()
        self.secrets = Secrets({SECRET_REF: TOKEN})
        self.limiter = Limiter()
        self.connections = Connections(
            TenantConnection(
                connection_ref="erp-read",
                tenant_id=self.inventory.tenant_id,
                provider_id="erp",
                integration_kind=IntegrationCategory.CRM,
                safe_display_name="ERP reading",
                administrative_status=TenantConnectionAdministrativeStatus.ACTIVE,
                credential_ref=SECRET_REF,
                validated_secret_free_config=self.config(),
                configuration_version=1,
                created_at=NOW,
                updated_at=NOW,
            )
        )
        self.timeout = 5.0

    def config(self, **changes: JsonValue) -> dict[str, JsonValue]:
        return {
            "base_url": f"http://{HOST}:{self.port}/api",
            "read_path": "/orders",
            "scope_probes": ["/orders", "/customers"],
            "calls_per_minute": 600,
            **changes,
        }

    def platform(self, **changes: object) -> ConnectionPlatform:
        values: dict[str, object] = {
            "connections": self.connections,
            "credentials": SecretsStoreCredentialResolver(self.secrets),
            "rate_limiter": self.limiter,
            "allowlist": (f"http://{HOST}:{self.port}",),
            "resolver": lambda host, port: ("127.0.0.1",),
            "admit_address": lambda address: address.is_loopback,
            "timeout_seconds": self.timeout,
            **changes,
        }
        return ConnectionPlatform(**values)  # type: ignore[arg-type]

    def open(self, platform: ConnectionPlatform | None = None, **changes: object) -> ReadOnlySession:
        request: dict[str, object] = {
            "system_id": "erp",
            "operation_ids": ("read_orders",),
            "connection_ref": "erp-read",
            **changes,
        }
        return open_read_only(
            self.inventory,
            ReadOnlyRequest.model_validate(request),
            platform or self.platform(),
            artifact_id="connection-1",
            version=1,
            created_at=NOW,
            created_by=AUTHOR,
        )
