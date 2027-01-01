# © Artur Czarnecki. All rights reserved.

"""SFP-S9-03: read live data of a customer system by secret reference, after a refused write.

Platform owners consumed through their contracts: ``TenantConnectionRepository`` (connection, secret
reference, disabling and revocation), ``CredentialResolver`` (the value, resolved for each call and never
kept) and ``DistributedRateLimiter``. The connection serves the ``READ`` operations of one system of the
``SystemInventory`` that have a matched provider. A session calls the system with ``GET`` only; the one
write it ever sends is the scope probe, which the system must refuse with ``403``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from datetime import datetime
from typing import Annotated, Final

from intergrax.runtime.vendor_knowledge.tenant_connections import (
    TenantConnection,
    TenantConnectionAdministrativeStatus,
)
from pydantic import ValidationError

from ..contracts import ArrayOf, Identifier, PrincipalRef, SfxContractModel
from ..contracts.base import NonEmptyArrayOf, sorted_set
from ..intake.environment import DataOrigin, DecisionReference, missing_decisions
from ..intake.secrets import is_secret_reference
from ..resolution.inventory import SystemInventory
from .connection_egress import ConnectionRefused, parse_endpoint, require_allowlisted
from .connection_link import ConnectionLink, ConnectionPlatform
from .connection_records import ConnectionQualification, ReadOnlySettings, RefusedWrite
from .integration_read import ReadPage, ReadRecord

_CUSTOMER_DECISIONS: Final = ("OD-P-01", "OD-P-03")


def _page_of(document: object) -> ReadPage | None:
    if not isinstance(document, Mapping):
        return None
    records, total, cursor = document.get("records"), document.get("total"), document.get("next_cursor")
    api, schema = document.get("api_version"), document.get("schema_version")
    if not (
        isinstance(records, list)
        and type(total) is int
        and isinstance(api, str)
        and isinstance(schema, str)
        and (cursor is None or isinstance(cursor, str))
        and all(isinstance(item, Mapping) and isinstance(item.get("id"), str) for item in records)
    ):
        return None
    return ReadPage(
        records=tuple(ReadRecord(item["id"], tuple(item)) for item in records),
        api_version=api,
        schema_version=schema,
        total=total,
        next_cursor=cursor,
    )


def json_page(document: object) -> ReadPage:
    """The default page shape: ``api_version``, ``schema_version``, ``total``, ``records``, ``next_cursor``."""
    page = _page_of(document)
    del document
    if page is None:
        raise ConnectionRefused("sfx.connector.answer_malformed", "the answer is not the agreed page shape")
    return page


PageDecoder = Callable[[object], ReadPage]


class ReadOnlyRequest(SfxContractModel):
    """Which system of the inventory is read through which platform connection."""

    system_id: Identifier
    operation_ids: Annotated[NonEmptyArrayOf[Identifier], sorted_set()]
    connection_ref: Identifier
    data_origin: DataOrigin = "SYNTHETIC"
    decisions: Annotated[ArrayOf[DecisionReference], sorted_set("decision_id")] = ()


class ReadOnlySession:
    """A qualified connection; a ``ReadConnector`` for ``read_all``."""

    def __init__(
        self, link: ConnectionLink, read_path: str, decoder: PageDecoder, qualification: ConnectionQualification
    ) -> None:
        self._link = link
        self._read_path = read_path
        self._decoder = decoder
        self.qualification = qualification

    def read_document(self, cursor: str | None) -> object:
        """The parsed JSON of one page."""
        return self._link.read(self._read_path, cursor)

    def read_page(self, cursor: str | None) -> ReadPage:
        return self._decoder(self.read_document(cursor))


def _require_operations(inventory: SystemInventory, system_id: str, operation_ids: tuple[str, ...]) -> None:
    system = inventory.system(system_id)
    if system is None:
        raise ConnectionRefused("sfx.connection.unknown_system", "the inventory has no system of this id")
    for operation_id in operation_ids:
        operation = system.operation(operation_id)
        if operation is None or operation.access != "READ":
            raise ConnectionRefused(
                "sfx.connection.not_a_read_operation", "name read operations of the system in the inventory"
            )
        if system.provider_of(operation_id) is None:
            raise ConnectionRefused(
                "sfx.connection.no_provider", "the operation is a gap in the inventory; close the gap first"
            )


def _connection(platform: ConnectionPlatform, tenant_id: str, connection_ref: str) -> TenantConnection:
    found = platform.connections.get(tenant_id=tenant_id, connection_ref=connection_ref)
    if found is None or found.tenant_id != tenant_id:
        raise ConnectionRefused("sfx.connection.unknown", "the tenant has no connection of this reference")
    if found.administrative_status is not TenantConnectionAdministrativeStatus.ACTIVE:
        raise ConnectionRefused(
            f"sfx.connection.{found.administrative_status.value}",
            "the connection is not active; its owner enables it or makes a new one",
        )
    if not is_secret_reference(found.credential_ref):
        raise ConnectionRefused(
            "sfx.connection.not_a_secret_reference", "give the credential only as secretref:<scope>/<name>"
        )
    return found


def _settings(connection: TenantConnection) -> ReadOnlySettings:
    settings: ReadOnlySettings | None = None
    wrong = ""
    try:
        settings = ReadOnlySettings.model_validate(dict(connection.validated_secret_free_config))
    except ValidationError as error:
        # Field names only: a rejected value may be a pasted credential.
        wrong = ", ".join(sorted({str(item["loc"][0]) for item in error.errors() if item["loc"]}))
    if settings is None:
        raise ConnectionRefused("sfx.connection.settings_invalid", f"correct these settings: {wrong}")
    return settings


def _probe(link: ConnectionLink, path: str) -> RefusedWrite:
    status: int | None = None
    cause = ""
    try:
        status = link.send("POST", path, {}).status
    except ConnectionRefused as refusal:
        if refusal.code not in ("sfx.connector.timeout", "sfx.connector.unreachable"):
            raise
        cause = refusal.code
    if status == 403:
        return RefusedWrite(path=path, status=403)
    if status is not None and 200 <= status < 300:
        raise ConnectionRefused(
            "sfx.connection.write_accepted",
            "the system accepted a write with this credential; it is no read-only connection and is refused",
        )
    seen = cause if status is None else f"status {status}"
    raise ConnectionRefused(
        "sfx.connection.scope_unproven",
        f"the write probe was answered with {seen}, which proves nothing; only a refusal with 403 does",
    )


def open_read_only(
    inventory: SystemInventory,
    request: ReadOnlyRequest,
    platform: ConnectionPlatform,
    *,
    artifact_id: str,
    version: int,
    created_at: datetime,
    created_by: PrincipalRef,
    decoder: PageDecoder = json_page,
) -> ReadOnlySession:
    """Qualify the connection now (one read, every write probe refused) and return the session."""
    inventory.verify_digest()
    _require_operations(inventory, request.system_id, request.operation_ids)
    if request.data_origin == "CUSTOMER":
        missing = missing_decisions(request.decisions, _CUSTOMER_DECISIONS)
        if missing:
            raise ConnectionRefused(
                "sfx.connection.decision_missing", f"hand in the signed references of {', '.join(missing)}"
            )
    connection = _connection(platform, inventory.tenant_id, request.connection_ref)
    settings = _settings(connection)
    endpoint = parse_endpoint(settings.base_url)
    require_allowlisted(endpoint, platform.allowlist)
    link = ConnectionLink(platform, connection, endpoint, settings.calls_per_minute)
    decoder(link.read(settings.read_path, None))
    refused = tuple(_probe(link, path) for path in settings.scope_probes)
    record = ConnectionQualification.sealed(
        tenant_id=inventory.tenant_id,
        workspace_id=inventory.workspace_id,
        work_item_id=inventory.work_item_id,
        scenario_id=inventory.scenario_id,
        artifact_id=artifact_id,
        version=version,
        created_at=created_at,
        created_by=created_by,
        inventory_ref=inventory.artifact_ref(),
        system_id=request.system_id,
        operation_ids=request.operation_ids,
        connection_ref=connection.connection_ref,
        configuration_version=connection.configuration_version,
        secret_ref=connection.credential_ref,
        endpoint=endpoint.described(),
        read_path=settings.read_path,
        refused_writes=refused,
        calls_per_minute=settings.calls_per_minute,
        data_origin=request.data_origin,
        decisions=request.decisions,
    )
    if link.leaks(record.model_dump_json()):
        raise ConnectionRefused(
            "sfx.connection.credential_in_record",
            "a declared setting repeats the credential; remove it and renew the credential",
        )
    return ReadOnlySession(link, settings.read_path, decoder, record)
