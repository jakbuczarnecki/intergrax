# © Artur Czarnecki. All rights reserved.

"""SFP-S9-03: run the qualification of a read-only connection and keep its record.

The service runs the qualification itself, over the inventory stored in the caller's scope, so a
record cannot be handed in. A refused or unfinished run raises and nothing is stored. What is kept
is the register's and the reuse's only evidence of the connection (SFP-S16-01).
"""

from __future__ import annotations

from datetime import datetime

from ..canonical import canonical_digest
from ..catalog.loading import load_ref
from ..contracts import PrincipalRef
from ..contracts.base import ArtifactVersionRef
from ..persistence import SfxArtifactStore, SfxNotFound, SfxScope, sfx_artifact_id
from ..persistence.scope import CONNECTION_QUALIFICATION_KIND
from ..resolution.inventory import SystemInventory
from .connection_egress import ConnectionRefused
from .connection_link import ConnectionPlatform
from .connection_records import ConnectionQualification
from .read_only_connection import PageDecoder, ReadOnlyRequest, ReadOnlySession, json_page, open_read_only

_STAMP = {"version", "created_at", "created_by", "canonical_digest"}


def qualification_artifact_id(scenario_id: str, system_id: str, connection_ref: str) -> str:
    part = canonical_digest([system_id, connection_ref]).removeprefix("sha256:")
    return sfx_artifact_id(scenario_id, CONNECTION_QUALIFICATION_KIND, part)


def _inventory(
    records: SfxArtifactStore, scope: SfxScope, scenario_id: str, ref: ArtifactVersionRef
) -> SystemInventory:
    try:
        inventory = load_ref(records, scope, scenario_id, ref, SystemInventory)
    except SfxNotFound as error:
        raise ConnectionRefused(
            "sfx.connection.unknown_inventory",
            f"scenario {scenario_id} has no such inventory; name a stored inventory of this scenario",
        ) from error
    if records.current_version_number(scope, ref.artifact_id) != ref.version:
        raise ConnectionRefused(
            "sfx.connection.inventory_superseded", f"name the current inventory of scenario {scenario_id}"
        )
    return inventory


def qualify_connection(
    records: SfxArtifactStore,
    scope: SfxScope,
    *,
    scenario_id: str,
    inventory_ref: ArtifactVersionRef,
    request: ReadOnlyRequest,
    platform: ConnectionPlatform,
    actor: PrincipalRef,
    at: datetime,
    decoder: PageDecoder = json_page,
) -> ReadOnlySession:
    """Qualify now; store the record of a passed run and return the session that rests on it.

    A run that repeats the stored result keeps the stored record, so approved uses of it stay valid.
    """
    inventory = _inventory(records, scope, scenario_id, inventory_ref)
    artifact_id = qualification_artifact_id(scenario_id, request.system_id, request.connection_ref)
    current = records.current(scope, artifact_id, ConnectionQualification)
    session = open_read_only(
        inventory,
        request,
        platform,
        artifact_id=artifact_id,
        version=1 if current is None else current.version + 1,
        created_at=at,
        created_by=actor,
        decoder=decoder,
    )
    record = session.qualification
    if current is not None and current.model_dump(exclude=_STAMP) == record.model_dump(exclude=_STAMP):
        session.qualification = current
        return session
    records.append_envelope(scope, record)
    return session
