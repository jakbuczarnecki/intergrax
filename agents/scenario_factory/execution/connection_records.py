# © Artur Czarnecki. All rights reserved.

"""The declared settings of a read-only connection and the record of its qualification (SFP-S9-03)."""

from __future__ import annotations

from typing import Annotated, ClassVar, Literal

from ..contracts import ArrayOf, Identifier, SfxArtifactRecord, SfxContractModel
from ..contracts.base import ArtifactVersionRef, NonEmptyArrayOf, PositiveInt, bounded, matching, sorted_set
from ..intake.environment import DataOrigin, DecisionReference
from .connection_egress import PATH_PATTERN

ResourcePath = Annotated[str, matching(PATH_PATTERN), bounded(256)]


class ReadOnlySettings(SfxContractModel):
    """The ``validated_secret_free_config`` of a platform ``TenantConnection`` used for reading."""

    base_url: Annotated[str, bounded(2048)]
    read_path: ResourcePath
    #: Resources a write to which the system must refuse; each is POSTed an empty object.
    scope_probes: Annotated[NonEmptyArrayOf[ResourcePath], sorted_set()]
    calls_per_minute: PositiveInt


class RefusedWrite(SfxContractModel):
    path: ResourcePath
    status: Literal[403]


class ConnectionQualification(SfxArtifactRecord):
    """A connection whose credential could read and was refused every probed write.

    It proves the scope at the time of the probe against these resources only.
    """

    SCHEMA_ID: ClassVar[str] = "sfx.connection_qualification.v1"

    schema_version: Literal["sfx.connection_qualification.v1"]
    inventory_ref: ArtifactVersionRef
    system_id: Identifier
    operation_ids: Annotated[NonEmptyArrayOf[Identifier], sorted_set()]
    connection_ref: Identifier
    configuration_version: PositiveInt
    secret_ref: Annotated[str, bounded(512)]
    endpoint: Annotated[str, bounded(2048)]
    read_path: ResourcePath
    refused_writes: Annotated[NonEmptyArrayOf[RefusedWrite], sorted_set("path")]
    calls_per_minute: PositiveInt
    environment_profile: Literal["SHADOW"] = "SHADOW"
    data_origin: DataOrigin
    decisions: Annotated[ArrayOf[DecisionReference], sorted_set("decision_id")]
