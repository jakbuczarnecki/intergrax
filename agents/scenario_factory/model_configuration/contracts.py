# © Artur Czarnecki. All rights reserved.

"""The versioned choices handed to the platform adapter registry; no credential is ever a member."""

from __future__ import annotations

from typing import Annotated, ClassVar, Literal

from pydantic import Field

from ..contracts import DataClassification, SfxContractModel
from ..contracts.base import ArrayOf, SfxArtifactRecord, bounded, matching, sorted_set

#: Only what the factory really asks a model for; a new use adds its value here.
Purpose = Literal["DISCOVERY"]
ChangeKind = Literal["CONNECTION_SET", "CONNECTION_REMOVED", "PURPOSE_ASSIGNED", "PURPOSE_UNASSIGNED"]
ConnectionId = Annotated[str, matching(r"^[a-z0-9][a-z0-9-]{0,39}$")]
ModelName = Annotated[str, bounded(200), matching(r"^[A-Za-z0-9][A-Za-z0-9._:/@-]*$")]

#: The primary model and its replacements, in order.
MAX_CHOICES = 3
MAX_CONNECTIONS = 20


class ModelConnection(SfxContractModel):
    """One provider of the platform catalog, how it is reached and what data may go there."""

    connection_id: ConnectionId
    provider: Annotated[str, bounded(64)]
    #: Server address of a provider that runs where the operator puts it; unset: the platform default.
    endpoint: Annotated[str, bounded(300)] | None = None
    #: ``NAME_API_KEY`` (environment variable) or ``secret:llm/...``; unset: the platform default.
    key_reference: Annotated[str, bounded(200)] | None = None
    data_classes: Annotated[ArrayOf[DataClassification], Field(min_length=1), sorted_set()]
    timeout_seconds: Annotated[int, Field(ge=1, le=600)] = 120
    max_retries: Annotated[int, Field(ge=0, le=5)] = 2
    max_output_tokens: Annotated[int, Field(ge=16, le=32000)] = 1024


class ModelChoice(SfxContractModel):
    connection_id: ConnectionId
    model: ModelName


class PurposeAssignment(SfxContractModel):
    purpose: Purpose
    #: Order of replacement: the next is asked only when the one before it cannot be reached.
    choices: Annotated[ArrayOf[ModelChoice], Field(min_length=1, max_length=MAX_CHOICES)]


class ModelConfigurationRecord(SfxArtifactRecord):
    """The whole configuration of one workspace; each change is one more version."""

    SCHEMA_ID: ClassVar[str] = "sfx.model_configuration.v1"

    schema_version: Literal["sfx.model_configuration.v1"]
    connections: Annotated[ArrayOf[ModelConnection], sorted_set("connection_id")]
    assignments: Annotated[ArrayOf[PurposeAssignment], sorted_set("purpose")]
    change: ChangeKind
    changed_target: Annotated[str, bounded(64)]

    def connection(self, connection_id: str) -> ModelConnection | None:
        return next((item for item in self.connections if item.connection_id == connection_id), None)

    def assignment(self, purpose: Purpose) -> PurposeAssignment | None:
        return next((item for item in self.assignments if item.purpose == purpose), None)
