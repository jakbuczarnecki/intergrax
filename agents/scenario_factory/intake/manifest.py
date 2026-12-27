# © Artur Czarnecki. All rights reserved.

"""SFX-CON-R2-03 ``SourceIntakeManifest``: metadata only, never payloads or secret values.

Field names follow ``design/schemas/proposed/sfx.source_intake_manifest.v1.schema.json``.
Digests use the SFX canonical format ``sha256:<hex>`` (SFX_CANONICALIZATION.md CF-8).
"""

from __future__ import annotations

from collections.abc import Collection
from typing import Annotated, Any, ClassVar, Literal, Self

from pydantic import (
    ConfigDict,
    SerializerFunctionWrapHandler,
    StringConstraints,
    model_serializer,
    model_validator,
)

from agents.scenario_factory.contracts import (
    ArrayOf,
    Digest,
    Identifier,
    SfxContractModel,
    SfxRecord,
)

from .errors import IntakeRefusalCode, IntakeRefused
from .secrets import holds_secret_value

SOURCE_INTAKE_MANIFEST_SCHEMA_ID = "sfx.source_intake_manifest.v1"
#: OD-SFX-19: version 1 accepts synthetic documents only.
SYNTHETIC_CLASSIFICATION = "SYNTHETIC_LAB"

SourceKind = Literal["TEXT", "PDF", "CSV", "JSON", "API_SAMPLE", "SYNTHETIC_FIXTURE", "OTHER"]
SourceClassification = Literal["PUBLIC", "INTERNAL", "CONFIDENTIAL", "SYNTHETIC_LAB"]
AllowedUseScope = Literal["DISCOVERY_ONLY", "FIXTURE_ONLY", "READ_ONLY_SNAPSHOT"]
ValidationStatus = Literal["PENDING", "SCAN_PASS", "SCAN_FAIL", "QUARANTINED"]
Origin = Annotated[str, StringConstraints(min_length=1, max_length=1000)]
Reference = Annotated[str, StringConstraints(min_length=1, max_length=512)]


def _refuse_secret_fields(data: object, declared: Collection[str]) -> None:
    if not isinstance(data, dict):
        return
    for name, value in data.items():
        if isinstance(value, str) and holds_secret_value(value, field_name=str(name)):
            field = name if name in declared else "(undeclared)"
            raise ValueError(f"{IntakeRefusalCode.SECRET_VALUE.value}: field {field!r} holds a secret value")


class SourceRecord(SfxContractModel):
    """One source: provenance, classification, rights and screening state."""

    # Rejected input must not be echoed: it may be the secret that was refused.
    model_config = ConfigDict(hide_input_in_errors=True)

    source_id: Identifier
    source_kind: SourceKind
    origin: Origin
    data_classification: SourceClassification
    allowed_use_scope: AllowedUseScope
    artifact_ref: Reference | None = None
    integration_ref: Reference | None = None
    content_digest: Digest
    validation_status: ValidationStatus
    retention_policy_ref: Reference | None = None

    @model_validator(mode="before")
    @classmethod
    def _no_secret_values(cls, data: object) -> object:
        _refuse_secret_fields(data, cls.model_fields)
        return data

    @model_validator(mode="after")
    def _rights_and_release_state(self) -> Self:
        if self.data_classification != SYNTHETIC_CLASSIFICATION:
            raise ValueError(f"{IntakeRefusalCode.NOT_SYNTHETIC.value}: only synthetic sources are accepted")
        if not self.origin.strip() or not self.origin.isprintable():
            raise ValueError("origin must be printable, non-blank provenance text")
        released = self.validation_status == "SCAN_PASS"
        if released != (self.artifact_ref is not None):
            raise ValueError("artifact_ref is present exactly when the source passed screening")
        return self

    @model_serializer(mode="wrap")
    def _omit_absent_references(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        # The design schema types the optional members as strings, so absent ones are omitted.
        return {name: value for name, value in handler(self).items() if value is not None}


class SourceIntakeManifest(SfxRecord):
    """SFX-CON-R2-03. Every source of one mission with its provenance and screening state."""

    model_config = ConfigDict(hide_input_in_errors=True)

    SCHEMA_ID: ClassVar[str] = SOURCE_INTAKE_MANIFEST_SCHEMA_ID

    schema_version: Literal["sfx.source_intake_manifest.v1"]
    tenant_id: Identifier
    workspace_id: Identifier
    mission_id: Identifier
    sources: ArrayOf[SourceRecord]

    @model_validator(mode="before")
    @classmethod
    def _no_secret_values(cls, data: object) -> object:
        _refuse_secret_fields(data, cls.model_fields)
        return data

    @model_validator(mode="after")
    def _sources_are_unique(self) -> Self:
        if not self.sources:
            raise ValueError("a manifest records at least one source")
        if len({source.source_id for source in self.sources}) != len(self.sources):
            raise ValueError("source_id values must be unique")
        return self


def require_released_source(
    manifest: SourceIntakeManifest,
    *,
    tenant_id: str,
    workspace_id: str,
    source_id: str,
) -> SourceRecord:
    """Return a source only to its own tenant and workspace and only after it passed screening."""
    if manifest.tenant_id != tenant_id or manifest.workspace_id != workspace_id:
        raise IntakeRefused(IntakeRefusalCode.TENANT_MISMATCH, "manifest belongs to another scope")
    manifest.verify_digest()
    for source in manifest.sources:
        if source.source_id == source_id and source.validation_status == "SCAN_PASS":
            return source
    raise IntakeRefused(IntakeRefusalCode.NOT_RELEASED, "no screened source with this identifier")
