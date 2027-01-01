# © Artur Czarnecki. All rights reserved.

"""Shared contract bases, scalar types and references of the SFX contracts."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Callable
from datetime import UTC, datetime
from operator import attrgetter
from typing import Annotated, Any, ClassVar, Literal, Self, TypeVar

from pydantic import (
    AfterValidator,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    StringConstraints,
    model_validator,
)

from ..canonical import (
    DIGEST_FIELD,
    MAX_SAFE_INTEGER,
    CanonicalizationError,
    canonical_digest,
)

ID_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9._:/-]*$"
DIGEST_PATTERN = r"^sha256:[0-9a-f]{64}$"
TIMESTAMP_PATTERN = r"^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}\.[0-9]{6}Z$"
_RFC3339 = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d{1,6})?(Z|[+-]\d{2}:\d{2})$")
_UNSEALED_DIGEST = "sha256:" + "0" * 64


def bounded(max_length: int, *, min_length: int = 1) -> StringConstraints:
    """Length bounds of a string field."""
    return StringConstraints(min_length=min_length, max_length=max_length)


def matching(pattern: str) -> StringConstraints:
    """Regular expression constraint of a string field."""
    return StringConstraints(pattern=pattern)


def _normalize_timestamp(value: object) -> object:
    if isinstance(value, str):
        if not _RFC3339.match(value):
            raise ValueError("timestamp must be RFC 3339 with a UTC offset")
        value = datetime.fromisoformat(value)
    if isinstance(value, datetime):
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("naive timestamps are rejected")
        utc = value.astimezone(UTC)
        return utc.strftime("%Y-%m-%dT%H:%M:%S.%fZ")
    return value


Identifier = Annotated[str, StringConstraints(min_length=1, max_length=256, pattern=ID_PATTERN)]
Digest = Annotated[str, matching(DIGEST_PATTERN)]
Timestamp = Annotated[
    str,
    StringConstraints(pattern=TIMESTAMP_PATTERN),
    BeforeValidator(_normalize_timestamp),
]
Slug = Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9_]*$", max_length=64)]
GitSha = Annotated[str, matching(r"^[0-9a-f]{40}$")]
SemVer = Annotated[str, matching(r"^[0-9]+\.[0-9]+\.[0-9]+(-[0-9A-Za-z.-]+)?(\+[0-9A-Za-z.-]+)?$")]
CurrencyCode = Annotated[str, matching(r"^[A-Z]{3}$")]
SecretRef = Annotated[
    str,
    StringConstraints(min_length=1, max_length=512, pattern=r"^[a-z][a-z0-9+.-]*:[^\s]+$"),
]
PositiveInt = Annotated[int, Field(ge=1, le=MAX_SAFE_INTEGER)]
NonNegativeInt = Annotated[int, Field(ge=0, le=MAX_SAFE_INTEGER)]
SignedInt = Annotated[int, Field(ge=-MAX_SAFE_INTEGER, le=MAX_SAFE_INTEGER)]
BasisPoints = Annotated[int, Field(ge=0, le=10000)]

ActorKind = Literal["HUMAN", "AGENT", "SYSTEM"]
DataClassification = Literal["PUBLIC", "INTERNAL", "CONFIDENTIAL", "RESTRICTED"]
Door = Literal["STUDIO", "CLI", "MCP", "IDE"]
AuthorityLevel = Literal["L0", "L1", "L2"]
#: A stated scenario type; a record without one is of the ordinary process type (SFP-S8-01, SFP-S10-04).
ScenarioType = Literal["diagnostic", "measuring"]
#: The types that examine and change nothing. Every rule about a type asks ``is_read_only_type``.
READ_ONLY_SCENARIO_TYPES: frozenset[str] = frozenset({"diagnostic", "measuring"})


def is_read_only_type(scenario_type: ScenarioType | None) -> bool:
    return scenario_type in READ_ONLY_SCENARIO_TYPES


EngineeringMode = Literal["DETERMINISTIC_SCAFFOLD", "AGENTIC_ENGINEERING"]
LifecycleState = Literal[
    "DRAFT",
    "DISCOVERED",
    "SPECIFIED",
    "BLUEPRINTED",
    "APPROVED",
    "BUILDING",
    "BUILT",
    "SANDBOX_TESTED",
    "SANDBOX_CERTIFIED",
    "ADMISSION_DOSSIER_READY",
]

_T = TypeVar("_T")


def _list_to_tuple(value: object) -> object:
    # Strict mode rejects a list for a tuple field; only lists are converted, never sets.
    return tuple(value) if isinstance(value, list) else value


ArrayOf = Annotated[tuple[_T, ...], BeforeValidator(_list_to_tuple)]
"""Ordered array: author order is significant and preserved (CF-7)."""
NonEmptyArrayOf = Annotated[tuple[_T, ...], Field(min_length=1), BeforeValidator(_list_to_tuple)]


def sorted_set(*keys: str) -> AfterValidator:
    """Set-array validator (CF-7): sort by ``keys`` (or by value) and reject duplicates."""

    _key: Callable[[Any], Any] = attrgetter(*keys) if keys else lambda item: item

    def _validate(items: tuple[Any, ...]) -> tuple[Any, ...]:
        ordered = tuple(sorted(items, key=_key))
        for previous, current in zip(ordered, ordered[1:]):
            if _key(previous) == _key(current):
                raise ValueError("duplicate entry in set array")
        return ordered

    return AfterValidator(_validate)


def _nfc(value: object) -> object:
    """Normalize strings to NFC at the contract boundary (CF-6)."""
    if isinstance(value, str):
        if any("\ud800" <= char <= "\udfff" for char in value):
            raise ValueError("lone surrogates are rejected")
        return unicodedata.normalize("NFC", value)
    if isinstance(value, dict):
        result = {_nfc(key): _nfc(item) for key, item in value.items()}
        if len(result) != len(value):
            raise ValueError("member names collide after Unicode normalization")
        return result
    if isinstance(value, (list, tuple)):
        return type(value)(_nfc(item) for item in value)
    return value


class SfxContractModel(BaseModel):
    """Strict, frozen, extra-forbidding base of every SFX contract."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        strict=True,
        validate_by_alias=True,
        validate_by_name=True,
        serialize_by_alias=True,
    )

    @model_validator(mode="before")
    @classmethod
    def _normalize_strings(cls, data: object) -> object:
        return _nfc(data) if isinstance(data, dict) else data


class PrincipalRef(SfxContractModel):
    """Harness principal reference."""

    principal_id: Identifier
    actor_kind: ActorKind


class ArtifactVersionRef(SfxContractModel):
    """Immutable reference to one SFX artifact version (CW WorkArtifactVersion)."""

    schema_id: Annotated[str, matching(r"^sfx\.[a-z_]+\.v[0-9]+$")]
    artifact_id: Identifier
    version: PositiveInt
    canonical_digest: Digest


class PackageIdentity(SfxContractModel):
    """ApplicationPackage identity; the checksum must be non-empty."""

    package_id: Identifier
    package_version: SemVer
    package_checksum: Digest


class SfxRecord(SfxContractModel):
    """A top-level SFX record identified by ``schema_version`` and ``canonical_digest``."""

    SCHEMA_ID: ClassVar[str]

    canonical_digest: Digest

    @classmethod
    def sealed(cls, **fields: Any) -> Self:
        """Validate ``fields`` and return the record with its computed digest."""
        fields.setdefault("schema_version", cls.SCHEMA_ID)
        draft = cls.model_validate({**fields, DIGEST_FIELD: _UNSEALED_DIGEST})
        return draft.model_copy(update={DIGEST_FIELD: canonical_digest(draft)})

    def verify_digest(self) -> Self:
        """Fail closed when the stored digest differs from the recomputed one (CF-9)."""
        if canonical_digest(self) != self.canonical_digest:
            raise CanonicalizationError(
                f"stored digest of {self.SCHEMA_ID} does not match its content",
                code="sfx.canonical.digest_mismatch",
            )
        return self


class SfxArtifactRecord(SfxRecord):
    """Common envelope of the Collaborative Work artifact records (ADR-SFX-002)."""

    tenant_id: Identifier
    workspace_id: Identifier
    work_item_id: Identifier
    scenario_id: Identifier
    artifact_id: Identifier
    version: PositiveInt
    created_at: Timestamp
    created_by: PrincipalRef

    def artifact_ref(self) -> ArtifactVersionRef:
        """Reference to this record version, carrying its digest (CF-11)."""
        return ArtifactVersionRef(
            schema_id=self.SCHEMA_ID,
            artifact_id=self.artifact_id,
            version=self.version,
            canonical_digest=self.canonical_digest,
        )


def schema_extra(extra: dict[str, Any]) -> Callable[[dict[str, Any]], None]:
    """``json_schema_extra`` hook merging rules that pydantic types cannot emit."""

    def _apply(schema: dict[str, Any]) -> None:
        schema.update(extra)

    return _apply
