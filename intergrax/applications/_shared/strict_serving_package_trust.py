# © Artur Czarnecki. All rights reserved.

"""Operator-supplied package trust sources for the strict serving path (EX-D1-02).

The inputs come only from a file the operator names; there is no default, no in-repo content and no
lab fallback. Only what the serving admission enforces is accepted: the revocation state, the
maximum qualification age and the publisher verification keys (public keys). Attestation material
stored with an installation is verified against those keys, so a key removed from the file is
refused; an installation that stores no material is not re-checked for it (RES-AB-5).

File format (JSON, every top-level key required)::

    {
      "revocation_state": {"revoked_package_digests": [], "revoked_publisher_ids": []},
      "max_qualification_age_seconds": null,
      "publisher_keys": [{"publisher_id": "...", "key_id": "...", "public_key_b64": "..."}]
    }
"""

from __future__ import annotations

import base64
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, field_validator

from intergrax.agent_distribution._digest import normalize_package_digest
from intergrax.agent_distribution.ed25519_package_attestation_verifier import (
    Ed25519PackageAttestationVerifier,
)
from intergrax.agent_distribution.package_attestation import (
    AgentPackageAttestationVerifier,
    StaticPublisherVerificationKeyProvider,
)
from intergrax.agent_distribution.trust import (
    AgentPackageTrustPolicy,
    AgentPackageTrustRevocationState,
)
from intergrax.applications._shared.settings_loader import EnvReader

_ENV_PREFIX = "INTERGRAX_STRICT_PRODUCTION_PACKAGE_TRUST_"


class StrictServingPackageTrustConfigurationError(ValueError):
    """Strict serving package trust configuration is missing or invalid."""


@dataclass(frozen=True, slots=True, kw_only=True)
class StrictServingPackageTrust:
    """Sources read by the serving-time trust re-check of the ACTIVE revision."""

    revocation_state_source: Callable[[], AgentPackageTrustRevocationState]
    policy_source: Callable[[], AgentPackageTrustPolicy]
    evaluation_time_source: Callable[[], datetime]
    attestation_verifier: AgentPackageAttestationVerifier


class _PublisherKey(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    publisher_id: str = Field(min_length=1)
    key_id: str = Field(min_length=1)
    public_key_b64: str

    @field_validator("public_key_b64")
    @classmethod
    def _ed25519_public_key(cls, value: str) -> str:
        if len(base64.b64decode(value, validate=True)) != 32:
            raise ValueError("public_key_b64 must encode a 32-byte Ed25519 public key")
        return value


class _TrustFile(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    revocation_state: AgentPackageTrustRevocationState
    max_qualification_age_seconds: int | None = Field(gt=0)
    publisher_keys: tuple[_PublisherKey, ...]

    @field_validator("publisher_keys")
    @classmethod
    def _unique_keys(cls, value: tuple[_PublisherKey, ...]) -> tuple[_PublisherKey, ...]:
        if len({(key.publisher_id.strip(), key.key_id.strip()) for key in value}) != len(value):
            raise ValueError("publisher_keys repeats a (publisher_id, key_id) pair")
        return value


def _read_trust_file(path: Path) -> _TrustFile:
    try:
        document = _TrustFile.model_validate_json(path.read_text(encoding="utf-8"))
        revoked = frozenset(
            normalize_package_digest(digest) for digest in document.revocation_state.revoked_package_digests
        )
    except (OSError, ValueError) as exc:
        raise StrictServingPackageTrustConfigurationError(
            f"strict serving package trust file {path} is missing or invalid: {exc}",
        ) from exc
    return document.model_copy(
        update={
            "revocation_state": document.revocation_state.model_copy(
                update={"revoked_package_digests": revoked},
            ),
        },
    )


class _TrustFilePublisherKeys:
    """Publisher keys of the operator file, re-read on every resolution."""

    def __init__(self, path: Path) -> None:
        self._path = path

    def resolve_verification_key(self, publisher_id: str, key_id: str) -> bytes | None:
        keys = {
            (key.publisher_id.strip(), key.key_id.strip()): base64.b64decode(key.public_key_b64, validate=True)
            for key in _read_trust_file(self._path).publisher_keys
        }
        return StaticPublisherVerificationKeyProvider(keys).resolve_verification_key(publisher_id, key_id)


def load_strict_serving_package_trust_from_env(
    *,
    env: EnvReader | None = None,
) -> StrictServingPackageTrust:
    """Load the trust sources named by the operator; the file is re-read on every evaluation."""
    reader = env or EnvReader(_ENV_PREFIX)
    path_raw = reader.optional_str("FILE")
    if not path_raw:
        raise StrictServingPackageTrustConfigurationError(
            f"{_ENV_PREFIX}FILE is required for strict production serving",
        )
    path = Path(path_raw)
    _read_trust_file(path)

    def _revocation_state() -> AgentPackageTrustRevocationState:
        return _read_trust_file(path).revocation_state

    def _policy() -> AgentPackageTrustPolicy:
        seconds = _read_trust_file(path).max_qualification_age_seconds
        return AgentPackageTrustPolicy(
            max_qualification_age=None if seconds is None else timedelta(seconds=seconds),
        )

    return StrictServingPackageTrust(
        revocation_state_source=_revocation_state,
        policy_source=_policy,
        evaluation_time_source=lambda: datetime.now(UTC),
        attestation_verifier=Ed25519PackageAttestationVerifier(key_provider=_TrustFilePublisherKeys(path)),
    )


__all__ = [
    "StrictServingPackageTrust",
    "StrictServingPackageTrustConfigurationError",
    "load_strict_serving_package_trust_from_env",
]
