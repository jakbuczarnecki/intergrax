# © Artur Czarnecki. All rights reserved.

"""Operator-supplied package trust sources for the strict serving path (EX-D1-02).

The inputs come only from a file the operator names; there is no default, no in-repo content and no
lab fallback. Only what the serving admission enforces is accepted: the revocation state and the
maximum qualification age. Attestation signatures are verified at install and upgrade, not here, so
no verifier is configured.

File format (JSON, every top-level key required)::

    {
      "revocation_state": {"revoked_package_digests": [], "revoked_publisher_ids": []},
      "max_qualification_age_seconds": null
    }
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from intergrax.agent_distribution._digest import normalize_package_digest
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


class _TrustFile(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    revocation_state: AgentPackageTrustRevocationState
    max_qualification_age_seconds: int | None = Field(gt=0)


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
    )


__all__ = [
    "StrictServingPackageTrust",
    "StrictServingPackageTrustConfigurationError",
    "load_strict_serving_package_trust_from_env",
]
