# © Artur Czarnecki. All rights reserved.

"""T-IGX-228-A (EX-D1-02): the strict GCA serving path re-checks trust of the ACTIVE revision."""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

import pytest
from intergrax.agent_distribution.trust import AgentPackageTrustRevocationState
from intergrax.applications._shared import production_process_lifecycle as ppl
from intergrax.applications._shared.production_process_lifecycle import (
    open_production_process_lifecycle,
)
from intergrax.applications._shared.strict_production_serving_launcher import (
    StrictProductionServingLauncherError,
)
from intergrax.applications._shared.strict_serving_package_trust import (
    StrictServingPackageTrust,
    StrictServingPackageTrustConfigurationError,
    load_strict_serving_package_trust_from_env,
)
from intergrax.applications.contracts.environment_profile import ApplicationEnvironmentProfile
from tests.unit.applications.governed_contractor.test_prod_q_r1_r7_d4_strict_production_gca_launcher import (
    _ac3_environment,
    _lifecycle_gca_kwargs,
    _qualification_application_composition,
    _qualified_canonical_bundle,
    _storage_and_adapter,
)
from tests.unit.applications.test_prod_q_r1_r7_d2_production_process_lifecycle import _governance
from tests.unit.applications.test_production_registry_startup_ac3_final import _activate_bundle

from governed_contractor_application.host.strict_gca_production_process_composition import (
    open_gca_strict_production_serving_session,
)

_ENV_FILE = "INTERGRAX_STRICT_PRODUCTION_PACKAGE_TRUST_FILE"


@pytest.fixture(autouse=True)
def _release_production_slot() -> Iterator[None]:
    yield
    active = ppl._active_production_process_lifecycle
    if active is not None and not active._process_closed:
        active.close_process_resources()


def _seed_active_revision(tmp_path: Path):
    """Activate one revision with trusted installations in the durable stores."""
    environment = _ac3_environment()
    storage, adapter = _storage_and_adapter(tmp_path)
    governance = _governance(
        ApplicationEnvironmentProfile(profile_id=environment.application_environment_id),
    )
    with open_production_process_lifecycle(
        agent_distribution_db=storage.agent_distribution_db,
        continuation_state_file=storage.continuation_state_file,
        deployment_adapter=adapter,
        governance=governance,
        trusted_artifact_parent_roots=storage.trusted_artifact_parent_roots,
        missing_file_policy="empty",
        provider_invocation_db=storage.provider_invocation_db,
        **_lifecycle_gca_kwargs(storage),
    ) as lifecycle:
        bundle, locator, *_rest = _qualified_canonical_bundle(
            tmp_path,
            revision_id="rev-228-a",
            application_id=environment.application_id,
            application_environment_id=environment.application_environment_id,
            stores=lifecycle.composition.agent_platform_runtime.stores,
        )
        _activate_bundle(lifecycle.launcher, bundle, locator, principal=governance.principal)
    digests = tuple(entry.package_digest for entry in bundle.effective_roster.entries if entry.effective_enablement)
    arguments = {
        "storage": storage,
        "environment": environment,
        "governance": governance,
        "deployment_adapter": adapter,
        "missing_continuation_file_policy": "empty",
    }
    return arguments, digests


def _operator_trust(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    revoked: tuple[str, ...],
) -> StrictServingPackageTrust:
    path = tmp_path / "package_trust.json"
    path.write_text(
        json.dumps(
            {
                "revocation_state": {"revoked_package_digests": list(revoked)},
                "max_qualification_age_seconds": None,
                "publisher_keys": [],
            },
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv(_ENV_FILE, str(path))
    return load_strict_serving_package_trust_from_env()


def test_admissible_active_revision_is_served_with_operator_trust(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    arguments, _digests = _seed_active_revision(tmp_path)

    session, owned = open_gca_strict_production_serving_session(
        **arguments,
        serving_package_trust=_operator_trust(monkeypatch, tmp_path, revoked=()),
    )

    assert session.readiness.ready_for_traffic is True
    session.close()
    owned.close()


def test_revoked_digest_is_refused_with_operator_trust(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    arguments, digests = _seed_active_revision(tmp_path)

    with pytest.raises(StrictProductionServingLauncherError, match="package digest is revoked"):
        open_gca_strict_production_serving_session(
            **arguments,
            serving_package_trust=_operator_trust(monkeypatch, tmp_path, revoked=digests),
        )


def test_revoked_digest_is_refused_through_composed_admin_service(tmp_path: Path) -> None:
    arguments, digests = _seed_active_revision(tmp_path)
    composition = _qualification_application_composition(tmp_path)
    trust = replace(
        composition.admin_config.package_trust,
        revocation_state_source=lambda: AgentPackageTrustRevocationState(
            revoked_package_digests=frozenset(digests),
        ),
    )
    composition = replace(composition, admin_config=replace(composition.admin_config, package_trust=trust))

    with pytest.raises(StrictProductionServingLauncherError, match="package digest is revoked"):
        open_gca_strict_production_serving_session(**arguments, application_composition=composition)


def test_active_revision_is_refused_without_trust_admission(tmp_path: Path) -> None:
    arguments, _digests = _seed_active_revision(tmp_path)

    with pytest.raises(StrictProductionServingLauncherError, match="NOT_COMPOSED"):
        open_gca_strict_production_serving_session(**arguments)


@pytest.mark.parametrize(
    "content",
    [
        None,
        "{}",
        '{"revocation_state": {}}',
        '{"revocation_state": {"revoked_package_digests": ["nope"]},'
        ' "max_qualification_age_seconds": null, "publisher_keys": []}',
        '{"revocation_state": {"revoked_digests": []}, "max_qualification_age_seconds": null, "publisher_keys": []}',
        '{"revocation_state": {}, "max_qualification_age_seconds": null}',
        '{"revocation_state": {}, "max_qualification_age_seconds": null,'
        ' "publisher_keys": [{"publisher_id": "p", "key_id": "k", "public_key_b64": "AAAA"}]}',
    ],
)
def test_package_trust_configuration_fails_closed(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    content: str | None,
) -> None:
    path = tmp_path / "package_trust.json"
    if content is not None:
        path.write_text(content, encoding="utf-8")
    monkeypatch.setenv(_ENV_FILE, str(path))

    with pytest.raises(StrictServingPackageTrustConfigurationError):
        load_strict_serving_package_trust_from_env()


def test_package_trust_file_is_required(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(_ENV_FILE, raising=False)

    with pytest.raises(StrictServingPackageTrustConfigurationError, match="FILE is required"):
        load_strict_serving_package_trust_from_env()
