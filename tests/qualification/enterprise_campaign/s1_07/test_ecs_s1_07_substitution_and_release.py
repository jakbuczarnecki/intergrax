"""ECS-S1-07: in-memory substitution rejected in STRICT; ownership released on cleanup (V-PROD)."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

import pytest
from intergrax.applications._shared import production_process_lifecycle as _ppl
from intergrax.applications._shared.production_process_lifecycle import (
    ProductionProcessLifecycleError,
    open_production_process_lifecycle,
)
from intergrax.applications.contracts.environment_profile import ApplicationEnvironmentProfile
from tests.unit.applications.governed_contractor.test_prod_q_r1_r7_d4_strict_production_gca_launcher import (
    _ac3_environment,
    _lifecycle_gca_kwargs,
    _storage_and_adapter,
)
from tests.unit.applications.test_prod_q_r1_r7_d2_production_process_lifecycle import _governance

from governed_contractor_application.host.governed_external_work_host_stores import (
    build_process_scoped_governed_external_work_host_stores,
    validate_production_governed_external_work_host_store_bundle,
)
from governed_contractor_application.host.sqlite_governed_external_work_host_store_bundle import (
    GovernedExternalWorkHostPersistenceError,
)
from governed_contractor_application.host.strict_gca_production_process_composition import (
    build_strict_durable_gca_composition_builder,
)

pytestmark = [pytest.mark.integration]


@pytest.fixture
def _free_lifecycle_slot() -> Iterator[None]:
    active = _ppl._active_production_process_lifecycle
    if active is not None and not active._process_closed:
        active.close_process_resources()
    yield
    active_after = _ppl._active_production_process_lifecycle
    if active_after is not None and not active_after._process_closed:
        active_after.close_process_resources()


def test_in_memory_host_store_bundle_fails_production_validation() -> None:
    in_memory = build_process_scoped_governed_external_work_host_stores()
    assert in_memory.is_durable is False
    with pytest.raises(ValueError, match="in-memory and lab/demo backends are forbidden on strict composition"):
        validate_production_governed_external_work_host_store_bundle(in_memory)


@pytest.mark.parametrize("substituted", ["execution_store", "receipt_store", "bundle_store", "continuation_store"])
def test_single_in_memory_store_among_durable_ones_fails_production_validation(
    tmp_path: Path, substituted: str
) -> None:

    from governed_contractor_application.host.sqlite_governed_external_work_host_store_bundle import (
        open_sqlite_governed_external_work_host_store_bundle_at,
    )

    owned = open_sqlite_governed_external_work_host_store_bundle_at(tmp_path / "mixed.db")
    try:
        in_memory = build_process_scoped_governed_external_work_host_stores()
        replacements = {
            "execution_store": in_memory.execution_store,
            "receipt_store": in_memory.receipt_store,
            "bundle_store": in_memory.bundle_store,
            "continuation_store": in_memory.continuation_store,
        }
        mixed = replace(owned.bundle, **{substituted: replacements[substituted]})
        assert mixed.is_durable is False
        with pytest.raises(ValueError, match="requires durable governed external work host stores"):
            validate_production_governed_external_work_host_store_bundle(mixed)
    finally:
        owned.close()


def test_strict_lifecycle_rejects_in_memory_bundle_in_place_of_owned_durable_bundle(
    tmp_path: Path, _free_lifecycle_slot: None
) -> None:
    storage, adapter = _storage_and_adapter(tmp_path)
    kwargs = _lifecycle_gca_kwargs(storage)
    owned = kwargs["owned_governed_external_work_host_store_bundle"]
    real_builder = kwargs["composition_builder"]
    in_memory = build_process_scoped_governed_external_work_host_stores()

    def _substituting_builder(continuation_store, provider_invocation_store, base):
        composition = real_builder(continuation_store, provider_invocation_store, base)

        return replace(composition, governed_external_work_host_store_bundle=in_memory)

    kwargs["composition_builder"] = _substituting_builder
    environment = _ac3_environment()
    try:
        with pytest.raises(ProductionProcessLifecycleError, match="must match owned_governed_external_work_host_store"):
            open_production_process_lifecycle(
                agent_distribution_db=storage.agent_distribution_db,
                continuation_state_file=storage.continuation_state_file,
                deployment_adapter=adapter,
                governance=_governance(
                    ApplicationEnvironmentProfile(profile_id=environment.application_environment_id)
                ),
                trusted_artifact_parent_roots=storage.trusted_artifact_parent_roots,
                missing_file_policy="empty",
                provider_invocation_db=storage.provider_invocation_db,
                serving_reconciliation_targets=((environment.application_id, environment.application_environment_id),),
                **kwargs,
            )
    finally:
        owned.close()


def test_strict_lifecycle_rejects_non_durable_owned_bundle(tmp_path: Path, _free_lifecycle_slot: None) -> None:
    storage, adapter = _storage_and_adapter(tmp_path)
    kwargs = _lifecycle_gca_kwargs(storage)
    durable = kwargs.pop("owned_governed_external_work_host_store_bundle")
    durable.close()
    in_memory = build_process_scoped_governed_external_work_host_stores()
    closed: list[bool] = []

    class _InMemoryOwned:
        host_store_bundle = in_memory
        bundle = in_memory

        def close(self) -> None:
            closed.append(True)

    environment = _ac3_environment()
    builder_owned = _InMemoryOwned()
    # The composition is built from the same (in-memory) bundle the lifecycle is told it owns,
    # so only the durability check can reject it.
    kwargs["composition_builder"] = build_strict_durable_gca_composition_builder(builder_owned)  # type: ignore[arg-type]
    with pytest.raises(ProductionProcessLifecycleError, match="is not durable"):
        open_production_process_lifecycle(
            agent_distribution_db=storage.agent_distribution_db,
            continuation_state_file=storage.continuation_state_file,
            deployment_adapter=adapter,
            governance=_governance(ApplicationEnvironmentProfile(profile_id=environment.application_environment_id)),
            trusted_artifact_parent_roots=storage.trusted_artifact_parent_roots,
            missing_file_policy="empty",
            provider_invocation_db=storage.provider_invocation_db,
            serving_reconciliation_targets=((environment.application_id, environment.application_environment_id),),
            owned_governed_external_work_host_store_bundle=builder_owned,  # type: ignore[arg-type]
            **kwargs,
        )


# --- Clause 2: ownership recorded and released on cleanup --------------------------------------


def test_ownership_of_four_stores_released_on_process_cleanup(tmp_path: Path, _free_lifecycle_slot: None) -> None:
    storage, adapter = _storage_and_adapter(tmp_path)
    kwargs = _lifecycle_gca_kwargs(storage)
    owned = kwargs["owned_governed_external_work_host_store_bundle"]
    environment = _ac3_environment()
    lifecycle = open_production_process_lifecycle(
        agent_distribution_db=storage.agent_distribution_db,
        continuation_state_file=storage.continuation_state_file,
        deployment_adapter=adapter,
        governance=_governance(ApplicationEnvironmentProfile(profile_id=environment.application_environment_id)),
        trusted_artifact_parent_roots=storage.trusted_artifact_parent_roots,
        missing_file_policy="empty",
        provider_invocation_db=storage.provider_invocation_db,
        serving_reconciliation_targets=((environment.application_id, environment.application_environment_id),),
        **kwargs,
    )
    # Recorded: the lifecycle holds the owned backend whose bundle is the composed one.
    assert lifecycle._owned_governed_external_work_host_store_bundle is owned
    composed = lifecycle.composition.governed_external_work_host_store_bundle
    assert composed is owned.bundle
    assert lifecycle._governed_external_work_host_store_closed is False
    assert composed.execution_store.get_state("exec_" + "0" * 32) is None  # open store answers
    assert _ppl._active_production_process_lifecycle is lifecycle

    lifecycle.close_process_resources()

    # Released: the process slot is free, ownership is marked closed, and every one of the four stores fails closed.
    assert lifecycle._governed_external_work_host_store_closed is True
    assert _ppl._active_production_process_lifecycle is None
    with pytest.raises(GovernedExternalWorkHostPersistenceError, match="closed"):
        composed.execution_store.get_state("exec_" + "0" * 32)
    with pytest.raises(GovernedExternalWorkHostPersistenceError, match="closed"):
        composed.receipt_store.get_receipt("exec_" + "0" * 32)
    with pytest.raises(GovernedExternalWorkHostPersistenceError, match="closed"):
        composed.bundle_store.get_bundle("0" * 64, "v1")
    with pytest.raises(GovernedExternalWorkHostPersistenceError, match="closed"):
        composed.continuation_store.get_continuation("task_" + "0" * 32)
