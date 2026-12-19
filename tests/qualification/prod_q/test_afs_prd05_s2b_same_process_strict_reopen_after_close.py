# © Artur Czarnecki. All rights reserved.

"""AFS-PRD05 S2b: same-process strict reopen right after close() is refused.

No process-runtime restart is simulated and no sanctioned recovery
(fresh attestation plus reconciliation) runs between close() and the
second open_strict_production_serving_session on the same adapter.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest
from intergrax.applications._shared.strict_production_serving_launcher import (
    StrictProductionServingLauncherError,
    open_strict_production_serving_session,
)
from tests.qualification.prod_q._prod_q_r1_r7_q_p2_strict_integrated_e2e import (
    load_d4_launcher_module,
)
from tests.qualification.prod_q.test_prod_q_r1_r7_q_c_dim13_strict_process_restart_recovery_gate import (
    _activate_durable_traffic_serving,
    _authority_snapshot,
    _open_strict_session,
)
from tests.qualification.prod_q.test_prod_q_r1_r7_q_c_dim14_stale_physical_unit_fail_closed_gate import (
    _assert_production_slot_released,
    _attestation_request_for_handoff,
    _isolate_production_process_lifecycle_slot,  # noqa: F401 - autouse fixture
)

pytestmark = [pytest.mark.qualification, pytest.mark.gate]


def test_afs_prd05_s2b_immediate_strict_reopen_after_close_is_refused(
    tmp_path: Path,
) -> None:
    d4, err = load_d4_launcher_module()
    assert err is None, f"integration import blocked: {err}"
    environment = d4._ac3_environment()
    revision_id = "rev-afs-prd05-s2b-reopen"
    storage, adapter, governance, composition_builder, stores = _activate_durable_traffic_serving(
        d4,
        tmp_path,
        environment=environment,
        revision_id=revision_id,
        marker="afs-prd05-s2b",
    )
    before = _authority_snapshot(stores, adapter, environment=environment, revision_id=revision_id)

    session = _open_strict_session(
        storage=storage,
        environment=environment,
        governance=governance,
        adapter=adapter,
        composition_builder=composition_builder,
    )
    _revision, _request, unit_ref = _attestation_request_for_handoff(session)
    session.close()
    assert session._closed is True
    assert adapter._units[unit_ref].admission.admission_closed() is True
    _assert_production_slot_released()

    with patch(
        "intergrax.applications._shared.production_lifecycle.ProductionLifecycleLauncher.deploy_and_activate",
        side_effect=AssertionError("unauthorized activation on same-process reopen"),
    ):
        with pytest.raises(StrictProductionServingLauncherError) as refusal:
            open_strict_production_serving_session(
                storage=storage,
                environment=environment,
                governance=governance,
                deployment_adapter=adapter,
                composition_builder=composition_builder,
                application_composition=d4._qualification_application_composition(storage.agent_distribution_db.parent),
                missing_continuation_file_policy="empty",
            )

    assert "attestation" in str(refusal.value)
    _assert_production_slot_released()
    assert adapter._units[unit_ref].admission.admission_closed() is True
    after = _authority_snapshot(stores, adapter, environment=environment, revision_id=revision_id)
    assert after.serving_pointer_revision == before.serving_pointer_revision
    assert after.active_revision_ids == before.active_revision_ids
