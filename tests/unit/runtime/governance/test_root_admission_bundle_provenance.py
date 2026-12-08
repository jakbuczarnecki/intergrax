# © Artur Czarnecki. All rights reserved.

"""Root execution admission evidence records the host-admitted policy bundle (M-002 P51)."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest
from intergrax.applications._shared.harness_root_execution_launch_wiring import (
    build_harness_root_execution_authority_admission,
)
from intergrax.contracts.execution_identity import (
    mint_attempt_id,
    mint_execution_id,
    mint_run_id,
    mint_task_id,
)
from intergrax.contracts.runtime_execution_admission import (
    RootExecutionAuthorityAdmissionDisposition,
    RootExecutionAuthorityAdmissionRequest,
)
from intergrax.contracts.runtime_policy_bundle import (
    ImmutableRuntimePolicyBundle,
    PolicyBundleRule,
    build_immutable_runtime_policy_bundle,
)
from intergrax.runtime.execution.host_root_launch_evidence import (
    host_upstream_effective_authority_decision,
)
from intergrax.runtime.execution.request import ExecutionCapability
from intergrax.runtime.execution.root_execution_operation_mapping import (
    root_execution_operation_from_request,
)
from intergrax.runtime.execution.task_adapter import execution_request_from_task
from intergrax.runtime.governance.governance_evidence_composition import (
    build_governance_evidence_recorder,
)
from intergrax.runtime.governance.governance_evidence_persistence import (
    InMemoryGovernanceEvidencePersistence,
)
from intergrax.runtime.task.task import Task, TaskResult

pytestmark = pytest.mark.unit


def _bundle() -> ImmutableRuntimePolicyBundle:
    return build_immutable_runtime_policy_bundle(
        bundle_id="p51-host-policy",
        version="1.0.0",
        rules=(
            PolicyBundleRule(
                rule_id="p51.allow",
                description="allow",
                effect="allow",
                match_action="p51.action",
            ),
        ),
        issued_at=datetime(2026, 1, 1, tzinfo=UTC),
    )


def _authorize(bundle: ImmutableRuntimePolicyBundle | None) -> InMemoryGovernanceEvidencePersistence:
    persistence = InMemoryGovernanceEvidencePersistence()
    admission = build_harness_root_execution_authority_admission(
        governance_evidence_recorder=build_governance_evidence_recorder(persistence=persistence),
        admitted_policy_bundle=bundle,
    )
    task = Task(tenant_id="tenant-1", user_id="user-1", message="run")
    request = execution_request_from_task(
        task,
        capabilities=frozenset({ExecutionCapability.AGENT}),
        output_type=TaskResult,
    )
    result = admission.authorize(
        RootExecutionAuthorityAdmissionRequest(
            tenant_id="tenant-1",
            workspace_id="workspace-1",
            principal_id="user-1",
            root_execution_operation=root_execution_operation_from_request(request),
            collaborative_authority_scopes=("execute",),
            effective_authority_decision=host_upstream_effective_authority_decision(),
            task_id=mint_task_id(),
            run_id=mint_run_id(),
            attempt_id=mint_attempt_id(),
            execution_id=mint_execution_id(),
        )
    )
    assert result.disposition is RootExecutionAuthorityAdmissionDisposition.ALLOWED
    return persistence


def test_admission_fact_carries_the_admitted_bundle() -> None:
    bundle = _bundle()

    [fact] = _authorize(bundle).facts

    assert fact.policy_bundle_id == "p51-host-policy"
    assert fact.policy_bundle_version == "1.0.0"
    assert fact.policy_bundle_digest == bundle.canonical_digest


def test_admission_fact_without_a_bundle_invents_nothing() -> None:
    [fact] = _authorize(None).facts

    assert (fact.policy_bundle_id, fact.policy_bundle_version, fact.policy_bundle_digest) == ("", "", "")


def test_tampered_bundle_digest_is_rejected() -> None:
    tampered = _bundle().model_copy(update={"canonical_digest": "sha256:" + "0" * 64})

    with pytest.raises(ValueError, match="bundle_canonical_digest_mismatch"):
        build_harness_root_execution_authority_admission(admitted_policy_bundle=tampered)
