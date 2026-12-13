# © Artur Czarnecki. All rights reserved.

"""AHS-XP-04/05: forged packages and missing evidence are refused on the executor itself."""

from __future__ import annotations

import pytest
from intergrax.runtime.adaptive.adaptation_executor import AdaptationExecutor
from intergrax.runtime.adaptive.adaptation_models import AdaptationEngineRunResult, AdaptationProposalPackage
from intergrax.runtime.adaptive.contracts import ProfileVersionStatus
from intergrax.runtime.adaptive.profile_lifecycle import ProfileVersionLifecycleManager
from intergrax.runtime.adaptive.profile_mutation_store import InMemoryAdaptiveProfileMutationStore
from intergrax.runtime.adaptive.profile_pointer_store import InMemoryProfileActivePointerStore
from intergrax.runtime.adaptive.profile_promotion import (
    InMemoryProfileEvidenceStore,
    ProfileEvidenceItem,
    ProfilePromotionEvidenceBundle,
    evaluate_profile_promotion,
)
from intergrax.runtime.adaptive.profile_version_store import InMemoryProfileVersionStore
from intergrax.runtime.adaptive.promotion_authority import ProposalStoreIssuedLedger
from intergrax.runtime.adaptive.proposal_store import InMemoryProposalStore
from tests.unit.runtime.adaptive.promotion_support import EVIDENCE, RegisteringLedger
from tests.unit.runtime.adaptive.test_adaptation_executor_promotion_authority import _routing_package

pytestmark = [pytest.mark.unit]

_TENANT = "tenant_a"
_TASK = "echo.basic"


def _executor(*, ledger: RegisteringLedger | None, evidence: object | None) -> AdaptationExecutor:
    store = InMemoryProfileVersionStore()
    pointers = InMemoryProfileActivePointerStore()
    return AdaptationExecutor(
        profile_store=store,
        pointer_store=pointers,
        lifecycle_manager=ProfileVersionLifecycleManager(store),
        mutation_store=InMemoryAdaptiveProfileMutationStore(version_store=store, pointer_store=pointers),
        issued_ledger=ledger,
        evidence_store=evidence,  # type: ignore[arg-type]
    )


def _complete(version_id: str, target: ProfileVersionStatus) -> ProfilePromotionEvidenceBundle:
    bundle = EVIDENCE.get_bundle(version_id, target_status=target)
    assert bundle is not None
    return bundle


def _forged_consistent_package() -> AdaptationProposalPackage:
    """Every flag and the envelope result are set to pass; AHI never issued this package."""
    return _routing_package().model_copy(
        update={"proposal_id": "prop_forged", "passed_all_gates": True, "capability_gate_passed": True}
    )


def test_gate_flags_default_to_not_passed() -> None:
    fields = AdaptationProposalPackage.model_fields
    assert fields["capability_gate_passed"].default is False
    assert fields["golden_scenario_gate_passed"].default is False


def test_forged_consistent_package_is_refused_on_shadow_and_apply() -> None:
    executor = _executor(ledger=RegisteringLedger(), evidence=EVIDENCE)
    forged = _forged_consistent_package()
    with pytest.raises(ValueError, match="not issued"):
        executor.shadow(forged, tenant_id=_TENANT, task_class=_TASK)
    with pytest.raises(ValueError, match="not issued"):
        executor.apply(
            forged,
            tenant_id=_TENANT,
            task_class=_TASK,
            version_id="draft-routing-echo-rag_tier_deep",
            expected_active_version_id=None,
        )


def test_issued_package_altered_after_issue_is_refused() -> None:
    ledger = RegisteringLedger()
    issued = ledger.register(_routing_package())
    altered = issued.model_copy(update={"gate_reasons": ["tampered"]})
    executor = _executor(ledger=ledger, evidence=EVIDENCE)
    with pytest.raises(ValueError, match="differs from the package issued"):
        executor.shadow(altered, tenant_id=_TENANT, task_class=_TASK)


def test_missing_ledger_fails_closed() -> None:
    executor = _executor(ledger=None, evidence=EVIDENCE)
    with pytest.raises(ValueError, match="no issued-package ledger"):
        executor.shadow(_routing_package(), tenant_id=_TENANT, task_class=_TASK)


def test_shadow_without_evidence_is_refused() -> None:
    ledger = RegisteringLedger()
    package = ledger.register(_routing_package())
    for evidence in (None, InMemoryProfileEvidenceStore()):
        executor = _executor(ledger=ledger, evidence=evidence)
        with pytest.raises(ValueError, match="Promotion evidence refused"):
            executor.shadow(package, tenant_id=_TENANT, task_class=_TASK)


def test_canary_and_apply_without_evidence_are_refused() -> None:
    ledger = RegisteringLedger()
    package = ledger.register(_routing_package())
    evidence = InMemoryProfileEvidenceStore()
    version_id = package.candidate.profile_draft.version_id  # type: ignore[union-attr]
    evidence.put(_complete(version_id, ProfileVersionStatus.SHADOW))
    executor = _executor(ledger=ledger, evidence=evidence)
    executor.shadow(package, tenant_id=_TENANT, task_class=_TASK)
    artifact_type = package.candidate.profile_draft.artifact_type  # type: ignore[union-attr]
    with pytest.raises(ValueError, match="Promotion evidence refused"):
        executor.canary(tenant_id=_TENANT, task_class=_TASK, version_id=version_id, artifact_type=artifact_type)
    with pytest.raises(ValueError, match="Promotion evidence refused"):
        executor.apply(
            package,
            tenant_id=_TENANT,
            task_class=_TASK,
            version_id=version_id,
            expected_active_version_id=None,
        )


def test_incomplete_apply_bundle_is_refused_with_reason() -> None:
    ledger = RegisteringLedger()
    package = ledger.register(_routing_package())
    version_id = package.candidate.profile_draft.version_id  # type: ignore[union-attr]
    evidence = InMemoryProfileEvidenceStore()
    evidence.put(_complete(version_id, ProfileVersionStatus.SHADOW))
    evidence.put(_complete(version_id, ProfileVersionStatus.ACTIVE).model_copy(update={"canary_evaluation_ref": " "}))
    executor = _executor(ledger=ledger, evidence=evidence)
    executor.shadow(package, tenant_id=_TENANT, task_class=_TASK)
    with pytest.raises(ValueError, match="Missing canary evaluation evidence"):
        executor.apply(
            package,
            tenant_id=_TENANT,
            task_class=_TASK,
            version_id=version_id,
            expected_active_version_id=None,
        )


def test_complete_evidence_and_issued_package_apply() -> None:
    ledger = RegisteringLedger()
    package = ledger.register(_routing_package())
    version_id = package.candidate.profile_draft.version_id  # type: ignore[union-attr]
    executor = _executor(ledger=ledger, evidence=EVIDENCE)
    executor.shadow(package, tenant_id=_TENANT, task_class=_TASK)
    result = executor.apply(
        package,
        tenant_id=_TENANT,
        task_class=_TASK,
        version_id=version_id,
        expected_active_version_id=None,
    )
    assert result.applied_version_id == version_id


class _Resolver:
    def __init__(self, known: set[str]) -> None:
        self._known = known

    def resolves(self, item: ProfileEvidenceItem, reference: str) -> bool:
        return reference in self._known


def test_reference_resolver_rejects_unresolved_references() -> None:
    bundle = _complete("v1", ProfileVersionStatus.SHADOW).model_copy(
        update={"source_status": ProfileVersionStatus.DRAFT}
    )
    known = {"eval/report.json", "ref/rollback", "ref/ticket"}
    decision = evaluate_profile_promotion(bundle, resolver=_Resolver(known))
    assert decision.approved is False
    assert decision.reasons == ["Unresolved security_adversarial reference"]
    assert evaluate_profile_promotion(bundle, resolver=_Resolver(known | {"ref/security"})).approved is True


def _store_ledger(package: AdaptationProposalPackage, *, tenant: str = _TENANT, task: str = _TASK):
    store = InMemoryProposalStore()
    store.append_run(AdaptationEngineRunResult(tenant_id=tenant, task_class=task, packages=[package]))
    return ProposalStoreIssuedLedger(store)


def test_proposal_store_ledger_filters_on_tenant_task_class_and_id() -> None:
    package = _routing_package()
    ledger = _store_ledger(package)
    pid = package.proposal_id
    assert ledger.get_issued(pid, tenant_id=_TENANT, task_class=_TASK) == package
    assert ledger.get_issued(pid, tenant_id=_TENANT, task_class="echo.other") is None
    assert ledger.get_issued(pid, tenant_id="tenant_b", task_class=_TASK) is None
    assert ledger.get_issued("prop_unknown", tenant_id=_TENANT, task_class=_TASK) is None


def test_package_issued_for_one_task_class_is_refused_under_another() -> None:
    package = _routing_package()
    executor = _executor(ledger=_store_ledger(package), evidence=EVIDENCE)
    version_id = package.candidate.profile_draft.version_id  # type: ignore[union-attr]
    with pytest.raises(ValueError, match="not issued"):
        executor.shadow(package, tenant_id=_TENANT, task_class="echo.other")
    with pytest.raises(ValueError, match="not issued"):
        executor.apply(
            package,
            tenant_id=_TENANT,
            task_class="echo.other",
            version_id=version_id,
            expected_active_version_id=None,
        )
    executor.shadow(package, tenant_id=_TENANT, task_class=_TASK)


def test_canary_requires_the_issued_package() -> None:
    package = _routing_package()
    version_id = package.candidate.profile_draft.version_id  # type: ignore[union-attr]
    artifact_type = package.candidate.profile_draft.artifact_type  # type: ignore[union-attr]
    ledger = RegisteringLedger()
    ledger.register(package)
    executor = _executor(ledger=ledger, evidence=EVIDENCE)
    executor.shadow(package, tenant_id=_TENANT, task_class=_TASK)
    empty = AdaptationExecutor(
        profile_store=executor._profile_store,
        pointer_store=executor._pointer_store,
        lifecycle_manager=executor._lifecycle_manager,
        mutation_store=executor._mutation_store,
        issued_ledger=RegisteringLedger(),
        evidence_store=EVIDENCE,
    )
    with pytest.raises(ValueError, match="not issued"):
        empty.canary(tenant_id=_TENANT, task_class=_TASK, version_id=version_id, artifact_type=artifact_type)
    executor.canary(tenant_id=_TENANT, task_class=_TASK, version_id=version_id, artifact_type=artifact_type)
