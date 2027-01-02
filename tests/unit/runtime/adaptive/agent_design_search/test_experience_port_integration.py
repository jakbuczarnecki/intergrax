# © Artur Czarnecki. All rights reserved.

"""AHS-XP-03 V-XP: ADAS production path through the Memory port, failing closed when Memory refuses."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from intergrax.contracts.agent_run import RequestIdentity
from intergrax.contracts.orchestration_enums import MergeStrategy
from intergrax.memory.contracts.experience_consent import ExperienceConsentDenied, ExperienceEnvironment
from intergrax.memory.contracts.trusted_experience import (
    ExperienceMemoryError,
    ExperienceScope,
)
from intergrax.memory.experience_consent_registry import InMemoryExperienceConsentRegistry
from intergrax.memory.stores.sqlite_trusted_experience_store import SQLiteTrustedExperienceService
from intergrax.memory.trusted_experience_service import InMemoryTrustedExperienceService
from intergrax.runtime.adaptive.agent_design_search.archive import AgentDesignArchive, InMemoryAgentDesignArchive
from intergrax.runtime.adaptive.agent_design_search.contracts import SearchSelectionOutcome
from intergrax.runtime.adaptive.agent_design_search.experience_contracts import ExperiencePublicationDenied
from intergrax.runtime.adaptive.agent_design_search.experience_memory import AdasExperienceMemory
from intergrax.runtime.adaptive.agent_design_search.experience_port_adapter import (
    ArchiveExperienceProvenanceVerifier,
    PortExperienceMemory,
    build_default_experience_memory,
)
from intergrax.runtime.adaptive.agent_design_search.experiment_bridge import AdasExperimentBridge
from intergrax.runtime.adaptive.agent_design_search.lab_experience_composition import (
    LabExperienceComposition,
    LabPublicationConsent,
    compose_lab_experience,
    compose_lab_search_controller,
)
from intergrax.runtime.adaptive.agent_design_search.search_policy import AgentDesignSearchPolicy
from intergrax.runtime.adaptive.agent_design_search.sqlite_experience_usage_journal import (
    SQLiteExperienceUsageJournal,
)
from intergrax.runtime.adaptive.agent_design_search.static_gate import AgentStaticGate
from intergrax.runtime.adaptive.profile_version_store import InMemoryProfileVersionStore
from tests.unit.memory.test_trusted_experience_port import _grant_ops
from tests.unit.runtime.adaptive.agent_design_search.lab_eval import lab_admission, lab_evaluator
from tests.unit.runtime.adaptive.agent_design_search.test_experience import _IDENTITY, _RETENTION, _query, _search
from tests.unit.runtime.adaptive.agent_design_search.test_search_controller import (
    AdasLabBudgetLedger,
    FinalResponseLabRootPort,
    sample_w1_objective,
    seed_baseline_profile,
)

pytestmark = pytest.mark.unit

_SCOPE = ExperienceScope("tenant-a", "ws-a")


def _lab() -> ExperienceEnvironment:
    return ExperienceEnvironment.LAB


def _production() -> ExperienceEnvironment:
    return ExperienceEnvironment.PRODUCTION


def _registry() -> InMemoryExperienceConsentRegistry:
    registry = InMemoryExperienceConsentRegistry(environment=_lab)
    registry.record_consent("test-explicit-consent", _SCOPE, granted_by="operator")
    return registry


async def _setup(tmp_path: Path, *, grant: bool = True):
    archive = InMemoryAgentDesignArchive()
    objective, run, _ = await _search(archive)
    (candidate_id,) = run.generated_candidate_ids
    port = SQLiteTrustedExperienceService(
        str(tmp_path / "exp.db"),
        environment=_lab,
        provenance_verifier=ArchiveExperienceProvenanceVerifier(archive=archive),
    )
    if grant:
        port.grant_publisher(_SCOPE, str(_IDENTITY.user_id))
    _grant_ops(port, _SCOPE, principal=str(_IDENTITY.user_id))
    memory = build_default_experience_memory(port=port, archive=archive)
    return memory, port, objective, candidate_id


def _q():
    return _query(reference_time=datetime.now(UTC) + timedelta(seconds=1))


async def test_default_composition_is_port_backed_and_round_trips(tmp_path: Path) -> None:
    memory, port, objective, cid = await _setup(tmp_path)
    assert isinstance(memory, PortExperienceMemory)
    reference = memory.publish(_IDENTITY, objective=objective, candidate_id=cid, retention=_RETENTION)
    recall = memory.recall(_IDENTITY, _q())
    assert [i.reference.experience_id for i in recall.experiences] == [reference.experience_id]
    port.close()


async def test_unauthorized_publication_fails_closed(tmp_path: Path) -> None:
    memory, port, objective, cid = await _setup(tmp_path, grant=False)
    with pytest.raises(ExperiencePublicationDenied):
        memory.publish(_IDENTITY, objective=objective, candidate_id=cid, retention=_RETENTION)
    assert memory.recall(_IDENTITY, _q()).experiences == ()
    port.close()


async def test_held_and_deleted_experience_not_recalled(tmp_path: Path) -> None:
    memory, port, objective, cid = await _setup(tmp_path)
    ref = memory.publish(_IDENTITY, objective=objective, candidate_id=cid, retention=_RETENTION)
    assert port.place_legal_hold(_SCOPE, ref.experience_id, caller_id=str(_IDENTITY.user_id))
    assert memory.recall(_IDENTITY, _q()).experiences == ()
    assert port.release_legal_hold(_SCOPE, ref.experience_id, caller_id=str(_IDENTITY.user_id))
    assert len(memory.recall(_IDENTITY, _q()).experiences) == 1
    assert port.delete(_SCOPE, ref.experience_id, at=datetime.now(UTC), caller_id=str(_IDENTITY.user_id))
    assert memory.recall(_IDENTITY, _q()).experiences == ()
    port.close()


async def test_memory_failure_on_recall_is_closed_and_foreign_tenant_gets_nothing(tmp_path: Path) -> None:
    memory, port, objective, cid = await _setup(tmp_path)
    memory.publish(_IDENTITY, objective=objective, candidate_id=cid, retention=_RETENTION)

    class _Broken:
        def retrieve(self, query: object, *, caller_id: str) -> object:
            raise ExperienceMemoryError("down")

    broken = PortExperienceMemory(port=_Broken(), archive=InMemoryAgentDesignArchive())  # type: ignore[arg-type]
    recall = broken.recall(_IDENTITY, _q())
    assert recall.experiences == () and recall.truncated
    foreign = RequestIdentity(tenant_id="tenant-b", user_id="user-a")
    assert memory.recall(foreign, _q()).experiences == ()
    port.close()


class _SpyPort:
    """Delegates to the Memory service and records what crosses the port."""

    def __init__(self, inner: InMemoryTrustedExperienceService) -> None:
        self.inner = inner
        self.retrieves = 0
        self.published: list[object] = []

    @property
    def provenance_verifier(self):  # type: ignore[no-untyped-def]
        return self.inner.provenance_verifier  # the composition checks the verifier of the service

    def quality_of(self, scope, experience_id, *, caller_id):  # type: ignore[no-untyped-def]
        return self.inner.quality_of(scope, experience_id, caller_id=caller_id)

    def demote(self, scope, experience_id, demotion, *, caller_id):  # type: ignore[no-untyped-def]
        return self.inner.demote(scope, experience_id, demotion, caller_id=caller_id)

    def publish(self, request):  # type: ignore[no-untyped-def]
        self.published.append(request)
        return self.inner.publish(request)

    def retrieve(self, query, *, caller_id):  # type: ignore[no-untyped-def]
        self.retrieves += 1
        return self.inner.retrieve(query, caller_id=caller_id)

    def delete(self, scope, experience_id, *, at, caller_id):  # type: ignore[no-untyped-def]
        return self.inner.delete(scope, experience_id, at=at, caller_id=caller_id)

    def place_legal_hold(self, scope, experience_id, *, caller_id):  # type: ignore[no-untyped-def]
        return self.inner.place_legal_hold(scope, experience_id, caller_id=caller_id)

    def release_legal_hold(self, scope, experience_id, *, caller_id):  # type: ignore[no-untyped-def]
        return self.inner.release_legal_hold(scope, experience_id, caller_id=caller_id)


def _spy(archive: AgentDesignArchive | None = None) -> _SpyPort:
    inner = InMemoryTrustedExperienceService(
        authorized_publishers={_SCOPE: frozenset({str(_IDENTITY.user_id)})},
        environment=_lab,
        provenance_verifier=ArchiveExperienceProvenanceVerifier(archive=archive or InMemoryAgentDesignArchive()),
    )
    return _SpyPort(_grant_ops(inner, _SCOPE, principal=str(_IDENTITY.user_id)))


def _compose(**options) -> LabExperienceComposition:  # type: ignore[no-untyped-def]
    """``compose_lab_experience`` with a volatile journal."""
    options.setdefault("feedback_caller_id", str(_IDENTITY.user_id))
    return compose_lab_experience(journal=SQLiteExperienceUsageJournal(Path(":memory:")), **options)


_CONSENT = LabPublicationConsent(consent_ref="test-explicit-consent", tenant_id="tenant-a", workspace_id="ws-a")


def _composed_controller(archive, composition, baseline_merge: MergeStrategy):  # type: ignore[no-untyped-def]
    versions = InMemoryProfileVersionStore()
    baseline = seed_baseline_profile(versions, merge=baseline_merge)
    objective = sample_w1_objective(baseline=baseline)
    port = FinalResponseLabRootPort()
    controller = compose_lab_search_controller(
        production_mode=False,
        experience=composition,
        archive=archive,
        static_gate=AgentStaticGate(versions),
        experiment_bridge=AdasExperimentBridge(port),
        evaluator=lab_evaluator(),
        policy=AgentDesignSearchPolicy(objective=objective, ledger=AdasLabBudgetLedger()),
        task_input="lab-task",
        baseline_merge_strategy=baseline_merge,
        admission_context=lab_admission(),
    )
    return controller, objective, port


@pytest.mark.asyncio
async def test_production_composed_search_recalls_through_the_memory_port() -> None:
    archive = InMemoryAgentDesignArchive()
    port = _spy(archive)
    objective, run, _ = await _search(archive, baseline_merge=MergeStrategy.CONCAT)
    (candidate_id,) = run.generated_candidate_ids
    publisher = _compose(
        port=port, archive=archive, identity=_IDENTITY, publication_consent=_CONSENT, consent_registry=_registry()
    )
    reference = publisher.recaller.publish(
        _IDENTITY, objective=objective, candidate_id=candidate_id, retention=_RETENTION
    )
    assert len(port.published) == 1

    recall_only = _compose(port=port, archive=archive, identity=_IDENTITY)
    controller, new_objective, lab_port = _composed_controller(archive, recall_only, MergeStrategy.CONCAT)
    before = port.retrieves
    result = await controller.run(new_objective)
    assert port.retrieves > before  # the search consulted Memory, not an ADAS-owned store
    assert result.selection_outcome is SearchSelectionOutcome.ABSTAIN
    assert result.stop_reason == f"experience_counterexample:{reference.experience_id}"
    assert len(lab_port.execution_ids) == 1  # baseline arm only
    assert len(port.published) == 1  # recall-only: the search published nothing
    assert not isinstance(recall_only.recaller, AdasExperienceMemory)


@pytest.mark.asyncio
async def test_publication_is_disabled_without_an_explicit_consent() -> None:
    archive = InMemoryAgentDesignArchive()
    port = _spy(archive)
    default = _compose(port=port, archive=archive, identity=_IDENTITY)
    assert default.publication is None
    controller, objective, _ = _composed_controller(archive, default, MergeStrategy.LAST_WINS)
    result = await controller.run(objective)
    assert result.selection_outcome is SearchSelectionOutcome.SELECT_CANDIDATE
    assert port.published == []
    enabled = _compose(
        port=port, archive=archive, identity=_IDENTITY, publication_consent=_CONSENT, consent_registry=_registry()
    )
    assert enabled.publication is not None and enabled.publication.publisher is enabled.recaller


def test_consent_must_be_explicit_and_match_the_identity_tenant() -> None:
    with pytest.raises(ValueError):
        LabPublicationConsent(consent_ref=" ", tenant_id="tenant-a", workspace_id="ws-a")
    foreign = LabPublicationConsent(consent_ref="c", tenant_id="tenant-b", workspace_id="ws-a")
    with pytest.raises(ValueError):
        _compose(
            port=_spy(archive := InMemoryAgentDesignArchive()),
            archive=archive,
            identity=_IDENTITY,
            publication_consent=foreign,
            consent_registry=_registry(),
        )


@pytest.mark.asyncio
async def test_published_confidence_is_the_configured_value_and_is_validated() -> None:
    archive = InMemoryAgentDesignArchive()
    port = _spy(archive)
    objective, run, _ = await _search(archive)
    (candidate_id,) = run.generated_candidate_ids
    composition = _compose(
        port=port,
        archive=archive,
        identity=_IDENTITY,
        publication_consent=_CONSENT,
        consent_registry=_registry(),
        confidence=0.65,
    )
    composition.recaller.publish(_IDENTITY, objective=objective, candidate_id=candidate_id, retention=_RETENTION)
    assert port.published[0].confidence == 0.65  # type: ignore[attr-defined]
    for bad in (-0.1, 1.5):
        with pytest.raises(ValueError):
            _compose(port=port, archive=archive, identity=_IDENTITY, confidence=bad)


def _other_workspace(objective):  # type: ignore[no-untyped-def]
    return objective.model_copy(update={"workspace_id": "ws-b"})


@pytest.mark.asyncio
async def test_publication_refuses_a_consent_of_another_workspace() -> None:
    archive = InMemoryAgentDesignArchive()
    port = _spy(archive)
    objective, run, _ = await _search(archive)
    (candidate_id,) = run.generated_candidate_ids
    composition = _compose(
        port=port, archive=archive, identity=_IDENTITY, publication_consent=_CONSENT, consent_registry=_registry()
    )
    controller, _, _ = _composed_controller(archive, composition, MergeStrategy.LAST_WINS)
    controller._publish_experience(_other_workspace(objective), candidate_id, SearchSelectionOutcome.SELECT_CANDIDATE)
    assert port.published == []
    controller._publish_experience(objective, candidate_id, SearchSelectionOutcome.SELECT_CANDIDATE)
    assert len(port.published) == 1


@pytest.mark.asyncio
async def test_revoked_consent_refuses_further_publication() -> None:
    archive = InMemoryAgentDesignArchive()
    port = _spy(archive)
    objective, run, _ = await _search(archive)
    (candidate_id,) = run.generated_candidate_ids
    registry = _registry()
    composition = _compose(
        port=port, archive=archive, identity=_IDENTITY, publication_consent=_CONSENT, consent_registry=registry
    )
    controller, _, _ = _composed_controller(archive, composition, MergeStrategy.LAST_WINS)
    assert registry.revoke("test-explicit-consent", _SCOPE)
    controller._publish_experience(objective, candidate_id, SearchSelectionOutcome.SELECT_CANDIDATE)
    assert port.published == []
    with pytest.raises(ExperienceConsentDenied):  # a composition built after the revocation is refused too
        _compose(
            port=port, archive=archive, identity=_IDENTITY, publication_consent=_CONSENT, consent_registry=registry
        )


def test_an_unrecorded_or_registryless_consent_is_not_enough() -> None:
    archive = InMemoryAgentDesignArchive()
    with pytest.raises(ExperienceConsentDenied):
        _compose(
            port=_spy(archive),
            archive=archive,
            identity=_IDENTITY,
            publication_consent=LabPublicationConsent("self-asserted", "tenant-a", "ws-a"),
            consent_registry=_registry(),
        )
    with pytest.raises(ValueError):
        _compose(port=_spy(archive), archive=archive, identity=_IDENTITY, publication_consent=_CONSENT)


@pytest.mark.asyncio
async def test_publication_is_refused_outside_the_lab_environment() -> None:
    archive = InMemoryAgentDesignArchive()
    port = _spy(archive)
    objective, run, _ = await _search(archive)
    (candidate_id,) = run.generated_candidate_ids
    state = {"env": ExperienceEnvironment.LAB}
    registry = InMemoryExperienceConsentRegistry(environment=lambda: state["env"])
    registry.record_consent("test-explicit-consent", _SCOPE, granted_by="operator")
    composition = _compose(
        port=port, archive=archive, identity=_IDENTITY, publication_consent=_CONSENT, consent_registry=registry
    )
    controller, _, _ = _composed_controller(archive, composition, MergeStrategy.LAST_WINS)
    state["env"] = ExperienceEnvironment.PRODUCTION
    controller._publish_experience(objective, candidate_id, SearchSelectionOutcome.SELECT_CANDIDATE)
    assert port.published == []
    with pytest.raises(ExperienceConsentDenied):
        _compose(
            port=port, archive=archive, identity=_IDENTITY, publication_consent=_CONSENT, consent_registry=registry
        )


@pytest.mark.asyncio
async def test_lab_only_experience_is_not_returned_outside_the_lab_environment(tmp_path: Path) -> None:
    memory, port, objective, cid = await _setup(tmp_path)
    memory.publish(_IDENTITY, objective=objective, candidate_id=cid, retention=_RETENTION)
    assert len(memory.recall(_IDENTITY, _q()).experiences) == 1
    port._environment = _production  # the same Memory store read from a production deployment
    assert memory.recall(_IDENTITY, _q()).experiences == ()
    port.close()


@pytest.mark.asyncio
async def test_memory_refuses_to_publish_lab_only_experience_in_production(tmp_path: Path) -> None:
    memory, port, objective, cid = await _setup(tmp_path)
    port._environment = _production
    with pytest.raises(ExperiencePublicationDenied):
        memory.publish(_IDENTITY, objective=objective, candidate_id=cid, retention=_RETENTION)
    port.close()


def test_lab_composition_without_patching_is_strict_by_default_and_lab_when_asked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from intergrax.runtime.execution.budget.owner_accounting_factory import (
        ENV_ACCOUNTING_DB,
        DurableAccountingStoreRequired,
    )

    monkeypatch.delenv(ENV_ACCOUNTING_DB, raising=False)
    archive = InMemoryAgentDesignArchive()
    composition = _compose(port=_spy(archive), archive=archive, identity=_IDENTITY)
    versions = InMemoryProfileVersionStore()
    baseline = seed_baseline_profile(versions, merge=MergeStrategy.CONCAT)
    objective = sample_w1_objective(baseline=baseline)

    def build(**mode: bool):  # type: ignore[no-untyped-def]
        return compose_lab_search_controller(
            experience=composition,
            archive=InMemoryAgentDesignArchive(),
            static_gate=AgentStaticGate(versions),
            experiment_bridge=AdasExperimentBridge(FinalResponseLabRootPort()),
            evaluator=lab_evaluator(),
            policy=AgentDesignSearchPolicy(objective=objective, ledger=AdasLabBudgetLedger()),
            task_input="lab-task",
            baseline_merge_strategy=MergeStrategy.CONCAT,
            admission_context=lab_admission(),
            **mode,
        )

    with pytest.raises(DurableAccountingStoreRequired, match=ENV_ACCOUNTING_DB):
        build()
    assert build(production_mode=False) is not None
