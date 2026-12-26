# © Artur Czarnecki. All rights reserved.

"""AHE-W4-01..05: experience identity, retention, retrieval, reuse and quality controls."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from intergrax.contracts.agent_run import RequestIdentity
from intergrax.contracts.orchestration_enums import MergeStrategy
from intergrax.memory.contracts.enterprise_memory_record import MemoryRecordTrust, MemoryTrustClass
from intergrax.memory.contracts.memory_security_governance import MemoryGovernanceDenied
from intergrax.memory.contracts.procedural_memory import ProceduralMemoryScope, ProcedureRecord
from intergrax.memory.memory_security_governance_service import build_default_memory_security_governance_service
from intergrax.memory.procedural_memory_service import (
    ProceduralMemoryService,
    build_default_procedural_memory_strategies,
)
from intergrax.memory.stores.in_memory_procedural_memory_store import InMemoryProceduralMemoryStore
from intergrax.runtime.adaptive.agent_design_search.archive import AgentDesignArchive, InMemoryAgentDesignArchive
from intergrax.runtime.adaptive.agent_design_search.contracts import (
    AgentDesignObjective,
    AgentDesignSearchRun,
    SearchSelectionOutcome,
)
from intergrax.runtime.adaptive.agent_design_search.experience_contracts import (
    AdasExperienceReference,
    ExperienceError,
    ExperienceOutcome,
    ExperiencePublicationDenied,
    ExperiencePublicationGrant,
    ExperienceQualificationError,
)
from intergrax.runtime.adaptive.agent_design_search.experience_memory import (
    AdasExperienceMemory,
    ExperienceQuery,
    ExperienceRecall,
)
from intergrax.runtime.adaptive.agent_design_search.experience_strategy import (
    ExperienceGuidedVariantStrategy,
    propose_w2_with_experience,
)
from intergrax.runtime.adaptive.agent_design_search.experiment_bridge import AdasExperimentBridge
from intergrax.runtime.adaptive.agent_design_search.search_controller import AgentDesignSearchController
from intergrax.runtime.adaptive.agent_design_search.search_policy import AgentDesignSearchPolicy
from intergrax.runtime.adaptive.agent_design_search.sqlite_archive import SQLiteAgentDesignArchive
from intergrax.runtime.adaptive.agent_design_search.sqlite_experience_store import SQLiteAdasExperienceStore
from intergrax.runtime.adaptive.agent_design_search.static_gate import AgentStaticGate
from intergrax.runtime.adaptive.agent_design_search.strategies import AgentDesignStrategy, RuleBasedVariantStrategy
from intergrax.runtime.adaptive.profile_version_store import InMemoryProfileVersionStore
from tests.unit.memory.governance_source_fixtures import PermissiveCanonicalGovernanceSourceAuthority
from tests.unit.runtime.adaptive.agent_design_search.lab_eval import lab_admission, lab_evaluator
from tests.unit.runtime.adaptive.agent_design_search.test_search_controller import (
    AdasLabBudgetLedger,
    FinalResponseLabRootPort,
    sample_w1_objective,
    seed_baseline_profile,
)
from tests.unit.runtime.adaptive.agent_design_search.test_strategies import w2_context, w2_objective

pytestmark = pytest.mark.unit

_IDENTITY = RequestIdentity(tenant_id="tenant-a", user_id="user-a")
_RETENTION = timedelta(days=90)


@pytest.fixture(autouse=True)
def _lab_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """The ADAS SQLite store is LAB-only (AHS-W4-02); these tests exercise it in LAB."""
    monkeypatch.setenv("INTERGRAX_ENV", "dev")
    monkeypatch.setenv("INTERGRAX_ADAS_LAB", "1")


@dataclass
class _Authority:
    """Test double for the Memory-owner publication authority."""

    confidence: float = 0.9
    trust_class: MemoryTrustClass = MemoryTrustClass.SYSTEM_GENERATED

    def __post_init__(self) -> None:
        self.consents: set[tuple[str, str]] = set()

    def authorize_publication(self, reference: AdasExperienceReference) -> ExperiencePublicationGrant:
        source = f"mem-{reference.experience_id[:16]}"
        self.consents.add((reference.experience_id, source))
        return ExperiencePublicationGrant(
            source_memory_id=source,
            source_memory_revision=1,
            trust=MemoryRecordTrust(trust_class=self.trust_class, confidence=self.confidence),
        )

    def is_publication_valid(self, *, experience_id: str, source_memory_id: str) -> bool:
        return (experience_id, source_memory_id) in self.consents


def _memory_service(store: InMemoryProceduralMemoryStore) -> ProceduralMemoryService:
    return ProceduralMemoryService(
        _store=store,
        _strategies=build_default_procedural_memory_strategies(),
        _security_governance=build_default_memory_security_governance_service(),
        _governance_source_authority=PermissiveCanonicalGovernanceSourceAuthority(),
    )


async def _search(
    archive: AgentDesignArchive,
    *,
    baseline_merge: MergeStrategy = MergeStrategy.LAST_WINS,
    strategy: AgentDesignStrategy | None = None,
) -> tuple[AgentDesignObjective, AgentDesignSearchRun, FinalResponseLabRootPort]:
    versions = InMemoryProfileVersionStore()
    baseline = seed_baseline_profile(versions, merge=baseline_merge)
    objective = sample_w1_objective(baseline=baseline)
    port = FinalResponseLabRootPort()
    controller = AgentDesignSearchController(
        production_mode=False,
        archive=archive,
        static_gate=AgentStaticGate(versions),
        strategy=strategy or RuleBasedVariantStrategy(),
        experiment_bridge=AdasExperimentBridge(port),
        evaluator=lab_evaluator(),
        policy=AgentDesignSearchPolicy(objective=objective, ledger=AdasLabBudgetLedger()),
        task_input="lab-task",
        baseline_merge_strategy=baseline_merge,
        admission_context=lab_admission(),
    )
    return objective, await controller.run(objective), port


@dataclass
class _World:
    archive: AgentDesignArchive
    store: InMemoryProceduralMemoryStore
    authority: _Authority
    memory: AdasExperienceMemory


def _world(archive: AgentDesignArchive | None = None, store: InMemoryProceduralMemoryStore | None = None) -> _World:
    archive = archive or InMemoryAgentDesignArchive()
    store = store if store is not None else InMemoryProceduralMemoryStore()
    authority = _Authority()
    memory = AdasExperienceMemory(memory=_memory_service(store), archive=archive, authority=authority)
    return _World(archive, store, authority, memory)


async def _published(
    world: _World, *, baseline_merge: MergeStrategy = MergeStrategy.LAST_WINS
) -> tuple[AgentDesignObjective, AdasExperienceReference]:
    objective, run, _ = await _search(world.archive, baseline_merge=baseline_merge)
    (candidate_id,) = run.generated_candidate_ids
    reference = world.memory.publish(_IDENTITY, objective=objective, candidate_id=candidate_id, retention=_RETENTION)
    return objective, reference


def _query(**changes: object) -> ExperienceQuery:
    query = ExperienceQuery(
        tenant_id="tenant-a",
        workspace_id="ws-a",
        task_class="merge-lab",
        domain="orchestration.profile",
        reference_time=datetime.now(UTC) + timedelta(seconds=1),
    )
    return replace(query, **changes)


def _reasons(recall: ExperienceRecall) -> list[str]:
    return [item.reason for item in recall.rejected]


def _only_record(store: InMemoryProceduralMemoryStore) -> tuple[ProceduralMemoryScope, ProcedureRecord]:
    ((key, record),) = list(store._records.items())
    assert key
    return ProceduralMemoryScope(tenant_id="tenant-a", user_id="user-a", workspace_id="ws-a"), record


def _tamper(store: InMemoryProceduralMemoryStore, record_changes: dict[str, object]) -> None:
    ((key, record),) = list(store._records.items())
    store._records[key] = replace(record, **record_changes)


def _swap_ref(refs: Sequence[str], name: str, value: str) -> tuple[str, ...]:
    prefix = f"adas:{name}:"
    return tuple(f"{prefix}{value}" if ref.startswith(prefix) else ref for ref in refs)


@pytest.mark.asyncio
async def test_identity_carries_scope_lineage_outcome_and_evidence() -> None:
    world = _world()
    objective, reference = await _published(world)
    bundle = world.archive.get_sealed_evidence_bundle(
        reference.evidence_bundle_id, tenant_id="tenant-a", workspace_id="ws-a"
    )
    assert bundle is not None
    assert reference.outcome is ExperienceOutcome.VERIFIED_IMPROVEMENT
    assert (reference.tenant_id, reference.workspace_id, reference.task_class) == ("tenant-a", "ws-a", "merge-lab")
    assert reference.candidate_id == bundle.candidate_id
    assert reference.lineage_id == bundle.candidate_record.lineage_id
    assert reference.evidence_bundle_digest == bundle.bundle_digest
    assert reference.baseline_version_id == objective.baseline.baseline_version_id
    _, record = _only_record(world.store)
    assert reference.evidence_bundle_digest in record.outcome_evidence.evidence_refs
    recall = world.memory.recall(_IDENTITY, _query())
    assert [item.reference for item in recall.experiences] == [reference]


@pytest.mark.asyncio
async def test_default_authority_publishes_nothing() -> None:
    archive = InMemoryAgentDesignArchive()
    store = InMemoryProceduralMemoryStore()
    memory = AdasExperienceMemory(memory=_memory_service(store), archive=archive)
    objective, run, _ = await _search(archive)
    (candidate_id,) = run.generated_candidate_ids
    with pytest.raises(ExperiencePublicationDenied):
        memory.publish(_IDENTITY, objective=objective, candidate_id=candidate_id, retention=_RETENTION)
    assert store._records == {}


@pytest.mark.asyncio
async def test_memory_governance_refuses_a_trust_escalating_grant() -> None:
    world = _world()
    world.authority.trust_class = MemoryTrustClass.USER_EXPLICIT
    with pytest.raises(MemoryGovernanceDenied):
        await _published(world)
    assert world.store._records == {}


@pytest.mark.asyncio
async def test_unknown_evidence_and_foreign_objective_are_not_experience() -> None:
    world = _world()
    objective, run, _ = await _search(world.archive)
    (candidate_id,) = run.generated_candidate_ids
    with pytest.raises(ExperienceQualificationError):
        world.memory.publish(_IDENTITY, objective=objective, candidate_id="cand_unknown", retention=_RETENTION)
    relabelled = objective.model_copy(update={"task_class": "other-task"})
    with pytest.raises(ExperienceQualificationError):
        world.memory.publish(_IDENTITY, objective=relabelled, candidate_id=candidate_id, retention=_RETENTION)
    assert world.store._records == {}


@pytest.mark.asyncio
async def test_poisoned_memory_records_never_influence() -> None:
    world = _world()
    _, reference = await _published(world)
    _, original = _only_record(world.store)

    _tamper(world.store, {"evidence_refs": _swap_ref(original.evidence_refs, "candidate", "cand_forged")})
    assert _reasons(world.memory.recall(_IDENTITY, _query())) == ["uncorroborated_evidence"]

    _tamper(world.store, {"evidence_refs": _swap_ref(original.evidence_refs, "task_class", "other")})
    assert _reasons(world.memory.recall(_IDENTITY, _query())) == ["identity_mismatch"]

    _tamper(world.store, {"evidence_refs": ("free text claiming success",)})
    assert _reasons(world.memory.recall(_IDENTITY, _query())) == ["malformed_references"]

    _tamper(world.store, {"evidence_refs": original.evidence_refs, "source_memory_id": "mem-forged"})
    recall = world.memory.recall(_IDENTITY, _query())
    assert _reasons(recall) == ["no_authority_consent"]
    assert recall.supporting(reference.delta) == ()


@pytest.mark.asyncio
async def test_revoked_consent_low_confidence_and_age_are_rejected() -> None:
    world = _world()
    await _published(world)
    later = datetime.now(UTC) + timedelta(days=31)
    assert _reasons(world.memory.recall(_IDENTITY, _query(reference_time=later))) == ["stale_or_future"]
    assert _reasons(world.memory.recall(_IDENTITY, _query(min_confidence=0.95))) == ["low_confidence"]
    # Past the retention window Memory itself no longer returns the record.
    expired = world.memory.recall(
        _IDENTITY, _query(reference_time=datetime.now(UTC) + timedelta(days=91), max_age=timedelta(days=365))
    )
    assert expired == ExperienceRecall()
    world.authority.consents.clear()
    assert _reasons(world.memory.recall(_IDENTITY, _query())) == ["no_authority_consent"]


@pytest.mark.asyncio
async def test_task_scope_workspace_and_tenant_isolation() -> None:
    world = _world()
    await _published(world)
    assert world.memory.recall(_IDENTITY, _query(task_class="summarize")).experiences == ()
    assert world.memory.recall(_IDENTITY, _query(workspace_id="ws-b")) == ExperienceRecall()
    other = RequestIdentity(tenant_id="tenant-b", user_id="user-b")
    assert world.memory.recall(other, _query(tenant_id="tenant-b")) == ExperienceRecall()
    with pytest.raises(ExperienceError):
        world.memory.recall(other, _query())
    colleague = RequestIdentity(tenant_id="tenant-a", user_id="user-b")
    assert world.memory.recall(colleague, _query()) == ExperienceRecall()

    # A record copied into another scope still cannot be corroborated there.
    _, record = _only_record(world.store)
    for tenant, workspace, identity in (("tenant-a", "ws-b", _IDENTITY), ("tenant-b", "ws-a", other)):
        scope = ProceduralMemoryScope(tenant_id=tenant, user_id=identity.user_id, workspace_id=workspace)
        world.store.upsert_procedure(scope, record)
        recall = world.memory.recall(identity, _query(tenant_id=tenant, workspace_id=workspace))
        assert recall.experiences == ()
        assert _reasons(recall) == ["uncorroborated_evidence"]


@pytest.mark.asyncio
async def test_counterexample_stops_the_retry_and_contradicts_support() -> None:
    world = _world()
    _, reference = await _published(world, baseline_merge=MergeStrategy.CONCAT)
    assert reference.outcome is ExperienceOutcome.COUNTEREXAMPLE
    assert world.memory.recall(_IDENTITY, _query()).supporting(reference.delta) == ()

    guided = ExperienceGuidedVariantStrategy(memory=world.memory, identity=_IDENTITY)
    _, run, port = await _search(world.archive, baseline_merge=MergeStrategy.CONCAT, strategy=guided)
    assert run.status == "completed"
    assert run.selection_outcome is SearchSelectionOutcome.ABSTAIN
    assert run.stop_reason.startswith("experience_counterexample:")
    assert run.generated_candidate_ids == ()
    assert len(port.execution_ids) == 1  # baseline arm only; no candidate execution


@pytest.mark.asyncio
async def test_verified_experience_is_cited_by_a_later_proposal() -> None:
    world = _world()
    objective, reference = await _published(world)
    assert reference.outcome is ExperienceOutcome.VERIFIED_IMPROVEMENT
    guided = ExperienceGuidedVariantStrategy(memory=world.memory, identity=_IDENTITY)
    later = objective.model_copy(update={"objective_id": "obj-w1-lab-2"})
    draft = guided.propose(
        objective=later,
        search_run_id="run-2",
        baseline=later.baseline,
        baseline_merge_strategy=MergeStrategy.LAST_WINS,
    )
    assert draft is not None
    (usage,) = guided.usage.for_search(tenant_id="tenant-a", workspace_id="ws-a", search_run_id="run-2")
    assert usage.used_experience_ids == (reference.experience_id,)
    assert reference.experience_id not in draft.design_rationale  # the journal carries the trace

    _, run, _ = await _search(world.archive, strategy=guided)
    assert run.selection_outcome is SearchSelectionOutcome.SELECT_CANDIDATE


@pytest.mark.asyncio
async def test_deletion_removes_influence() -> None:
    world = _world()
    objective, reference = await _published(world, baseline_merge=MergeStrategy.CONCAT)
    _, record = _only_record(world.store)
    removed = world.memory.forget(
        _IDENTITY, tenant_id="tenant-a", workspace_id="ws-a", source_memory_id=record.source_memory_id
    )
    assert removed == 1
    assert world.memory.recall(_IDENTITY, _query()) == ExperienceRecall()
    guided = ExperienceGuidedVariantStrategy(memory=world.memory, identity=_IDENTITY)
    draft = guided.propose(
        objective=objective,
        search_run_id="run-3",
        baseline=objective.baseline,
        baseline_merge_strategy=MergeStrategy.CONCAT,
    )
    assert draft is not None
    (usage,) = guided.usage.for_search(tenant_id="tenant-a", workspace_id="ws-a", search_run_id="run-3")
    assert usage.used_experience_ids == ()


@pytest.mark.asyncio
async def test_experience_survives_restart(tmp_path: Path) -> None:
    archive = SQLiteAgentDesignArchive(tmp_path / "adas.sqlite")
    first = _world(archive, SQLiteAdasExperienceStore(tmp_path / "experience.sqlite"))
    _, reference = await _published(first)

    memory = AdasExperienceMemory(
        memory=_memory_service(SQLiteAdasExperienceStore(tmp_path / "experience.sqlite")),
        archive=SQLiteAgentDesignArchive(tmp_path / "adas.sqlite"),
        authority=first.authority,
    )
    recall = memory.recall(_IDENTITY, _query())
    assert [item.reference for item in recall.experiences] == [reference]

    # Memory alone is not evidence: without the ADAS lineage nothing is trusted.
    orphaned = AdasExperienceMemory(
        memory=_memory_service(SQLiteAdasExperienceStore(tmp_path / "experience.sqlite")),
        archive=SQLiteAgentDesignArchive(tmp_path / "empty.sqlite"),
        authority=first.authority,
    )
    assert _reasons(orphaned.recall(_IDENTITY, _query())) == ["uncorroborated_evidence"]


@pytest.mark.asyncio
async def test_w2_budget_skips_a_counterexample_configuration() -> None:
    world = _world()
    await _published(world, baseline_merge=MergeStrategy.CONCAT)
    objective = w2_objective(InMemoryProfileVersionStore(), merge="concat")

    def changes(memory: AdasExperienceMemory) -> list[tuple[str, object]]:
        drafts = propose_w2_with_experience(
            memory=memory,
            identity=_IDENTITY,
            objective=objective,
            search_run_id="run-w2",
            context=w2_context(objective),
            baseline_merge_strategy=MergeStrategy.CONCAT,
            baseline_max_parallel_nodes=None,
            reference_time=datetime.now(UTC) + timedelta(seconds=1),
        )
        return [(d.configuration_delta.admitted_field, d.configuration_delta.replacement_value) for d in drafts]

    assert changes(_world().memory)[0] == ("merge_strategy", "last_wins")
    assert changes(world.memory) == [("max_parallel_nodes", 1), ("max_parallel_nodes", 2)]
