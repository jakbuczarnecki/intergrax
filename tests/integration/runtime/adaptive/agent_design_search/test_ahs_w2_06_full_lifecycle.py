# © Artur Czarnecki. All rights reserved.

"""AHS-W2-06: one production-mode controller call runs the whole adaptive lifecycle.

Arms run on the production-registered Execution port (real NexusLoop, unmodified production guard),
amounts are settled by the Execution-owned accounting and every store is durable. The only test double
is the model adapter underneath the plan agents; it reacts to the request it receives and to whether
the two independent nodes really overlapped, never to the arm or to the search.
"""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from intergrax.contracts.agent_run import RequestIdentity
from intergrax.contracts.evaluation_contracts import EvalDataset, EvalScenario
from intergrax.llm.messages import ChatMessage
from intergrax.llm_adapters._shared.adapter_response_builders import build_adapter_response
from intergrax.llm_adapters.base.base_llm_adapter import BaseLLMAdapter
from intergrax.llm_adapters.base.usage_log import LLMAdapterUsageLog
from intergrax.llm_adapters.contracts.adapter_response import LLMAdapterResponse
from intergrax.memory.contracts.experience_consent import ExperienceEnvironment
from intergrax.memory.contracts.trusted_experience import ExperiencePermission, ExperienceScope
from intergrax.memory.experience_consent_registry import InMemoryExperienceConsentRegistry
from intergrax.runtime.adaptive.agent_design_search.canonical_execution_adapter import AdasProductionExecution
from intergrax.runtime.adaptive.agent_design_search.contracts import (
    SearchSelectionOutcome,
    W2AgentDesignObjective,
)
from intergrax.runtime.adaptive.agent_design_search.experiment_budget import AdasExperimentScope
from intergrax.runtime.adaptive.agent_design_search.lab_experience_composition import (
    LabPublicationConsent,
    build_lab_experience_service,
    compose_lab_experience,
    compose_lab_w2_search_controller,
)
from intergrax.runtime.adaptive.agent_design_search.multi_criteria import (
    CriterionPreference,
    SelectionCriterion,
    SelectionPolicy,
)
from intergrax.runtime.adaptive.agent_design_search.owner_accounting_adapter import OwnerAggregateAccountingAdapter
from intergrax.runtime.adaptive.agent_design_search.promotion_composition import (
    AdasPromotionStores,
    compose_lab_adas_promotion,
)
from intergrax.runtime.adaptive.agent_design_search.promotion_contracts import PromotionStage
from intergrax.runtime.adaptive.agent_design_search.promotion_evidence import load_promotable_bundle
from intergrax.runtime.adaptive.agent_design_search.search_controller import AdasSelectionSettings
from intergrax.runtime.adaptive.agent_design_search.search_envelope import AdasPriceCostBound, AdasSearchEnvelope
from intergrax.runtime.adaptive.agent_design_search.selection_report import SQLiteSelectionReportStore
from intergrax.runtime.adaptive.agent_design_search.selection_robustness import RobustnessPolicy
from intergrax.runtime.adaptive.agent_design_search.sqlite_archive import SQLiteAgentDesignArchive
from intergrax.runtime.adaptive.agent_design_search.sqlite_experience_usage_journal import (
    SQLiteExperienceUsageJournal,
)
from intergrax.runtime.adaptive.agent_design_search.stage_completeness import (
    W2_COMPLETED_STAGES,
    W2_RECORDED_STAGES,
    AdasStageIncompleteError,
    require_stage_completeness,
)
from intergrax.runtime.adaptive.agent_design_search.stage_lifecycle import AdasStage
from intergrax.runtime.adaptive.agent_design_search.stage_records import (
    AdasStageStatus,
    SQLiteAdasStageRecordStore,
)
from intergrax.runtime.adaptive.agent_design_search.static_gate import AgentStaticGate
from intergrax.runtime.adaptive.agent_design_search.w2_store import SQLiteW2Store
from intergrax.runtime.adaptive.contracts import ProfileArtifactType
from intergrax.runtime.adaptive.control_plane_governance import DirectAhiTenantScopeResolver
from intergrax.runtime.adaptive.profile_mutation_store import SQLiteAdaptiveProfileMutationStore
from intergrax.runtime.adaptive.profile_pointer_store import SQLiteProfileActivePointerStore
from intergrax.runtime.adaptive.profile_version_store import InMemoryProfileVersionStore, SQLiteProfileVersionStore
from intergrax.runtime.adaptive.signal_store import SQLiteSignalStore
from intergrax.runtime.adaptive.verification_models import VerificationContext
from intergrax.runtime.execution.budget.aggregate_accounting import ModelPrice, StaticPriceSource
from intergrax.runtime.execution.budget.owner_accounting_factory import build_owner_accounting
from intergrax.runtime.execution.root_execution_production_composition import (
    NexusRootRunnerFactory,
    build_production_root_execution_port,
)
from intergrax.runtime.governance.control_plane_mutation_authorization import (
    ControlPlaneMutationAuthorizationBoundary,
)
from intergrax.runtime.registry.agent_registry import AgentRegistry
from intergrax.runtime.task.root_execution_port import CanonicalRootExecutionPort
from scripts.qualification.ahe_w7.lab_plan import (
    COMPOSER_ROLE,
    ROLES,
    LabPlanAgent,
    PinnedLabPlanner,
)
from tests.unit.runtime.adaptive.agent_design_search.lab_eval import (
    LAB_DATASET_DIGEST,
    LAB_MARKERS,
    LAB_TASK_INPUT,
    lab_admission,
    lab_evaluator,
)
from tests.unit.runtime.adaptive.agent_design_search.root_port_seam import seam_root_execution_port
from tests.unit.runtime.adaptive.agent_design_search.test_search_controller import AdasLabBudgetLedger
from tests.unit.runtime.adaptive.agent_design_search.test_static_gate import w2_objective
from tests.unit.runtime.adaptive.agent_design_search.test_w6_promotion import (
    _Approvals,
    _Events,
    _Evidence,
    _Policy,
    _World,
)
from tests.unit.runtime.adaptive.agent_design_search.w2_settings_fixture import lab_w2_settings

pytestmark = pytest.mark.integration

_PRICE_TABLE = Path(__file__).resolve().parents[4] / "fixtures" / "ahs_xp_02" / "example_price_table.json"
_SCOPE = {"tenant_id": "tenant-a", "workspace_id": "ws-a"}
_HELD_OUT_INPUT = "held out question about merging branch results"
_HELD_OUT = EvalDataset(
    dataset_id="ds-held-out",
    version="1",
    scenarios=tuple(
        EvalScenario(
            scenario_id=f"held-out-merge-scenario-{index}",
            input_payload={"task_input": _HELD_OUT_INPUT},
            expected={"marker": marker},
        )
        for index, marker in enumerate(LAB_MARKERS)
    ),
)


def _validated_selection() -> dict[str, Any]:
    """Full production-mode robustness policy with held-out validation and repeat runs."""
    return {
        "selection": AdasSelectionSettings(
            policy=SelectionPolicy(priority=(CriterionPreference(criterion=SelectionCriterion.QUALITY),)),
            blinding_salt=b"0123456789abcdef",
            robustness=RobustnessPolicy(validation_dataset=_HELD_OUT),
        ),
        # The W3 ranking requires measured safety on every arm.
        "validation_evaluator": lab_evaluator(dataset=_HELD_OUT, safety=True),
        "validation_task_input": _HELD_OUT_INPUT,
        "repeat_runs": 1,
    }


# Input and output tokens per role: one execution is three calls, 1000 in and 500 out.
_TOKENS = {"lab_analyst": (400, 200), "lab_reviewer": (300, 150), "lab_composer": (300, 150)}
_SOLO = "[node ran alone]"
_ROUTE = ("lab-double", "lab-model-arm")


def _cost_bound() -> AdasPriceCostBound:
    """The engine admits only declared priced routes, so the bound names the double's route."""
    price = ModelPrice("test-fixture-price", 2.0, 2.0)
    return AdasPriceCostBound(StaticPriceSource({_ROUTE[1]: price}), (_ROUTE,))


class _ModelDouble(BaseLLMAdapter):
    """Deterministic model under the plan agents.

    The composer answers with the first marker only. The analyst output carries the second one, so
    ``concat`` (all node outputs) completes the answer. A working node that no sibling joined says so;
    with ``sequential_helps`` the composer then completes the answer itself, otherwise that node loses
    the second marker.
    """

    def __init__(self, *, sequential_helps: bool) -> None:
        super().__init__()
        self.provider, self.model = _ROUTE
        usage = self.usage
        assert isinstance(usage, LLMAdapterUsageLog)
        self.log = usage
        self.calls = 0
        self.inputs: list[str] = []
        self.run_ids: list[str] = []
        self._sequential_helps = sequential_helps
        self._meetings: dict[str, threading.Barrier] = {}
        self._probing: dict[str, int] = {}
        self.peak_parallel_runs = 0
        self._lock = threading.Lock()

    @property
    def context_window_tokens(self) -> int:
        return 128_000

    def generate_messages(
        self,
        messages: Sequence[ChatMessage],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        run_id: str | None = None,
    ) -> LLMAdapterResponse:
        role = next(item for item in ROLES if item.instruction == messages[0].content)
        node_input = str(messages[-1].content)
        call = self.log.begin_call(run_id=run_id)
        call.provider, call.model = _ROUTE
        with self._lock:
            self.calls += 1
        if role is COMPOSER_ROLE:
            with self._lock:
                self.run_ids.append(str(run_id))
                self.inputs.append(_HELD_OUT_INPUT if _HELD_OUT_INPUT in node_input else LAB_TASK_INPUT)
            complete = self._sequential_helps and _SOLO in node_input
            content = " ".join(LAB_MARKERS if complete else LAB_MARKERS[:1])
        else:
            content = self._working_node_output(role.agent_id, str(run_id))
        tokens_in, tokens_out = _TOKENS[role.agent_id]
        self.log.end_call(call, input_tokens=tokens_in, output_tokens=tokens_out, success=True)
        return build_adapter_response(content=content, model=self.model, provider=self.provider)

    def _working_node_output(self, agent_id: str, run_id: str) -> str:
        with self._lock:
            meeting = self._meetings.setdefault(run_id, threading.Barrier(2))
            self._probing[run_id] = self._probing.get(run_id, 0) + 1
            self.peak_parallel_runs = max(self.peak_parallel_runs, len(self._probing))
        solo = False
        try:
            meeting.wait(timeout=3.0)
        except threading.BrokenBarrierError:
            solo = True
        with self._lock:
            self._probing[run_id] -= 1
            if not self._probing[run_id]:
                del self._probing[run_id]
        notes = [agent_id]
        if agent_id == "lab_analyst" and (self._sequential_helps or not solo):
            notes.append(LAB_MARKERS[1])
        if solo:
            notes.append(_SOLO)
        return " ".join(notes)


def _agents(adapter: _ModelDouble) -> AgentRegistry:
    registry = AgentRegistry()
    for role in ROLES:
        registry.register(LabPlanAgent(role, adapter, temperature=0.0, max_output_tokens=256))
    return registry


def _production_execution(adapter: _ModelDouble) -> AdasProductionExecution:
    return AdasProductionExecution(
        build_production_root_execution_port(_agents(adapter), planner=PinnedLabPlanner()),
        agent_id=COMPOSER_ROLE.agent_id,
        user_id="user-1",
    )


def _lab_environment() -> ExperienceEnvironment:
    return ExperienceEnvironment.LAB


def _objective(profiles: InMemoryProfileVersionStore) -> W2AgentDesignObjective:
    base = w2_objective(profiles).model_dump()
    base["dataset_content_digest"] = LAB_DATASET_DIGEST
    base["aggregate_limits"].update(
        {
            # Baseline, two singles and the composite, each with a validation and a repeat run.
            "max_root_executions": 12,
            "aggregate_token_allowance": 100_000.0,
            "aggregate_monetary_allowance": 1_000.0,
            "deadline_at": datetime.now(UTC) + timedelta(hours=1),
        }
    )
    return W2AgentDesignObjective.model_validate(base)


_EVERY_STAGE = frozenset(
    stage.value
    for stage in (
        AdasStage.BASELINE_RESOLUTION,
        AdasStage.EXPERIENCE_RETRIEVAL,
        AdasStage.BASELINE_EXECUTION,
        AdasStage.CANDIDATE_PROPOSAL,
        AdasStage.CANDIDATE_VALIDATION,
        AdasStage.EXPERIMENTAL_EXECUTION,
        AdasStage.EVALUATION,
        AdasStage.COMPOSITION,
        AdasStage.COMPOSITE_REEVALUATION,
        AdasStage.SELECTION,
        AdasStage.EVIDENCE_ARCHIVAL,
    )
)


def _run_once(tmp_path: Path, adapter: _ModelDouble, *, retrieval: bool) -> tuple[Any, Any, Any, Any]:
    """One controller call over durable stores; returns result, settings, archive and objective."""
    profiles = InMemoryProfileVersionStore()
    objective = _objective(profiles)
    archive = SQLiteAgentDesignArchive(tmp_path / "archive.db")
    store = SQLiteW2Store(tmp_path / "w2.db")
    settings = lab_w2_settings(
        tmp_path,
        retrieval=retrieval,
        production_mode=True,
        **_validated_selection(),
    )
    experience_port = build_lab_experience_service(
        str(tmp_path / "experience.db"), archive=archive, environment=_lab_environment
    )
    experience_port.grant(ExperienceScope(**_SCOPE), "user-1", ExperiencePermission.READ)
    experience_port.grant(ExperienceScope(**_SCOPE), "feedback-1", ExperiencePermission.READ)
    experience_port.grant(ExperienceScope(**_SCOPE), "feedback-1", ExperiencePermission.ADMINISTER)
    experience = compose_lab_experience(
        port=experience_port,
        journal=SQLiteExperienceUsageJournal(tmp_path / "usage.db"),
        archive=archive,
        identity=RequestIdentity(tenant_id="tenant-a", user_id="user-1"),
        feedback_caller_id="feedback-1",
    )
    owner = build_owner_accounting(
        db_path=tmp_path / "accounting.db",
        price_table_path=_PRICE_TABLE,
        execution_usage_logs=[adapter.log],
    )
    controller = compose_lab_w2_search_controller(
        settings=settings,
        experience=experience,
        archive=archive,
        store=store,
        static_gate=AgentStaticGate(profiles),
        evaluator=lab_evaluator(safety=True),
        ledger=AdasLabBudgetLedger(),
        accounting=OwnerAggregateAccountingAdapter(owner),
        cost_bound=_cost_bound(),
        task_input=LAB_TASK_INPUT,
        admission_context=lab_admission(),
        production_execution=_production_execution(adapter),
    )

    return asyncio.run(controller.run(objective)), settings, archive, objective


def _assert_every_stage_ran(result: Any, settings: Any) -> None:
    records = settings.stage_records.records(search_run_id=result.search_run_id, **_SCOPE)
    completed = {item.stage for item in records if item.status is AdasStageStatus.COMPLETED}
    assert _EVERY_STAGE <= completed
    # Diagnosis is not performed by this search; it is recorded as skipped, never as done.
    assert {item.stage for item in records if item.status is AdasStageStatus.SKIPPED} == {AdasStage.DIAGNOSIS.value}
    emitted = [item.event_kind or "" for item in settings.event_bus.history]
    for stage in completed:
        assert any(kind.endswith(f"agent_design.stage.{stage}.completed") for kind in emitted), stage


def test_one_controller_call_runs_every_stage_on_the_execution_owned_port(tmp_path: Path) -> None:
    adapter = _ModelDouble(sequential_helps=True)
    result, settings, archive, objective = _run_once(tmp_path, adapter, retrieval=True)

    assert result.status == "completed"
    assert result.stop_reason == "composite_verified"
    assert result.selection_outcome is SearchSelectionOutcome.SELECT_CANDIDATE
    assert result.selected_candidate_id is not None
    # Every arm, validation and repeat run was a real execution on the port.
    assert len(adapter.inputs) == 12
    assert len(set(adapter.run_ids)) == 12
    assert adapter.calls == 12 * len(ROLES)
    # Four arms, each with two tuning runs and one run of the held-out input.
    assert sorted(adapter.inputs) == sorted([LAB_TASK_INPUT] * 8 + [_HELD_OUT_INPUT] * 4)
    assert len(set(result.execution_ids)) == 12
    assert result.resource_accounting.tokens_consumed == 12 * 1500.0
    # Candidates are probed in parallel: several root executions were inside the model at once, and the
    # search's own budget report measured the same peak of arms in flight, within the envelope.
    envelope = AdasSearchEnvelope.from_w2_limits(objective.aggregate_limits)
    report = settings.budget_store.read(
        AdasExperimentScope.from_envelope(objective.envelope),
        result.search_run_id,
        accounting=None,  # type: ignore[arg-type]  # the stored report is returned; nothing is rebuilt
        now=datetime.now(UTC),
    ).report
    assert report.peak_parallelism == envelope.parallelism == adapter.peak_parallel_runs

    _assert_every_stage_ran(result, settings)

    bundle = load_promotable_bundle(archive, candidate_id=result.selected_candidate_id, **_SCOPE)
    assert bundle.selection_outcome is SearchSelectionOutcome.SELECT_CANDIDATE
    assert SQLiteW2Store(tmp_path / "w2.db").get_search_result(result.search_run_id, **_SCOPE) == result
    reports = SQLiteSelectionReportStore(tmp_path / "reports.db")
    assert reports.get_run("tenant-a", "ws-a", result.search_run_id) is not None
    assert SQLiteAdasStageRecordStore(tmp_path / "stages.db").records(
        search_run_id=result.search_run_id, **_SCOPE
    ) == settings.stage_records.records(search_run_id=result.search_run_id, **_SCOPE)


def test_the_lifecycle_check_fails_when_a_stage_is_skipped(tmp_path: Path) -> None:
    result, settings, _, _ = _run_once(tmp_path, _ModelDouble(sequential_helps=True), retrieval=False)

    assert result.status == "completed"
    with pytest.raises(AssertionError):
        _assert_every_stage_ran(result, settings)


@pytest.fixture(scope="module")
def completed_lifecycle(tmp_path_factory: pytest.TempPathFactory) -> tuple[Any, Any]:
    result, settings, _, _ = _run_once(
        tmp_path_factory.mktemp("lifecycle"), _ModelDouble(sequential_helps=True), retrieval=True
    )
    _assert_every_stage_ran(result, settings)
    return result, settings


@pytest.mark.parametrize("skipped", sorted(_EVERY_STAGE))
def test_the_lifecycle_check_fails_for_each_required_stage(completed_lifecycle: tuple[Any, Any], skipped: str) -> None:
    result, settings = completed_lifecycle
    records = settings.stage_records.records(search_run_id=result.search_run_id, **_SCOPE)
    without = [item for item in records if item.stage != skipped]
    assert len(without) < len(records)
    reduced = SimpleNamespace(stage_records=SimpleNamespace(records=lambda **_: without), event_bus=settings.event_bus)

    with pytest.raises(AssertionError):
        _assert_every_stage_ran(result, reduced)
    if AdasStage(skipped) in (*W2_COMPLETED_STAGES, *W2_RECORDED_STAGES):
        with pytest.raises(AdasStageIncompleteError, match=skipped):
            require_stage_completeness(without, settings.protocol)


def test_a_test_owned_port_cannot_carry_the_lifecycle() -> None:
    factory = NexusRootRunnerFactory(_agents(_ModelDouble(sequential_helps=True)), planner=PinnedLabPlanner())

    for port in (seam_root_execution_port(factory), CanonicalRootExecutionPort(factory)):
        with pytest.raises(TypeError, match="minted by the Execution owner"):
            AdasProductionExecution(port, agent_id=COMPOSER_ROLE.agent_id, user_id="user-1")


def test_published_experience_reaches_a_second_search_whose_winner_is_promoted_and_rolled_back(
    tmp_path: Path,
) -> None:
    # Only the merge change helps, so the winner is one change, which is what becomes experience.
    adapter = _ModelDouble(sequential_helps=False)
    profiles = SQLiteProfileVersionStore(tmp_path / "profiles.db")
    pointers = SQLiteProfileActivePointerStore(tmp_path / "profiles.db")
    objective = _objective(profiles)  # type: ignore[arg-type]
    pointers.swap_active(
        tenant_id="tenant-a",
        task_class="merge-lab",
        artifact_type=ProfileArtifactType.ORCHESTRATION,
        new_active_version_id=objective.baseline.baseline_version_id,
        expected_active_version_id=None,
    )
    archive = SQLiteAgentDesignArchive(tmp_path / "archive.db")
    store = SQLiteW2Store(tmp_path / "w2.db")
    journal = SQLiteExperienceUsageJournal(tmp_path / "usage.db")
    scope = ExperienceScope(**_SCOPE)
    experience_port = build_lab_experience_service(
        str(tmp_path / "experience.db"), archive=archive, environment=_lab_environment
    )
    experience_port.grant_publisher(scope, "user-1")
    experience_port.grant(scope, "user-1", ExperiencePermission.READ)
    experience_port.grant(scope, "feedback-1", ExperiencePermission.READ)
    experience_port.grant(scope, "feedback-1", ExperiencePermission.ADMINISTER)
    consent = InMemoryExperienceConsentRegistry(environment=_lab_environment)
    consent.record_consent("test-explicit-consent", scope, granted_by="operator")
    experience = compose_lab_experience(
        port=experience_port,
        journal=journal,
        archive=archive,
        identity=RequestIdentity(tenant_id="tenant-a", user_id="user-1"),
        feedback_caller_id="feedback-1",
        publication_consent=LabPublicationConsent(consent_ref="test-explicit-consent", **_SCOPE),
        consent_registry=consent,
    )

    def search(name: str) -> Any:
        directory = tmp_path / name
        directory.mkdir()
        owner = build_owner_accounting(
            db_path=directory / "accounting.db",
            price_table_path=_PRICE_TABLE,
            execution_usage_logs=[adapter.log],
        )
        controller = compose_lab_w2_search_controller(
            settings=lab_w2_settings(directory, retrieval=True, production_mode=True, **_validated_selection()),
            experience=experience,
            archive=archive,
            store=store,
            static_gate=AgentStaticGate(profiles),  # type: ignore[arg-type]
            evaluator=lab_evaluator(safety=True),
            ledger=AdasLabBudgetLedger(),
            accounting=OwnerAggregateAccountingAdapter(owner),
            cost_bound=_cost_bound(),
            task_input=LAB_TASK_INPUT,
            admission_context=lab_admission(),
            production_execution=_production_execution(adapter),
        )
        return asyncio.run(controller.run(objective))

    first = search("first")
    second = search("second")

    usage = journal.for_search(search_run_id=second.search_run_id, **_SCOPE)
    assert any(item.used_experience_ids for item in usage)
    assert first.search_run_id != second.search_run_id
    assert second.selection_outcome is SearchSelectionOutcome.SELECT_CANDIDATE
    assert second.selected_candidate_id is not None

    approvals = _Approvals()
    events, evidence, policy = _Events(), _Evidence(), _Policy()
    composition = compose_lab_adas_promotion(
        stores=AdasPromotionStores(
            archive=archive,
            profile_versions=profiles,
            active_pointers=pointers,
            profile_mutations=SQLiteAdaptiveProfileMutationStore(tmp_path / "profiles.db"),
            signals=SQLiteSignalStore(tmp_path / "signals.db"),
            journal_path=tmp_path / "journal.db",
            registrations_path=tmp_path / "registrations.db",
            stage_approvals_path=Path(approvals.directory.name) / "approvals.db",
        ),
        control_plane=ControlPlaneMutationAuthorizationBoundary(evaluator=policy),
        tenant_resolver=DirectAhiTenantScopeResolver(),
        events=events,
        evidence=evidence,
        rollback_window=timedelta(hours=1),
        environment=_lab_environment,
    )
    world = _World(
        composition.bridge, profiles, pointers, approvals, events, evidence, policy, second.selected_candidate_id
    )

    world.promote(PromotionStage.SHADOW)
    world.promote(PromotionStage.CANARY)
    activation = world.promote(PromotionStage.PRODUCTION)
    assert world.active() == activation.request.target_version_id

    (verified,) = composition.resume_verifications(
        RequestIdentity(tenant_id="tenant-a", user_id="operator-a"),
        context=VerificationContext(),
        now=datetime.now(UTC),
        **_SCOPE,
    )
    assert verified.refusal is None and verified.result is not None
    assert verified.result.pending  # no signals of the activated configuration yet

    world.rollback(activation)
    assert world.active() == objective.baseline.baseline_version_id
