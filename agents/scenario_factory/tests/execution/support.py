# © Artur Czarnecki. All rights reserved.

"""REF-1 run order on a real scaffold tree.

Test doubles: approval authority, safety gates, platform execution, replay and metrics.
``SandboxRuntimeBinding`` is the test double of the runtime the Tier-3 composition root
provides; Tier-2 cannot import it.
Workspaces come from ``tempfile``: the scaffold refuses a directory inside the repository.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from intergrax.applications._shared.cost_wiring import wire_application_cost
from intergrax.applications._shared.scenario_runtime_baseline import (
    ScenarioExecutionRequest,
    ScenarioRuntimeComposition,
    ScenarioRuntimeExecutionResult,
    execute_scenario_task,
)
from intergrax.applications._shared.scenario_runtime_profiles import ScenarioRuntimeMode
from intergrax.applications.contracts.environment_profile import (
    ApplicationEnvironmentProfile,
    CostProfile,
)
from intergrax.contracts.execution_identity import TaskId, mint_run_id, mint_task_id
from intergrax.contracts.run_budget import RunBudget
from intergrax.runtime.execution.agent_runtime_io import RuntimeRequest
from intergrax.runtime.task.task_state import TaskState

from agents.scenario_factory import contracts as c
from agents.scenario_factory.blueprint import SandboxBudgets, compose_sandbox_profile
from agents.scenario_factory.engineering import SCAFFOLD_LABEL, DeterministicScaffoldAdapter
from agents.scenario_factory.execution import (
    ApprovedPackageRun,
    SandboxRunRecorder,
    SandboxScenarioRunner,
)
from agents.scenario_factory.execution.ports import ExclusiveRuns
from agents.scenario_factory.persistence import SfxArtifactStore, SfxScope
from agents.scenario_factory.testplan import CaseInput, parse_planning_request, plan_scenario_tests
from agents.scenario_factory.tests.persistence.support import Platform
from agents.scenario_factory.tests.ref1_fixtures import HUMAN, SHA, payloads
from agents.scenario_factory.tests.testplan.support import blueprint as planned_blueprint
from agents.scenario_factory.tests.testplan.support import case_input, payload, specification

SCOPE = SfxScope(tenant_id="tenant-lab", workspace_id="ws-1")
BUDGETS = SandboxBudgets(
    max_llm_calls=10,
    max_tool_calls=10,
    max_total_tokens=1000,
    max_wall_time_seconds=30,
    max_cost_minor_units=100,
    currency="EUR",
)


class Approvals:
    """Approval authority double; ``refuse`` makes ``require_valid`` raise."""

    def __init__(self) -> None:
        self.refuse = False
        self.approval: c.ScenarioApprovalRef | None = None

    def require_valid(self, approval: Any, artifact: Any, *, approval_kind: str, contributors: Any) -> None:
        if self.refuse or approval.approved_artifact_digest != artifact.canonical_digest:
            raise ValueError("no valid approval")

    def resolve_approval(self, *, tenant_id: str, workspace_id: str, approval_ref: str) -> Any:
        return self.approval


@dataclass
class Verdict:
    tenant_id: str
    package_tree_digest: str
    passed: bool = True


class Gates:
    """Safety gate double; ``override`` replaces the passing verdict (``None`` means not run)."""

    def __init__(self) -> None:
        self.override: list[Verdict | None] = []

    def verdict(self, *, tenant_id: str, workspace_id: str, scenario_id: str, package_tree_digest: str) -> Any:
        if self.override:
            return self.override[0]
        return Verdict(tenant_id, package_tree_digest)


class Requests:
    def __init__(self, tenant_id: str = "tenant-lab") -> None:
        self.tenant_id = tenant_id

    def build(self, plan: c.ScenarioTestPlan, case: c.TestCase, case_input: CaseInput | None = None) -> RuntimeRequest:
        return RuntimeRequest(
            agent_id="matcher",
            user_id="user-operator",
            session_id="s-1",
            message=case.test_id,
            task_id=mint_task_id(),
            run_id=mint_run_id(),
            tenant_id=self.tenant_id,
            workspace_id=plan.workspace_id,
        )


@dataclass
class _Metrics:
    total_tokens: int = 0
    total_tool_calls: int = 0


@dataclass
class _Run:
    final_answer: str | None = ""


class Replay:
    def __init__(self) -> None:
        self.tenants: list[str] = []

    def reconstruct(self, tenant_id: str, run_id: str) -> _Run:
        self.tenants.append(tenant_id)
        return _Run()


class Metrics:
    def compute(self, run: _Run) -> _Metrics:
        return _Metrics()


@dataclass
class _TaskResult:
    state: TaskState
    answer: str


@dataclass
class Runtime:
    """Stands in for ``execute_scenario_task``; per case message: an answer, a state or an error."""

    behaviour: dict[str, Any] = field(default_factory=dict)
    requests: list[ScenarioExecutionRequest] = field(default_factory=list)

    async def execute(self, composition: Any, request: ScenarioExecutionRequest) -> ScenarioRuntimeExecutionResult:
        self.requests.append(request)
        behaviour = self.behaviour.get(request.message, '{"outcome": "ACCEPTED"}')
        if isinstance(behaviour, BaseException):
            raise behaviour
        state = behaviour if isinstance(behaviour, TaskState) else TaskState.COMPLETED
        answer = behaviour if type(behaviour) is str else ""
        assert request.task_id is not None
        return ScenarioRuntimeExecutionResult(
            task_result=_TaskResult(state, answer),  # type: ignore[arg-type]
            task_id=request.task_id,
            run_id=mint_run_id(),
            tenant_id=request.tenant_id,
        )


@dataclass
class Composition:
    """The members of ``ScenarioRuntimeComposition`` the runner reads."""

    environment: ApplicationEnvironmentProfile
    tenant_id: str = "tenant-lab"
    runtime_mode: ScenarioRuntimeMode | None = ScenarioRuntimeMode.LAB


def environment(**cost: Any) -> ApplicationEnvironmentProfile:
    limits: dict[str, Any] = {"max_llm_calls": 10, "max_tool_calls": 10, "max_total_tokens": 1000, **cost}
    profile = ApplicationEnvironmentProfile.lab_defaults()
    profile.governance = profile.governance.model_copy(update={"cost": CostProfile(**limits)})
    return profile


@dataclass(frozen=True)
class SandboxRuntimeBinding:
    """``SandboxRuntime`` over one scenario composition."""

    composition: ScenarioRuntimeComposition

    @property
    def tenant_id(self) -> str:
        return self.composition.tenant_id

    @property
    def runtime_mode(self) -> str | None:
        mode = self.composition.runtime_mode
        return None if mode is None else mode.value

    @property
    def enforced_budget(self) -> RunBudget | None:
        return wire_application_cost(self.composition.environment).run_budget

    @property
    def aborts_on_budget(self) -> bool:
        cost = wire_application_cost(self.composition.environment)
        return cost.budget_policy is not None and cost.profile.enforcement_mode == "abort"

    async def execute(self, *, message: str, user_id: str, task_id: TaskId) -> ScenarioRuntimeExecutionResult:
        return await execute_scenario_task(
            self.composition,
            ScenarioExecutionRequest(tenant_id=self.tenant_id, message=message, user_id=user_id, task_id=task_id),
        )


class Source:
    """Test double of the trusted measurement SHA source."""

    def measurement_sha(self) -> str:
        return SHA


def run_store(workspace: Path, work_item_id: str) -> SfxArtifactStore:
    records = Platform("in_memory", workspace).open().records
    records.open_scenario(
        SfxScope(SCOPE.tenant_id, SCOPE.workspace_id),
        work_item_id=work_item_id,
        principal_id="user-operator",
        at=datetime(2026, 1, 1, tzinfo=UTC),
    )
    return records


class Inputs:
    """Test double of the released fixtures of a scenario."""

    def resolve(
        self, *, tenant_id: str, workspace_id: str, scenario_id: str, fixture_refs: Collection[str]
    ) -> Mapping[str, CaseInput]:
        return {ref: case_input(ref) for ref in fixture_refs}


@dataclass
class World:
    order: ApprovedPackageRun
    records: SfxArtifactStore
    approvals: Approvals = field(default_factory=Approvals)
    gates: Gates = field(default_factory=Gates)
    requests: Requests = field(default_factory=Requests)
    replay: Replay = field(default_factory=Replay)
    composition: Composition = field(default_factory=lambda: Composition(environment()))
    monotonic: Callable[[], float] = time.monotonic
    exclusive_runs: ExclusiveRuns | None = None

    def runner(self) -> SandboxScenarioRunner:
        return SandboxScenarioRunner(
            approvals=self.approvals,
            safety_gates=self.gates,
            requests=self.requests,
            inputs=Inputs(),
            monotonic=self.monotonic,
            exclusive_runs=self.exclusive_runs,
            replay=self.replay,  # type: ignore[arg-type]
            metrics=Metrics(),  # type: ignore[arg-type]
            recorder=SandboxRunRecorder(
                records=self.records,
                clock=lambda: datetime.now(UTC),
                source=Source(),
                recorded_by=c.PrincipalRef.model_validate(HUMAN),
            ),
        )

    async def run(self, scope: SfxScope = SCOPE) -> Any:
        binding = SandboxRuntimeBinding(self.composition)  # type: ignore[arg-type]
        return await self.runner().run(scope, self.order, binding)


def diagnostic_payload(scenario_type: str = "diagnostic") -> dict[str, Any]:
    """The REF-1 planning inputs restated as a read-only scenario: INBOUND integrations, no WRITE tool."""
    integrations = payloads()[c.BusinessScenarioSpecification]["integrations_required"]
    spec = specification(
        scenario_type=scenario_type,
        integrations_required=[{**dict(item), "direction": "INBOUND"} for item in integrations],
    )
    tools = payloads()[c.ScenarioBlueprint]["tool_allowlist"]
    blueprint = planned_blueprint(
        spec, scenario_type=scenario_type, tool_allowlist=[t for t in tools if t["side_effect"] != "WRITE"]
    )
    fields = payload(specification=spec, blueprint=blueprint)
    fields["acceptance_truth"] = {**fields["acceptance_truth"], "specification_ref": spec.artifact_ref()}
    return fields


def build_world(workspace: Path, *, diagnostic: bool = False, scenario_type: str | None = None) -> World:
    """REF-1 planned at L2, scaffolded into ``workspace``."""
    stated = scenario_type or ("diagnostic" if diagnostic else None)
    fields = payload() if stated is None else diagnostic_payload(stated)
    blueprint = c.ScenarioBlueprint.sealed(**{**dict(fields["blueprint"]), "authority_level": "L2"})
    plan = plan_scenario_tests(SCOPE, parse_planning_request({**fields, "blueprint": blueprint}))
    handoff = c.EngineeringHandoffRequest.sealed(
        **{
            **payloads()[c.EngineeringHandoffRequest],
            "mode": "DETERMINISTIC_SCAFFOLD",
            "sef_intent_draft": None,
            "blueprint_ref": blueprint.artifact_ref(),
            "blueprint_digest": blueprint.canonical_digest,
            "workspace_path": blueprint.workspace_path,
        }
    )
    approval = c.ScenarioApprovalRef.sealed(
        **{
            **payloads()[c.ScenarioApprovalRef],
            "tenant_id": blueprint.tenant_id,
            "workspace_id": blueprint.workspace_id,
            "work_item_id": blueprint.work_item_id,
            "binding_id": handoff.approval_ref,
            "approval_kind": "BLUEPRINT_APPROVAL",
            "approved_artifact_digest": blueprint.canonical_digest,
        }
    )
    approvals = Approvals()
    approvals.approval = approval
    result = DeterministicScaffoldAdapter(approvals).hand_off(
        tenant_id=blueprint.tenant_id,
        request=handoff,
        blueprint=blueprint,
        workspace_root=workspace,
    )
    assert result.output is not None
    order = ApprovedPackageRun(
        run_id="sfx-run-1",
        blueprint=blueprint,
        test_plan=plan,
        approval=approval,
        contributors=(),
        sandbox_profile=compose_sandbox_profile(blueprint, BUDGETS, authority_level="L2"),
        package=result.output,
        package_root=workspace,
        result_label=SCAFFOLD_LABEL,
    )
    records = run_store(workspace, blueprint.work_item_id)
    return World(order=order, records=records, approvals=approvals)
