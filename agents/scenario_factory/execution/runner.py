# © Artur Czarnecki. All rights reserved.

"""L2 runner adapter over the platform runners (SFS-W2-06).

Every test case runs once through ``SandboxRuntime``, that is ``execute_scenario_task``; ``EvalRunner`` orchestrates the
case, the platform conformance check and proof runner check the package. There is no
execution loop, retry or tool dispatch of SFX. ``EvalResult.success`` is not read: judging
the business outcome belongs to SFS-W2-07.

The approved ``max_wall_time_seconds`` limits the scenario's work. A runtime that must first be
started (``PreparingSandboxRuntime``) has ``PREPARATION_LIMIT_SECONDS`` for that, and passing it
is ``BLOCKED`` / ``ENVIRONMENT``. The recorded case runtime covers the work only.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable, Mapping
from contextlib import AsyncExitStack
from dataclasses import dataclass
from typing import cast

from intergrax.agents.acp_budget_enforcement_bridge import AcpBudgetExceededError
from intergrax.eval.eval_case import EvalCase
from intergrax.eval.eval_runner import EvalRunner
from intergrax.runtime.execution.agent_runtime_io import RuntimeAnswer, RuntimeRequest
from intergrax.runtime.replay.metrics import ExecutionMetricsEngine
from intergrax.runtime.replay.models import ReconstructedRun
from intergrax.runtime.replay.replay_engine import ReplayEngine
from intergrax.runtime.task.task_state import TaskState

from agents.scenario_factory.canonical import canonical_json_bytes, parse_json_strict
from agents.scenario_factory.contracts import ScenarioTestPlan
from agents.scenario_factory.discovery.errors import Scope, ScopeMismatchError
from agents.scenario_factory.intake import IntakeRefusalCode, IntakeRefused
from agents.scenario_factory.persistence import SfxScope
from agents.scenario_factory.testplan import (
    CaseInput,
    CaseInputRef,
    CaseInputSource,
    RuntimeRequestFactory,
    to_eval_cases,
)

from .admission import ApprovedPackageRun, PackageProof, admit, application_root, require_unchanged_tree
from .bytecode import no_bytecode
from .errors import PackageRefused, TenantScopeRefused
from .models import BlockedReason, CaseObservation, CaseStatus, CodeVerdict, SandboxRunResult
from .ports import (
    BlueprintApprovalCheck,
    PreparingSandboxRuntime,
    RuntimeExecution,
    SafetyGateSource,
    SandboxRuntime,
)
from .recorded import SandboxRunRecorder

#: Fixed limit of starting a runtime for one case: package copy, interpreter and platform imports.
#: It is not part of the approved wall time and no scenario or caller can change it.
PREPARATION_LIMIT_SECONDS = 180


@dataclass(frozen=True, slots=True)
class _Outcome:
    """One code finding that enters the verdict."""

    verdict: CodeVerdict
    reason: BlockedReason | None = None


_PASSED = _Outcome("PASSED")
_FAILED = _Outcome("FAILED")
_ERROR = _Outcome("ERROR")
_POLICY = _Outcome("BLOCKED", "POLICY")
_ENVIRONMENT = _Outcome("BLOCKED", "ENVIRONMENT")
_PRECEDENCE = (_ERROR, _FAILED, _POLICY, _ENVIRONMENT, _PASSED)

# Every state that is not listed counts as FAILED.
_STATES: dict[TaskState, tuple[CaseStatus, _Outcome]] = {
    TaskState.COMPLETED: ("COMPLETED", _PASSED),
    TaskState.WAITING_FOR_HUMAN: ("BLOCKED", _POLICY),
    TaskState.WAITING_FOR_RESOURCES: ("BLOCKED", _ENVIRONMENT),
}


class _CanonicalRuntime:
    """``EvalRunner``'s runtime for one case: exactly the canonical scenario execution.

    ``limit`` bounds the whole case; it is moved to ``seconds`` from the start of the work.
    """

    def __init__(
        self,
        runtime: SandboxRuntime,
        *,
        limit: asyncio.Timeout,
        seconds: int,
        monotonic: Callable[[], float],
    ) -> None:
        self._runtime = runtime
        self._limit = limit
        self._seconds = seconds
        self._monotonic = monotonic
        self._began: float | None = None
        self.executed: RuntimeExecution | None = None
        #: Wall time of the scenario's work; ``None`` when no work started.
        self.work_ms: int | None = None

    async def run(self, request: RuntimeRequest) -> RuntimeAnswer:
        runtime = self._runtime
        try:
            if isinstance(runtime, PreparingSandboxRuntime):
                async with AsyncExitStack() as started:
                    async with asyncio.timeout(PREPARATION_LIMIT_SECONDS):
                        prepared = await started.enter_async_context(
                            runtime.prepare(message=request.message, user_id=request.user_id, task_id=request.task_id)
                        )
                    self._start_work()
                    try:
                        self.executed = await prepared.execute()
                    finally:
                        self._end_work()
            else:
                self._start_work()
                self.executed = await runtime.execute(
                    message=request.message, user_id=request.user_id, task_id=request.task_id
                )
        finally:
            self._end_work()
        return RuntimeAnswer(run_id=self.executed.run_id, answer=self.executed.task_result.answer)

    def _start_work(self) -> None:
        self._limit.reschedule(asyncio.get_running_loop().time() + self._seconds)
        self._began = self._monotonic()

    def _end_work(self) -> None:
        if self._began is not None:
            self.work_ms = max(0, round((self._monotonic() - self._began) * 1000))
            self._began = None


class _TenantReplay:
    """Binds the tenant: ``EvalRunner`` passes only ``run_id`` to the platform replay."""

    def __init__(self, engine: ReplayEngine, tenant_id: str) -> None:
        self._engine = engine
        self._tenant_id = tenant_id

    def reconstruct(self, run_id: str) -> ReconstructedRun:
        return self._engine.reconstruct(self._tenant_id, run_id)


def _output_json(answer: str) -> str | None:
    """A JSON object or array answer stays structured; any other answer is a JSON string."""
    if not answer:
        return None
    value: object = answer
    if answer.lstrip().startswith(("{", "[")):
        try:
            value = parse_json_strict(answer)
        except ValueError:
            value = answer
    return canonical_json_bytes(value).decode("utf-8")


def _platform_refs(executed: RuntimeExecution | None) -> tuple[str, ...]:
    if executed is None:
        return ()
    return (f"intergrax-run:{executed.run_id}", f"intergrax-task:{executed.task_id}")


def _not_run(case_id: str) -> CaseObservation:
    return CaseObservation(case_id=case_id, status="NOT_RUN", output_json=None, evidence_refs=())


def _fed_cases(plan: ScenarioTestPlan) -> dict[str, str]:
    """``test_id`` to ``fixture_ref`` of the cases that run; ``PERFORMANCE`` cases are not executed."""
    return {
        test.test_id: test.fixture_ref
        for test in plan.test_cases
        if test.fixture_ref is not None and test.kind != "PERFORMANCE"
    }


class SandboxScenarioRunner:
    """Runs an approved scenario package at autonomy level L2 and records what the code did."""

    def __init__(
        self,
        *,
        approvals: BlueprintApprovalCheck,
        safety_gates: SafetyGateSource,
        requests: RuntimeRequestFactory,
        replay: ReplayEngine,
        metrics: ExecutionMetricsEngine,
        recorder: SandboxRunRecorder,
        monotonic: Callable[[], float] = time.monotonic,
        inputs: CaseInputSource | None = None,
    ) -> None:
        self._inputs = inputs
        self._approvals = approvals
        self._safety_gates = safety_gates
        self._requests = requests
        self._replay = replay
        self._metrics = metrics
        self._recorder = recorder
        self._monotonic = monotonic

    async def run(
        self,
        scope: Scope,
        order: ApprovedPackageRun,
        runtime: SandboxRuntime,
    ) -> SandboxRunResult:
        """Admit the order (``ExecutionRefused`` otherwise), run its test plan once and record the run."""
        admit(scope, order, runtime, approvals=self._approvals, safety_gates=self._safety_gates)
        plan = order.test_plan
        # Before anything starts: an input that cannot be resolved refuses the whole run.
        inputs = self._resolve_inputs(plan)
        received = {test_id: inputs[ref].ref for test_id, ref in _fed_cases(plan).items()}
        try:
            cases = {case.case_id: case for case in to_eval_cases(plan, self._requests, inputs)}
        except ScopeMismatchError as exc:
            raise TenantScopeRefused("sfx.execution.case_tenant", str(exc)) from exc
        records_scope = SfxScope(scope.tenant_id, scope.workspace_id)
        work_item_id = order.blueprint.work_item_id
        start = self._recorder.start(
            records_scope, scenario_id=plan.scenario_id, run_id=order.run_id, work_item_id=work_item_id
        )

        observations: dict[str, CaseObservation] = {test.test_id: _not_run(test.test_id) for test in plan.test_cases}
        outcomes = [_PASSED]
        evidence: list[str] = []
        case_runtimes_ms: list[int] = []
        with no_bytecode():
            conformance = self._check_conformance(order)
            outcomes.append(conformance)
            if conformance is _PASSED:
                for case_id, case in cases.items():
                    observations[case_id], outcome, work_ms = await self._run_case(
                        order, runtime, case, received.get(case_id)
                    )
                    if work_ms is not None:
                        case_runtimes_ms.append(work_ms)
                    outcomes.append(outcome)
                if order.proof is not None:
                    outcome, reference = await self._run_proof(order.proof)
                    outcomes.append(outcome)
                    evidence.extend(reference)
        if any(item.status == "NOT_RUN" for item in observations.values()):
            # PERFORMANCE cases are measured, not matched, and no platform runner measures them.
            outcomes.append(_ENVIRONMENT)
        require_unchanged_tree(order)

        final = min(outcomes, key=_PRECEDENCE.index)
        result = SandboxRunResult.sealed(
            run_id=order.run_id,
            tenant_id=plan.tenant_id,
            workspace_id=plan.workspace_id,
            scenario_id=plan.scenario_id,
            blueprint_digest=order.blueprint.canonical_digest,
            test_plan_ref=plan.artifact_ref(),
            test_plan_digest=plan.canonical_digest,
            package_tree_digest=order.package.generated_tree_digest,
            sandbox_profile_digest=order.sandbox_profile.digest,
            result_label=order.result_label,
            code_verdict=final.verdict,
            blocked_reason=final.reason,
            observations=tuple(observations.values()),
            evidence_refs=tuple(evidence),
        )
        self._recorder.record(
            records_scope, start, result, work_item_id=work_item_id, case_runtimes_ms=tuple(case_runtimes_ms)
        )
        return result

    def _resolve_inputs(self, plan: ScenarioTestPlan) -> Mapping[str, CaseInput]:
        refs = set(_fed_cases(plan).values())
        if not refs:
            return {}
        if self._inputs is None:
            raise IntakeRefused(IntakeRefusalCode.NOT_RELEASED, "no source of released fixtures is composed")
        found = self._inputs.resolve(
            tenant_id=plan.tenant_id,
            workspace_id=plan.workspace_id,
            scenario_id=plan.scenario_id,
            fixture_refs=refs,
        )
        if set(found) != refs or any(item.ref.fixture_ref != ref for ref, item in found.items()):
            raise IntakeRefused(IntakeRefusalCode.NOT_RELEASED, "not every fixture of the plan was resolved")
        return found

    @staticmethod
    def _check_conformance(order: ApprovedPackageRun) -> _Outcome:
        """A package that does not use the canonical runtime is not executed."""
        try:
            from scripts.proof.scenario_architecture_conformance import (
                ScenarioArchitectureConformanceError,
                assert_scenario_application_architecture,
            )
        except ImportError:
            return _ENVIRONMENT
        try:
            report = assert_scenario_application_architecture(
                repo_root=order.package_root,
                scenario_slug=order.blueprint.scenario_slug,
                package_root=application_root(order),
                skip_lifecycle_check=True,
            )
        except ScenarioArchitectureConformanceError:
            return _FAILED
        if report.skipped:
            raise PackageRefused("sfx.execution.conformance_skipped", f"conformance skipped: {report.skip_reason}")
        return _PASSED

    async def _run_case(
        self,
        order: ApprovedPackageRun,
        sandbox: SandboxRuntime,
        case: EvalCase,
        received: CaseInputRef | None,
    ) -> tuple[CaseObservation, _Outcome, int | None]:
        seconds = order.sandbox_profile.budgets.max_wall_time_seconds
        preparation = PREPARATION_LIMIT_SECONDS if isinstance(sandbox, PreparingSandboxRuntime) else 0
        limit = asyncio.timeout(preparation + seconds)
        runtime = _CanonicalRuntime(sandbox, limit=limit, seconds=seconds, monotonic=self._monotonic)
        runner = EvalRunner(
            runtime,
            replay_engine=cast(ReplayEngine, _TenantReplay(self._replay, sandbox.tenant_id)),
            metrics_engine=self._metrics,
        )
        output: str | None = None
        status: CaseStatus = "FAILED"
        try:
            async with limit:
                evaluated = await runner.run_case(case)
            executed = runtime.executed
            if executed is None or evaluated.error is not None:
                outcome = _ERROR
            else:
                status, outcome = _STATES.get(executed.task_result.state, ("FAILED", _FAILED))
                if status == "COMPLETED":
                    output = _output_json(executed.task_result.answer)
        except TimeoutError:
            status, outcome = ("BLOCKED", _POLICY) if limit.expired() else ("BLOCKED", _ENVIRONMENT)
        except (AcpBudgetExceededError, PermissionError):
            status, outcome = "BLOCKED", _POLICY
        except OSError:
            status, outcome = "BLOCKED", _ENVIRONMENT
        except Exception:  # noqa: BLE001 - any platform failure is recorded as ERROR, never as a pass
            status, outcome = "FAILED", _ERROR
        observation = CaseObservation(
            case_id=case.case_id,
            status=status,
            output_json=output,
            evidence_refs=_platform_refs(runtime.executed),
            # Work that never started received nothing.
            inputs=() if received is None or runtime.work_ms is None else (received,),
        )
        return observation, outcome, runtime.work_ms

    @staticmethod
    async def _run_proof(proof: PackageProof) -> tuple[_Outcome, tuple[str, ...]]:
        """The platform proof suite for one proof id, quick profile, no external mutation."""
        try:
            from scripts.proof.intergrax_proof_contracts import ProofProfile, ProofStatus
            from scripts.proof.intergrax_proof_runner import RunnerConfig, run_suite
        except ImportError:
            return _ENVIRONMENT, ()
        config = RunnerConfig(
            profile=ProofProfile.QUICK,
            repo_root=proof.repo_root,
            allow_external_mutating=False,
            proof_id=proof.proof_id,
        )
        try:
            receipt, _ = await asyncio.to_thread(run_suite, config)
        except Exception:  # noqa: BLE001 - an unrunnable proof is ERROR, never a pass
            return _ERROR, ()
        statuses = {result.status for result in receipt.results}
        if ProofStatus.FAIL in statuses:
            outcome = _FAILED
        elif not statuses:
            outcome = _ERROR
        elif statuses != {ProofStatus.PASS}:
            outcome = _ENVIRONMENT
        else:
            outcome = _PASSED
        return outcome, (f"intergrax-proof-suite:{receipt.suite_run_id}",)
