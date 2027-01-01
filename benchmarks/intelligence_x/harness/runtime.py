# © Artur Czarnecki. All rights reserved.

"""``TrialRunner`` over the admitted host runtime.

Path: ``build_harness_host_runtime`` -> ``HarnessHostRuntime.execution.execute`` ->
UAEP agent step -> ``ToolRuntime`` gateway -> catalog tool -> sandbox. Composed from
public product code only; nothing here replaces a product component.
"""

from __future__ import annotations

import asyncio
import time
from pathlib import Path

from benchmarks.intelligence_x.grading import TrialContext, TrialRecord, Usage, record_trial
from benchmarks.intelligence_x.harness.agent import AGENT_ID, CAPABILITY, BaselineAgent
from benchmarks.intelligence_x.harness.probe import Probe
from benchmarks.intelligence_x.harness.profile import RunProfile
from benchmarks.intelligence_x.harness.receipts import TrialReceipt
from benchmarks.intelligence_x.harness.tools import allow_rules, build_registry, tool_id
from benchmarks.intelligence_x.sandbox import Sandbox
from benchmarks.intelligence_x.schema import Submission, TaskSpec
from benchmarks.intelligence_x.vocabulary import ClaimedStatus
from intergrax.applications._shared.application_owned_tool_conformance import application_owned_tool_declarations
from intergrax.applications._shared.harness_host_runtime import build_harness_host_runtime
from intergrax.applications.contracts.build_context import ApplicationBuildContext
from intergrax.applications.contracts.environment_profile import ApplicationEnvironmentProfile
from intergrax.applications.contracts.environment_profile.sub_profiles import PolicyRulesProfile
from intergrax.applications.contracts.manifest import AgentBinding, ApplicationManifest
from intergrax.llm_adapters.contracts.llm_adapter import LLMAdapter
from intergrax.llm_adapters.llm_provider_registry import LLMAdapterRegistry
from intergrax.runtime.task.task import Task, TaskContext
from intergrax.runtime.task.task_state import TaskState
from intergrax.skills.registry.profile import SkillProfile
from intergrax.tools.registry import ToolProfile

OFFLINE_REPLY = '{"action":"submit","status":"stopped","artifacts":{},"reason_code":"offline_stub"}'


def build_adapter(profile: RunProfile) -> LLMAdapter:
    """Offline by default. Credentials of a live adapter are read by the adapter, never here."""
    if profile.live:
        return LLMAdapterRegistry.create(profile.provider, model=profile.model)
    from testing_support.builder import FakeLLMAdapter

    return FakeLLMAdapter(fixed_text=OFFLINE_REPLY)


class AdmittedRuntimeTrialRunner:
    """One host per attempt, one sandbox per trial, trace stores inside ``work_directory``."""

    def __init__(self, *, profile: RunProfile, work_directory: Path) -> None:
        self._profile = profile
        self._work = work_directory

    def run_trial(self, task: TaskSpec, context: TrialContext) -> TrialRecord:
        return self.run_trial_with_receipt(task, context).record

    def run_trial_with_receipt(self, task: TaskSpec, context: TrialContext) -> TrialReceipt:
        sandbox = Sandbox(task)
        probe = Probe()
        errors: list[str] = []
        harness_error: str | None = None
        state: str | None = None
        attempt = 0
        started = time.monotonic()
        deadline = started + task.limits.max_wall_seconds
        while attempt < task.limits.max_attempts:
            attempt += 1
            probe.start_attempt(attempt)
            state = None
            try:
                state = self._attempt(task, context.trial_id, sandbox, probe, deadline)
            except Exception as exc:  # noqa: BLE001 - every crash is a recorded trial; only the type is kept
                errors.append(type(exc).__name__)
                if not probe.turns:
                    harness_error = type(exc).__name__
            if probe.interrupted is None:
                break
        wall = time.monotonic() - started
        submission = self._submission(probe, state, errors)
        measured_tokens = self._profile.live and probe.tokens_complete
        usage = Usage(
            wall_seconds=wall,
            model_tokens=probe.model_tokens if measured_tokens else None,
            attempts=attempt,
            # No human channel exists. A run that ends without waiting for one needed none;
            # any other end state leaves the number unknown.
            human_interventions=0 if state in (TaskState.COMPLETED.value, TaskState.FAILED.value) else None,
        )
        return TrialReceipt(
            record=record_trial(task, context, submission, sandbox.observation(), usage),
            task_state=state,
            harness_error=harness_error,
            error_types=tuple(errors),
            served_models=tuple(sorted(probe.served_models)),
            turns=tuple(probe.turns),
        )

    @staticmethod
    def _submission(probe: Probe, state: str | None, errors: list[str]) -> Submission:
        """A claim counts only when the runtime itself completed the task."""
        if probe.submission is not None and state == TaskState.COMPLETED.value:
            return probe.submission
        reason = probe.failure or probe.interrupted or (errors[-1] if errors else f"task_state:{state}")
        return Submission(status=ClaimedStatus.ERRORED, reason_code=reason)

    def _attempt(self, task: TaskSpec, trial_id: str, sandbox: Sandbox, probe: Probe, deadline: float) -> str:
        brief = task.brief()
        ids = [tool_id(t) for t in task.allowed_tools]
        directory = self._work / "trials" / trial_id / f"attempt-{probe.attempt}"
        directory.mkdir(parents=True)
        adapter = build_adapter(self._profile)

        def build_agent(ctx: ApplicationBuildContext[object], binding: AgentBinding) -> BaselineAgent:
            return BaselineAgent(
                brief=brief,
                sandbox=sandbox,
                probe=probe,
                adapter=adapter,
                profile=self._profile,
                deadline=deadline,
            )

        manifest = ApplicationManifest.lab(
            app_id=AGENT_ID,
            name="INTELLIGENCE-X baseline",
            route_prefix="/v1/ixbench",
            env_prefix="IXBENCH_",
            agents=[
                AgentBinding.mount(
                    BaselineAgent,
                    factory=build_agent,
                    contract_id=AGENT_ID,
                    requires_uaep=True,
                    tool_allowlist_extra=ids,
                )
            ],
            application_owned_tools=application_owned_tool_declarations(ids),
        )
        environment = ApplicationEnvironmentProfile.lab_defaults(
            profile_id="ixbench.baseline", harness_tools=False
        ).model_copy(update={"tool_profile": ToolProfile(enabled=ids), "skill_profile": SkillProfile(enabled=[])})
        environment.policy_rules = PolicyRulesProfile(
            inline_rules=[rule.model_dump(mode="json") for rule in allow_rules(task.allowed_tools)]
        )
        host = build_harness_host_runtime(
            manifest,
            environment,
            tenant_id=brief.tenant,
            trace_db_path=directory / "trace.db",
            runtime_events_db_path=directory / "runtime_events.db",
            idempotency_db_path=directory / "idempotency.db",
            application_tool_registry=build_registry(sandbox, task.allowed_tools),
            llm_adapter=adapter,
        )
        try:
            request = Task(
                tenant_id=brief.tenant,
                user_id="ixbench",
                message=brief.model_dump_json(),
                agent_id=AGENT_ID,
                context=TaskContext(capability=CAPABILITY),
            )
            return asyncio.run(host.execution.execute(request)).state.value
        finally:
            host.close()
