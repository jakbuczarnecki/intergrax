# © Artur Czarnecki. All rights reserved.

"""``sfx.read_steps``: how far each of the eleven steps is, why, and what is needed to go on.

One rule for every door. It reads records their owners wrote and the lifecycle stream, stores
nothing and decides nothing: a gate is still checked by the operation behind it. A status the
records do not give is ``None``, never a guess.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Final, Literal

from ..contracts import (
    ArrayOf,
    BusinessProblemStatement,
    BusinessScenarioSpecification,
    CapabilityResolutionReport,
    DiscoveryRecord,
    EngineeringHandoffRequest,
    EngineeringJobRecord,
    Identifier,
    IntegrationSetupPlan,
    LifecycleState,
    ScenarioBlueprint,
    ScenarioRunReport,
    ScenarioValueReport,
    SfxContractModel,
)
from ..contracts.base import ArtifactVersionRef, SfxArtifactRecord, Timestamp
from ..discovery.interview import next_question
from ..evaluation.contracts import ScenarioEvaluationReport
from ..execution.recorded import SandboxRunRecord
from ..persistence import LifecycleStore, SfxArtifactStore, SfxNotFound, SfxScope, sfx_artifact_id
from ..persistence.scope import ENGINEERING_JOB_KIND, RUN_REPORT_KIND, VALUE_REPORT_KIND
from ..reporting.run_records import run_record_ref
from ..safety.recorded import SafetyReportRecord, safety_report_artifact_id
from ..specification.validation_record import SpecificationValidationRecord, validation_history
from ..specification.validator import (
    DIGEST_MISMATCH,
    GOAL_WITHOUT_TRUTH,
    INVALID_VALUE,
    NO_GOAL,
    REFERENCE_MISMATCH,
    SCHEMA_CODES,
    TRUTH_NOT_MEASURABLE,
)
from . import commands as c
from .approval_reads import BlueprintDecision, blueprint_decision
from .catalog import SFX_API_VERSION
from .history_reads import UnfinishedRunSummary, current_records, unfinished_runs
from .layer import SfxResult
from .policy import SfxRequestContext
from .ports import SfxPorts
from .product import (
    BLUEPRINT_KIND,
    DISCOVERY_KIND,
    INTEGRATION_PLAN_KIND,
    PROBLEM_KIND,
    RESOLUTION_KIND,
    SPECIFICATION_KIND,
)
from .reads import records_of
from .rule_checks import evaluation_reports, failed_cases, recorded_runs
from .support import Operation, command_operation, scope_of, view_result

StepId = Literal[
    "describe",
    "discover",
    "understand",
    "design",
    "configure",
    "approve",
    "build",
    "test",
    "run",
    "present",
    "improve",
]
StepStatus = Literal["not_started", "in_progress", "done", "blocked", "invalidated"]


class ReadStepsCommand(c.Command):
    """Without a scenario the answer holds the texts only."""

    scenario_id: Identifier | None = None


class StepIssue(SfxContractModel):
    """One thing to correct; ``code`` and ``pointer`` are technical details."""

    message: str
    code: str | None = None
    pointer: str | None = None


class StepEvidence(SfxContractModel):
    """A record behind the status: ``artifact_ref`` for ``sfx.read_version``, else ``sfx.read_evidence``."""

    name: str
    artifact_ref: ArtifactVersionRef | None = None
    evidence_ref: Identifier | None = None


class StepView(SfxContractModel):
    step_id: StepId
    title: str
    purpose: str
    #: What a person has to do or have to go on from this step.
    needed: str
    #: ``None``: no scenario was named, or the records do not say.
    status: StepStatus | None
    #: Why the status is what it is; for a blocked or invalidated step also what to do.
    reason: str | None
    #: Since when the work of the step goes on, for work that runs by itself.
    since: Timestamp | None
    issues: ArrayOf[StepIssue]
    evidence: ArrayOf[StepEvidence]
    #: The current record of the step.
    record_ref: ArtifactVersionRef | None


class StepListView(SfxContractModel):
    api_version: str
    scenario_id: Identifier | None
    lifecycle_state: LifecycleState | None
    steps: ArrayOf[StepView]


@dataclass(frozen=True)
class StepText:
    title: str
    purpose: str
    needed: str


STEP_TEXTS: Final[dict[StepId, StepText]] = {
    "describe": StepText(
        "Describe",
        "Say in your own words what the business problem is. Everything later is measured against it.",
        "A stored description of the problem.",
    ),
    "discover": StepText(
        "Discover",
        "Answer the questions about goals, data, systems, people and limits that the description leaves open.",
        "Every question answered or skipped, and the interview finished. "
        "What you skip stays visible as an open question or an assumption.",
    ),
    "understand": StepText(
        "Understand",
        "Check what was understood: rules, decisions, inputs, outputs and how success is measured.",
        "A stored specification without open validation issues.",
    ),
    "design": StepText(
        "Design",
        "See the proposed solution: which parts of the platform it uses, what is new and where a person decides.",
        "A stored blueprint made from the current specification.",
    ),
    "configure": StepText(
        "Configure",
        "Choose how each system is connected in the sandbox. Secrets are named, never shown.",
        "A stored connection plan made for the current blueprint.",
    ),
    "approve": StepText(
        "Approve",
        "A person who did not write the design decides whether this exact version may be built and run in the sandbox.",
        "An approval of the current blueprint version. An approval of an earlier version does not count.",
    ),
    "build": StepText(
        "Build",
        "The approved blueprint is turned into a package. A built package is not a certified scenario.",
        "A finished build of the approved blueprint version.",
    ),
    "test": StepText(
        "Test",
        "The package is checked for safety, run on test data in the sandbox and measured against the success criteria.",
        "A passed safety check, a passed test run and an evaluation that meets the success criteria.",
    ),
    "run": StepText(
        "Run",
        "Read what the package did in a sandbox run: results, exceptions, time and cost.",
        "A stored report of a run of the current version.",
    ),
    "present": StepText(
        "Present",
        "Show the business value. Every figure comes from a run or is marked as an assumption.",
        "A stored value estimate made from runs of the current version.",
    ),
    "improve": StepText(
        "Improve",
        "Change the design after a test and compare the new version with the earlier one.",
        "A tested version to start from. A new version needs its own approval, build and test.",
    ),
}
STEP_IDS: Final[tuple[StepId, ...]] = tuple(STEP_TEXTS)

_ISSUE_TEXTS: Final[dict[str, str]] = {
    SCHEMA_CODES["missing"]: "A required part of the specification is missing.",
    SCHEMA_CODES["extra_forbidden"]: "The specification holds a part that does not belong there.",
    INVALID_VALUE: "A value in the specification is not allowed there.",
    DIGEST_MISMATCH: "The specification was changed after it was put together.",
    NO_GOAL: "No measurable goal is stated.",
    GOAL_WITHOUT_TRUTH: "A goal does not say how you will know that it is met.",
    TRUTH_NOT_MEASURABLE: "The way to know that a goal is met cannot be measured.",
    REFERENCE_MISMATCH: "The specification was made from another version of the interview.",
}
_CASE_TEXTS: Final[dict[str, str]] = {
    "FAIL": "did not meet its expected result",
    "FAILED": "stopped with an error",
    "BLOCKED": "was not allowed to run",
    "NOT_RUN": "was not run",
    "INSUFFICIENT_EVIDENCE": "left too little evidence to judge it",
    "BLOCKED_POLICY": "was stopped by a policy",
    "BLOCKED_ENVIRONMENT": "was stopped by the test environment",
}
_AFTER_TEST: Final[frozenset[LifecycleState]] = frozenset(
    {"SANDBOX_TESTED", "SANDBOX_CERTIFIED", "ADMISSION_DOSSIER_READY"}
)


@dataclass(frozen=True)
class StepFacts:
    """What the records of one scenario say; the rule below reads nothing else."""

    state: LifecycleState | None = None
    problem: BusinessProblemStatement | None = None
    discovery: DiscoveryRecord | None = None
    #: The interview still has a question to ask.
    question_open: bool = False
    specification: BusinessScenarioSpecification | None = None
    #: The answers changed after the specification was made from them.
    answers_changed: bool = False
    #: The last attempt to store a specification, when it was refused.
    refused: SpecificationValidationRecord | None = None
    resolution: CapabilityResolutionReport | None = None
    blueprint: ScenarioBlueprint | None = None
    plan: IntegrationSetupPlan | None = None
    #: ``None``: this host cannot read the decisions.
    decision: BlueprintDecision | None = None
    #: Oldest first, with the blueprint the build was ordered for (``None``: the order is not stored).
    jobs: tuple[tuple[ArtifactVersionRef | None, EngineeringJobRecord], ...] = ()
    #: Of the current build.
    safety: SafetyReportRecord | None = None
    #: Newest first.
    runs: tuple[SandboxRunRecord, ...] = ()
    evaluations: tuple[ScenarioEvaluationReport, ...] = ()
    #: ``None``: this host cannot say which runs are in progress.
    unfinished: tuple[UnfinishedRunSummary, ...] | None = None
    run_reports: tuple[ScenarioRunReport, ...] = ()
    value_reports: tuple[ScenarioValueReport, ...] = ()
    #: A tested version was changed into a new one.
    improved: bool = False


@dataclass(frozen=True)
class StepFinding:
    status: StepStatus | None
    reason: str
    record: SfxArtifactRecord | None = None
    issues: tuple[StepIssue, ...] = ()
    evidence: tuple[StepEvidence, ...] = ()
    since: Timestamp | None = None


def _stored(name: str, record: SfxArtifactRecord) -> StepEvidence:
    return StepEvidence(name=name, artifact_ref=record.artifact_ref())


def _describe(facts: StepFacts) -> StepFinding:
    if facts.problem is None:
        return StepFinding("not_started", "No description is stored yet.")
    return StepFinding("done", "The description is stored.", facts.problem)


def _discover(facts: StepFacts) -> StepFinding:
    record = facts.discovery
    if record is None:
        return StepFinding("not_started", "The interview has not started.")
    issues = tuple(StepIssue(message=f"Open question: {text}") for text in record.open_questions)
    if facts.problem is not None and record.problem_statement_ref != facts.problem.artifact_ref():
        reason = "The description was changed after these answers. Check the answers against it."
        return StepFinding("invalidated", reason, record, issues)
    if facts.question_open:
        return StepFinding("in_progress", "The interview still has a question for you.", record, issues)
    if facts.state in (None, "DRAFT"):
        return StepFinding("in_progress", "No question is left. Finish the interview.", record, issues)
    return StepFinding("done", "The interview is finished.", record, issues)


def _understand(facts: StepFacts) -> StepFinding:
    issues = tuple(
        StepIssue(
            message=_ISSUE_TEXTS.get(item.code, "A part of the specification is not valid."),
            code=item.code,
            pointer=item.pointer,
        )
        for item in (() if facts.refused is None else facts.refused.findings)
    )
    if facts.refused is not None:
        kept = "" if facts.specification is None else " The version stored before it is still the current one."
        reason = f"The last specification was refused. Correct the issues below and store it again.{kept}"
        return StepFinding("blocked", reason, facts.specification, issues)
    if facts.specification is None:
        return StepFinding("not_started", "No specification is stored yet.")
    if facts.answers_changed:
        reason = "The answers were changed after this specification was made. Make a new version of it."
        return StepFinding("invalidated", reason, facts.specification)
    return StepFinding("done", "The specification is stored and valid.", facts.specification)


def _design(facts: StepFacts) -> StepFinding:
    current = None if facts.specification is None else facts.specification.artifact_ref()
    report = facts.resolution
    fresh = report is not None and report.specification_ref == current
    issues = tuple(
        StepIssue(message=f"Nothing in the platform meets the requirement {row.requirement_id}: {row.rationale}")
        for row in (report.resolutions if report is not None and fresh else ())
        if row.resolution == "UNRESOLVED"
    )
    evidence = () if report is None else (_stored("Which parts of the platform are used", report),)
    if facts.blueprint is None:
        if fresh:
            reason = "The parts of the platform are chosen. The blueprint is not stored yet."
            return StepFinding("in_progress", reason, issues=issues, evidence=evidence)
        return StepFinding("not_started", "No blueprint is stored yet.")
    if facts.blueprint.specification_ref != current:
        reason = "The specification was changed after this blueprint was made. Make a new version of the blueprint."
        return StepFinding("invalidated", reason, facts.blueprint, issues, evidence)
    return StepFinding("done", "The blueprint fits the current specification.", facts.blueprint, issues, evidence)


def _configure(facts: StepFacts) -> StepFinding:
    if facts.plan is None:
        return StepFinding("not_started", "No connection plan is stored yet.")
    if facts.blueprint is None or facts.plan.blueprint_ref != facts.blueprint.artifact_ref():
        reason = "The blueprint was changed after this connection plan was made. Store a plan for the current version."
        return StepFinding("invalidated", reason, facts.plan)
    return StepFinding("done", "The connection plan is made for the current blueprint.", facts.plan)


def _approve(facts: StepFacts) -> StepFinding:
    if facts.blueprint is None:
        return StepFinding("not_started", "There is no blueprint to decide on yet.")
    evidence = (_stored("The blueprint version to decide on", facts.blueprint),)
    if facts.decision is None:
        return StepFinding(None, "This host cannot read the decisions.", facts.blueprint, evidence=evidence)
    match facts.decision:
        case "APPROVED":
            status, reason = "done", "A person approved the current blueprint version."
        case "REJECTED":
            status, reason = (
                "blocked",
                "A person rejected the current blueprint version. Read the reason and make a new version.",
            )
        case "UNCONFIRMED":
            status, reason = (
                "blocked",
                "An approval is stored, but the decision record does not confirm it. Decide it again.",
            )
        case "EARLIER_VERSION":
            status, reason = (
                "invalidated",
                "The approval is of an earlier version and does not carry over. The current version needs its own.",
            )
        case "PENDING":
            status, reason = "in_progress", "The current blueprint version waits for the decision of a person."
    return StepFinding(status, reason, facts.blueprint, evidence=evidence)


def _build(facts: StepFacts) -> StepFinding:
    if not facts.jobs:
        return StepFinding("not_started", "No build has been started.")
    if any(blueprint is None for blueprint, _ in facts.jobs):
        return StepFinding(None, "The order of a build is not stored, so its blueprint version is not known.")
    current = None if facts.blueprint is None else facts.blueprint.artifact_ref()
    of_current = [job for blueprint, job in facts.jobs if blueprint == current]
    if not of_current:
        reason = "The package was built from an earlier blueprint version. Approve and build the current version."
        return StepFinding("invalidated", reason, facts.jobs[-1][1])
    job = of_current[-1]
    match job.job_state:
        case "SUCCEEDED":
            return StepFinding("done", "The current blueprint version is built.", job)
        case "FAILED" | "DEAD_LETTERED":
            failure = job.failure
            issues = () if failure is None else (StepIssue(message=failure.message, code=failure.code),)
            return StepFinding("blocked", "The build failed. Read the cause and start it again.", job, issues)
        case _:
            return StepFinding("in_progress", "The build is not finished.", job)


def current_job(facts: StepFacts) -> EngineeringJobRecord | None:
    """The newest finished build of the current blueprint version."""
    current = None if facts.blueprint is None else facts.blueprint.artifact_ref()
    done = [job for blueprint, job in facts.jobs if blueprint == current and job.output is not None]
    return done[-1] if done else None


def _test(facts: StepFacts) -> StepFinding:
    job = current_job(facts)
    if job is None or job.output is None:
        if facts.runs:
            reason = "The test runs are of an earlier version. Build and test the current version."
            return StepFinding("invalidated", reason, facts.runs[0], evidence=(_run(facts.runs[0]),))
        return StepFinding("not_started", "There is no built package of the current version to test.")
    running = [item for item in facts.unfinished or () if item.state == "IN_PROGRESS"]
    if running:
        return StepFinding("in_progress", "A test run is in progress.", since=running[0].started_at)
    evidence = () if facts.safety is None else (_stored("Safety check of the package", facts.safety),)
    if facts.safety is not None and not facts.safety.report.accepted:
        reason = "The safety check refused the package, so it is not run. Correct the design and build it again."
        return StepFinding("blocked", reason, facts.safety, evidence=evidence)
    tree = job.output.generated_tree_digest
    run = next((item for item in facts.runs if item.run.package_tree_digest == tree), None)
    if run is None:
        if facts.unfinished is None:
            return StepFinding(None, "This host cannot say whether a test run is in progress.", evidence=evidence)
        if facts.unfinished:
            reason = "The last test run ended without a result. Start it again."
            return StepFinding("blocked", reason, evidence=evidence)
        if facts.safety is not None:
            reason = "The safety check passed. The test run has not been started."
            return StepFinding("in_progress", reason, facts.safety, evidence=evidence)
        if facts.runs:
            reason = "The test runs are of an earlier package. Test the current one."
            return StepFinding("invalidated", reason, facts.runs[0], evidence=(_run(facts.runs[0]),))
        return StepFinding("not_started", "The built package has not been tested.")
    evidence = (*evidence, _run(run))
    issues = tuple(
        StepIssue(message=f"Test {item.test_id} {_CASE_TEXTS.get(item.outcome, 'did not pass')}.", code=item.outcome)
        for item in failed_cases(run, facts.evaluations)
    )
    of_run = [item for item in facts.evaluations if item.run_id == run.run.run_id]
    if of_run:
        evidence = (*evidence, _stored("Evaluation against the success criteria", of_run[-1]))
        if of_run[-1].business_verdict != "PASS":
            reason = "The test run was evaluated and does not meet the success criteria. Improve the design."
            return StepFinding("blocked", reason, of_run[-1], issues, evidence)
        return StepFinding("done", "The test run meets the success criteria.", of_run[-1], issues, evidence)
    if run.run.code_verdict != "PASSED":
        return StepFinding("blocked", "The last test run did not pass.", run, issues, evidence)
    reason = "The test run passed. It is not yet evaluated against the success criteria."
    return StepFinding("in_progress", reason, run, issues, evidence)


def _run(run: SandboxRunRecord) -> StepEvidence:
    return StepEvidence(name="Record of the test run", evidence_ref=run_record_ref(run))


def _of_current(facts: StepFacts) -> list[ScenarioRunReport]:
    current = None if facts.blueprint is None else facts.blueprint.artifact_ref()
    return [report for report in facts.run_reports if report.blueprint_ref == current]


def _reported(facts: StepFacts) -> StepFinding:
    if not facts.run_reports:
        return StepFinding("not_started", "No run report is stored yet.")
    of_current = _of_current(facts)
    if not of_current:
        reason = "The run reports are of an earlier blueprint version. Run and report the current version."
        return StepFinding("invalidated", reason, facts.run_reports[-1])
    report = of_current[-1]
    match report.outcome:
        case "SUCCEEDED":
            return StepFinding("done", "The reported run of the current version succeeded.", report)
        case "PARTIAL":
            return StepFinding("blocked", "Only a part of the reported run succeeded.", report)
        case "ABORTED":
            return StepFinding("blocked", "The reported run was stopped before its end.", report)
        case "FAILED":
            return StepFinding("blocked", "The reported run failed.", report)


def _present(facts: StepFacts) -> StepFinding:
    if not facts.value_reports:
        return StepFinding("not_started", "No value estimate is stored yet.")
    current = {report.artifact_id for report in _of_current(facts)}
    report = facts.value_reports[-1]
    if not all(ref.artifact_id in current for ref in report.run_report_refs):
        reason = "The value estimate is made from runs of an earlier version. Make a new one."
        return StepFinding("invalidated", reason, report)
    return StepFinding("done", "The value estimate is made from runs of the current version.", report)


def _improve(facts: StepFacts) -> StepFinding:
    tested = facts.state in _AFTER_TEST
    if facts.improved and facts.blueprint is not None:
        if tested:
            return StepFinding("done", "The improved version is tested.", facts.blueprint)
        reason = "The improved version still needs its approval, build and test."
        return StepFinding("in_progress", reason, facts.blueprint)
    if tested:
        return StepFinding("not_started", "A tested version is there to start from.")
    return StepFinding("not_started", "There is no tested version to improve yet.")


_RULES: Final[dict[StepId, Callable[[StepFacts], StepFinding]]] = {
    "describe": _describe,
    "discover": _discover,
    "understand": _understand,
    "design": _design,
    "configure": _configure,
    "approve": _approve,
    "build": _build,
    "test": _test,
    "run": _reported,
    "present": _present,
    "improve": _improve,
}


def step_findings(facts: StepFacts) -> dict[StepId, StepFinding]:
    """The one rule: the status of each step, from the facts alone."""
    return {step_id: _RULES[step_id](facts) for step_id in STEP_IDS}


def step_facts(ports: SfxPorts, scope: SfxScope, scenario_id: str) -> StepFacts:
    records = records_of(ports)

    def _current[RecordT: SfxArtifactRecord](kind: str, record_type: type[RecordT]) -> RecordT | None:
        return records.current(scope, sfx_artifact_id(scenario_id, kind), record_type)

    events = LifecycleStore(records).history(scope, scenario_id)
    problem = _current(PROBLEM_KIND, BusinessProblemStatement)
    discovery = _current(DISCOVERY_KIND, DiscoveryRecord)
    specification = _current(SPECIFICATION_KIND, BusinessScenarioSpecification)
    blueprint = _current(BLUEPRINT_KIND, ScenarioBlueprint)
    validations = validation_history(records, scope, scenario_id)
    matched = (
        problem is not None and discovery is not None and discovery.problem_statement_ref == problem.artifact_ref()
    )
    facts = StepFacts(
        state=events[-1].to if events else None,
        problem=problem,
        discovery=discovery,
        question_open=(
            matched
            and problem is not None
            and discovery is not None
            and next_question(scope, problem, discovery) is not None
        ),
        specification=specification,
        answers_changed=_answers_changed(records, scope, specification, discovery),
        refused=validations[-1] if validations and validations[-1].result == "INVALID" else None,
        resolution=_current(RESOLUTION_KIND, CapabilityResolutionReport),
        blueprint=blueprint,
        plan=_current(INTEGRATION_PLAN_KIND, IntegrationSetupPlan),
        decision=None if blueprint is None else blueprint_decision(ports, scope, blueprint),
        jobs=_jobs(records, scope, scenario_id),
        runs=recorded_runs(records, scope, scenario_id),
        evaluations=evaluation_reports(records, scope, scenario_id),
        run_reports=_ordered(records, scope, scenario_id, RUN_REPORT_KIND, ScenarioRunReport),
        value_reports=_ordered(records, scope, scenario_id, VALUE_REPORT_KIND, ScenarioValueReport),
        improved=any(
            earlier.to == "SANDBOX_TESTED" and later.to == "BLUEPRINTED"
            for earlier, later in zip(events, events[1:], strict=False)
        ),
    )
    job = current_job(facts)
    if job is None or job.output is None:
        return facts
    job_id = job.artifact_id.rsplit(":", 1)[1]
    unfinished = unfinished_runs(ports, scope, scenario_id)
    return replace(
        facts,
        safety=records.current(
            scope, safety_report_artifact_id(scenario_id, job.output.generated_tree_digest), SafetyReportRecord
        ),
        unfinished=None if unfinished is None else tuple(item for item in unfinished if item.job_id == job_id),
    )


def _answers_changed(
    records: SfxArtifactStore,
    scope: SfxScope,
    specification: BusinessScenarioSpecification | None,
    discovery: DiscoveryRecord | None,
) -> bool:
    """Confirming a statement adds a turn and changes no answer, so the facts are compared, not the version."""
    if specification is None or discovery is None:
        return False
    ref = specification.discovery_record_ref
    if ref == discovery.artifact_ref():
        return False
    used = records.get(scope, ref.artifact_id, ref.version, DiscoveryRecord)
    return used is None or used.inferred_facts != discovery.inferred_facts


def _ordered[RecordT: SfxArtifactRecord](
    records: SfxArtifactStore, scope: SfxScope, scenario_id: str, kind: str, record_type: type[RecordT]
) -> tuple[RecordT, ...]:
    found = [record for _, record in current_records(records, scope, scenario_id, kind, record_type)]
    return tuple(sorted(found, key=lambda item: (item.created_at, item.artifact_id)))


def _jobs(
    records: SfxArtifactStore, scope: SfxScope, scenario_id: str
) -> tuple[tuple[ArtifactVersionRef | None, EngineeringJobRecord], ...]:
    found: list[tuple[ArtifactVersionRef | None, EngineeringJobRecord]] = []
    for job in _ordered(records, scope, scenario_id, ENGINEERING_JOB_KIND, EngineeringJobRecord):
        ref = job.handoff_request_ref
        order = records.get(scope, ref.artifact_id, ref.version, EngineeringHandoffRequest)
        found.append((None if order is None else order.blueprint_ref, job))
    return tuple(found)


def _view(step_id: StepId, finding: StepFinding | None) -> StepView:
    text = STEP_TEXTS[step_id]
    record = None if finding is None else finding.record
    return StepView(
        step_id=step_id,
        title=text.title,
        purpose=text.purpose,
        needed=text.needed,
        status=None if finding is None else finding.status,
        reason=None if finding is None else finding.reason,
        since=None if finding is None else finding.since,
        issues=() if finding is None else finding.issues,
        evidence=() if finding is None else finding.evidence,
        record_ref=None if record is None else record.artifact_ref(),
    )


def _read_steps(ports: SfxPorts, command: ReadStepsCommand, context: SfxRequestContext) -> SfxResult:
    scope = scope_of(context, command.workspace_id)
    findings: dict[StepId, StepFinding] = {}
    state: LifecycleState | None = None
    if command.scenario_id is not None:
        facts = step_facts(ports, scope, command.scenario_id)
        if facts.state is None and facts.problem is None:
            raise SfxNotFound("no such scenario in the caller scope")
        findings, state = step_findings(facts), facts.state
    view = StepListView(
        api_version=SFX_API_VERSION,
        scenario_id=command.scenario_id,
        lifecycle_state=state,
        steps=tuple(_view(step_id, findings.get(step_id)) for step_id in STEP_IDS),
    )
    return view_result("sfx.read_steps", "sfx.step_list_view.v1", view)


STEP_OPERATIONS: Final[tuple[Operation, ...]] = (
    command_operation("sfx.read_steps", "L0", ReadStepsCommand, _read_steps, writes=False),
)
