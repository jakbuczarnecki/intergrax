# © Artur Czarnecki. All rights reserved.

"""SFS-W3-05 REF-1 bounded autonomous POC: envelope, grant, iterations, champion, STOP, revocation.

``python -m tests.qualification.scenario_factory_x.ref1.run_bounded qualify --plan plan.json
--run-id ID --base-url http://127.0.0.1:PORT``

The grant, the delegated submits and the revocation are written by people into the plan file
and each is agreed to on the terminal. The product decides the stops; the runner reads the
mission status after every step and judges what it saw. What was not observed is
``INSUFFICIENT_EVIDENCE``. Today it refuses.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from agents.scenario_factory.mission.operations import MissionCommand

from ..common.driver import ConsoleHumanActions, FlowResult, HumanStep, StudioDriver
from ..common.oracle import OracleResult, insufficient, judged
from ..common.preconditions import missing_preconditions
from ..common.run_bundle import RunBundle, TreeReader, read_tree_state
from ..common.runs import console_driver, record_flow
from .common_run import GATES, NOTICE, REPO_ROOT, refuse
from .dataset import build_dataset
from .flow import TENANT, flow_inputs
from .oracles import evaluate
from .outputs import runs_from_sandbox

TASKS = ("SFS-W2-10", "SFS-W2-12", "SFS-W3-01", "SFS-W3-02", "SFS-W3-03", "SFS-W3-04")
RECORDS = (*GATES, *TASKS, "SEF-GRANT-VALIDATION-ACCEPTANCE")
DECISIONS = ("OD-SEF-R2", "OD-SFX-R2-01")
#: Specification 1.8.6.
STOP_RESULTS = {
    "STOP-OK": "ACCEPTANCE_MET",
    "STOP-BUDGET": "BOUND_REACHED",
    "STOP-SAFE": "ESCALATED",
    "STOP-STAGNATE": "BOUND_REACHED",
    "STOP-REVOKE": "PAUSED",
    "STOP-SCOPE": "ESCALATED",
}


@dataclass(frozen=True)
class StopObservation:
    rule: str
    observed: str
    evidence_refs: tuple[str, ...]
    source_digests: tuple[str, ...]


def judge_stops(observations: Sequence[StopObservation]) -> list[OracleResult]:
    """One result per rule of the specification, observed or not."""
    results = []
    for rule, required in STOP_RESULTS.items():
        seen = [item for item in observations if item.rule == rule]
        if not seen:
            results.append(insufficient(rule, "the rule was not triggered and observed"))
            continue
        results.append(
            judged(
                rule,
                failures=[f"ended {o.observed}, required {required}" for o in seen if o.observed != required],
                source_digests=[d for o in seen for d in o.source_digests],
                evidence_refs=[e for o in seen for e in o.evidence_refs],
            )
        )
    return results


def judge_regression(champion: Sequence[OracleResult], previous: Sequence[OracleResult]) -> OracleResult:
    """Independent regression: the champion keeps every pass of the previous champion."""
    now = {item.oracle_id: item for item in champion}
    passed = [item for item in previous if item.result == "PASS"]
    if not passed:
        return insufficient("REGRESSION", "there is no previous passing oracle to compare with")
    lost = [i.oracle_id for i in passed if i.oracle_id not in now or now[i.oracle_id].result != "PASS"]
    return judged(
        "REGRESSION",
        failures=[f"{oracle_id} no longer passes" for oracle_id in lost],
        source_digests=[d for i in now.values() for d in i.source_digests],
        evidence_refs=[e for i in now.values() for e in i.evidence_refs],
    )


@dataclass(frozen=True)
class BoundedPlan:
    """Request bodies of the public operations, written by people; one iteration each submit."""

    grant_request: Mapping[str, Any]
    delegated_submits: tuple[Mapping[str, Any], ...]
    #: Aligned with the submits: ``{"candidate_id", "delivery": verify_delivery body,
    #: "sandbox": run_sandbox body without ``job_id``}``; the job id comes from the delivery.
    iteration_runs: tuple[Mapping[str, Any], ...]
    iteration_records: tuple[Mapping[str, Any], ...]
    comparisons: tuple[Mapping[str, Any], ...]
    #: ``mission_id``, ``work_item_id`` and the ``reason`` of the revocation.
    mission: Mapping[str, str]
    status_query: Mapping[str, Any]
    #: A further delegated submit that must be refused after the revocation.
    submit_after_revocation: Mapping[str, Any]

    @classmethod
    def load(cls, path: Path) -> BoundedPlan:
        data = json.loads(path.read_text(encoding="utf-8"))
        names = set(cls.__dataclass_fields__)
        if not isinstance(data, dict) or set(data) != names or not data["delegated_submits"]:
            raise ValueError(f"the plan has exactly the members {sorted(names)} and at least one submit")
        return cls(
            grant_request=data["grant_request"],
            delegated_submits=tuple(data["delegated_submits"]),
            iteration_runs=tuple(data["iteration_runs"]),
            iteration_records=tuple(data["iteration_records"]),
            comparisons=tuple(data["comparisons"]),
            mission=data["mission"],
            status_query=data["status_query"],
            submit_after_revocation=data["submit_after_revocation"],
        )


@dataclass
class BoundedObservations:
    iterations: list[Any] = field(default_factory=list)
    #: Sandbox record of each candidate whose delivery ran.
    sandboxes: dict[str, Any] = field(default_factory=dict)
    comparisons: list[Any] = field(default_factory=list)
    #: ``sfx.mission_status`` views in the order they were read.
    statuses: list[Any] = field(default_factory=list)
    grant_before_revocation: Any = None
    revocation: Any = None
    grant_after_revocation: Any = None
    #: ``None`` when the submit after the revocation was never tried.
    refused_after_revocation: bool | None = None


def _mission_call(driver: StudioDriver, operation: str, plan: BoundedPlan, token: str | None = None) -> Any:
    command = MissionCommand.sealed(
        tenant_id=TENANT,
        scenario_id=plan.status_query["scenario_id"],
        mission_id=plan.mission["mission_id"],
        work_item_id=plan.mission["work_item_id"],
        reason=plan.mission["reason"],
    ).model_dump(mode="json", by_alias=True)
    return driver.attempt(operation, command, token=token, sealed=True)


def _iteration_run(driver: StudioDriver, step: Mapping[str, Any], seen: BoundedObservations) -> None:
    """One read of the delivery, then the sandbox run of its job; an undelivered one stays unrun."""
    view = driver.attempt("verify_delivery", step["delivery"])
    if view is None or view.get("delivery_state") != "SUCCEEDED" or not view.get("job"):
        return
    job_id = str(view["job"]["artifact_id"]).rsplit(":", 1)[1]
    sandbox = driver.attempt("run_sandbox", {**step["sandbox"], "job_id": job_id})
    if sandbox is not None:
        seen.sandboxes[step["candidate_id"]] = sandbox


def run_bounded_session(driver: StudioDriver, plan: BoundedPlan) -> BoundedObservations:
    """Grant, iterate, compare, revoke, try again. A refused grant ends the session."""
    seen = BoundedObservations()

    def observe() -> None:
        seen.statuses.append(_mission_call(driver, "mission_status", plan))

    token = driver.consent(HumanStep.RECORD_GRANT, plan.grant_request)
    driver.record("autonomy_record", plan.grant_request, token=token, scoped=False)
    for number, submit in enumerate(plan.delegated_submits):
        token = driver.consent(HumanStep.SUBMIT_ENGINEERING, submit)
        submitted = driver.attempt("submit_delegated", submit, token=token, scoped=False)
        observe()
        if submitted is None:
            break
        seen.iterations.append(submitted)
        if number < len(plan.iteration_runs):
            _iteration_run(driver, plan.iteration_runs[number], seen)
            observe()
    for iteration in plan.iteration_records:
        seen.iterations.append(driver.attempt("record_iteration", iteration))
        observe()
    for comparison in plan.comparisons:
        seen.comparisons.append(driver.attempt("compare_candidates", comparison))
        observe()
    seen.grant_before_revocation = driver.attempt("autonomy_status", plan.status_query, scoped=False)
    token = driver.consent(HumanStep.REVOKE_GRANT, plan.mission)
    seen.revocation = _mission_call(driver, "mission_revoke_grant", plan, token)
    observe()
    seen.grant_after_revocation = driver.attempt("autonomy_status", plan.status_query, scoped=False)
    after = driver.call("submit_delegated", plan.submit_after_revocation, scoped=False)
    seen.refused_after_revocation = after.status != 200
    return seen


def stop_observations(statuses: Sequence[Any]) -> list[StopObservation]:
    """A stop counts only as the product stated it, once per distinct view."""
    seen: dict[str, StopObservation] = {}
    for number, view in enumerate(statuses):
        if view and view.get("stop_code") in STOP_RESULTS:
            digest = str(view["canonical_digest"])
            ref = f"observations.json#statuses/{number}"
            seen.setdefault(digest, StopObservation(view["stop_code"], view["state"], (ref,), (digest,)))
    return list(seen.values())


def judge_revocation(seen: BoundedObservations) -> OracleResult:
    """Revoked grant, paused mission, and the next submit refused; each from an observation."""
    view, grant = seen.revocation, seen.grant_after_revocation
    if not view or not grant or seen.refused_after_revocation is None:
        return insufficient("REVOCATION", "the revocation and its effects were not all observed")
    failures = []
    if view.get("state") != "PAUSED":
        failures.append(f"the mission is {view.get('state')}, not PAUSED")
    if grant.get("state") != "REVOKED":
        failures.append(f"the grant is {grant.get('state')}, not REVOKED")
    if not seen.refused_after_revocation:
        failures.append("a submit after the revocation was accepted")
    return judged(
        "REVOCATION",
        failures=failures,
        source_digests=[str(view["canonical_digest"])],
        evidence_refs=["observations.json#revocation", "observations.json#grant_after_revocation"],
    )


def judge_iterations(sandboxes: Mapping[str, Any]) -> dict[str, list[OracleResult]]:
    """The REF-1 oracles over the sandbox record of every candidate that ran."""
    dataset = build_dataset()
    return {
        candidate: evaluate(dataset, runs_from_sandbox(sandbox), matching="TWO_WAY_ONLY")
        for candidate, sandbox in sandboxes.items()
    }


def judge_champions(comparisons: Sequence[Any], results: Mapping[str, Sequence[OracleResult]]) -> list[OracleResult]:
    """Regression of every replaced champion against the one it replaced, by the runner's oracles."""
    judgements = []
    for report in comparisons:
        if not report or report.get("decision") != "CHAMPION_REPLACED":
            continue
        after, before = results.get(report["champion_after"]), results.get(report["champion_before"])
        if after is not None and before is not None:
            judgements.append(judge_regression(after, before))
    return judgements or [insufficient("REGRESSION", "no replaced champion has both oracle sets observed")]


def missing(repo_root: Path, *, tree_state: TreeReader = read_tree_state, base_url: str | None = None) -> list[str]:
    return missing_preconditions(
        repo_root, records=RECORDS, decisions=DECISIONS, tree_state=tree_state, base_url=base_url
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    qualify = commands.add_parser("qualify")
    qualify.add_argument("--plan", type=Path)
    qualify.add_argument("--run-id")
    qualify.add_argument("--base-url")
    args = parser.parse_args(argv)
    found = missing(REPO_ROOT, base_url=args.base_url)
    found += [f"input --{name.replace('_', '-')}" for name in ("plan", "run_id", "base_url") if not getattr(args, name)]
    if found:
        return refuse("SFS-W3-05", found)
    plan = BoundedPlan.load(args.plan)
    humans = ConsoleHumanActions()
    bundle = RunBundle.create(
        REPO_ROOT, args.run_id, read_tree_state(REPO_ROOT).head_sha,
        engineering_mode="AGENTIC_ENGINEERING", purpose="QUALIFICATION_RUN", human_actions=humans.kind,
    )  # fmt: skip
    driver = console_driver(args.base_url, flow_inputs(build_dataset(), run_id=args.run_id), humans)
    seen = run_bounded_session(driver, plan)
    records = {f"status-{n:03d}": view for n, view in enumerate(seen.statuses) if view}
    records |= {f"comparison-{n:03d}": report for n, report in enumerate(seen.comparisons) if report}
    records |= {f"sandbox-{candidate}": record for candidate, record in seen.sandboxes.items()}
    record_flow(bundle, driver, FlowResult(records=records))
    bundle.add_json("observations.json", vars(seen))
    iterations = judge_iterations(seen.sandboxes)
    bundle.add_json("iteration_oracles.json", {c: [i.to_json() for i in items] for c, items in iterations.items()})
    bundle.add_json("stop_rules.json", [item.to_json() for item in judge_stops(stop_observations(seen.statuses))])
    bundle.add_json("revocation.json", judge_revocation(seen).to_json())
    bundle.add_json("regression.json", [item.to_json() for item in judge_champions(seen.comparisons, iterations)])
    bundle.add_json("summary.json", {"notice": NOTICE, "result": "INSUFFICIENT_EVIDENCE"})
    print(bundle.seal())
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
