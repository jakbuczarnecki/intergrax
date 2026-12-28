# © Artur Czarnecki. All rights reserved.

"""SFS-W3-05 REF-1 bounded autonomous POC: envelope, grant, iterations, champion, STOP, revocation.

``python -m tests.qualification.scenario_factory_x.ref1.run_bounded qualify --plan plan.json
--run-id ID --base-url http://127.0.0.1:PORT``

The grant, the delegated submits and the revocation are written by people into the plan file
and each is agreed to on the terminal. The product decides the stops; the runner only observes
and judges them. What was not observed is ``INSUFFICIENT_EVIDENCE``. Today it refuses.
"""

from __future__ import annotations

import argparse
import getpass
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..common.driver import ConsoleHumanActions, HttpTransport, HumanStep, StudioDriver
from ..common.oracle import OracleResult, insufficient, judged
from ..common.preconditions import missing_preconditions
from ..common.run_bundle import RunBundle, TreeReader, read_tree_state
from .common_run import GATES, NOTICE, REPO_ROOT, refuse
from .flow import OPERATOR, SCENARIO, TENANT, WORKSPACE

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
    iteration_records: tuple[Mapping[str, Any], ...]
    comparison: Mapping[str, Any]
    status_query: Mapping[str, Any]
    revocation: Mapping[str, Any]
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
            iteration_records=tuple(data["iteration_records"]),
            comparison=data["comparison"],
            status_query=data["status_query"],
            revocation=data["revocation"],
            submit_after_revocation=data["submit_after_revocation"],
        )


@dataclass
class BoundedObservations:
    iterations: list[Any] = field(default_factory=list)
    champion: Any = None
    status_before_revocation: Any = None
    status_after_revocation: Any = None
    refused_after_revocation: bool = False


def run_bounded_session(driver: StudioDriver, plan: BoundedPlan) -> BoundedObservations:
    """Grant, iterate, compare, revoke, try again. A refused grant ends the session."""
    seen = BoundedObservations()
    token = driver.consent(HumanStep.RECORD_GRANT, plan.grant_request)
    driver.record("autonomy_record", plan.grant_request, token=token, scoped=False)
    for submit in plan.delegated_submits:
        submitted = driver.attempt("submit_delegated", submit, scoped=False)
        if submitted is None:
            break
        seen.iterations.append(submitted)
    for iteration in plan.iteration_records:
        seen.iterations.append(driver.attempt("record_iteration", iteration))
    seen.champion = driver.attempt("compare_candidates", plan.comparison)
    seen.status_before_revocation = driver.attempt("autonomy_status", plan.status_query, scoped=False)
    token = driver.consent(HumanStep.REVOKE_GRANT, plan.revocation)
    driver.record("autonomy_revoke", plan.revocation, token=token, scoped=False)
    seen.status_after_revocation = driver.attempt("autonomy_status", plan.status_query, scoped=False)
    after = driver.call("submit_delegated", plan.submit_after_revocation, scoped=False)
    seen.refused_after_revocation = after.status != 200
    return seen


def missing(repo_root: Path, *, tree_state: TreeReader = read_tree_state) -> list[str]:
    return missing_preconditions(repo_root, records=RECORDS, decisions=DECISIONS, tree_state=tree_state)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    qualify = commands.add_parser("qualify")
    qualify.add_argument("--plan", type=Path)
    qualify.add_argument("--run-id")
    qualify.add_argument("--base-url")
    args = parser.parse_args(argv)
    found = missing(REPO_ROOT)
    found += [f"input --{name.replace('_', '-')}" for name in ("plan", "run_id", "base_url") if not getattr(args, name)]
    if found:
        return refuse("SFS-W3-05", found)
    plan = BoundedPlan.load(args.plan)
    humans = ConsoleHumanActions()
    bundle = RunBundle.create(
        REPO_ROOT, args.run_id, read_tree_state(REPO_ROOT).head_sha,
        engineering_mode="AGENTIC_ENGINEERING", purpose="QUALIFICATION_RUN", human_actions=humans.kind,
    )  # fmt: skip
    driver = StudioDriver(
        HttpTransport(args.base_url),
        workspace_id=WORKSPACE,
        scenario_id=SCENARIO,
        operator_token=getpass.getpass(f"token of {TENANT}:{OPERATOR}: "),
        humans=humans,
    )
    observations = run_bounded_session(driver, plan)
    bundle.add_json("observations.json", vars(observations))
    bundle.add_json("trace.json", driver.trace)
    # The stop rules and the regression are judged from separately observed runs; none here.
    bundle.add_json("stop_rules.json", [item.to_json() for item in judge_stops(())])
    bundle.add_json("summary.json", {"notice": NOTICE, "result": "INSUFFICIENT_EVIDENCE"})
    print(bundle.seal())
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
