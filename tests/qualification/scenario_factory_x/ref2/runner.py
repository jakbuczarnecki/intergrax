# © Artur Czarnecki. All rights reserved.

"""Run frame of REF-2 and REF-3: preconditions, run bundle, per-case results. Fails closed.

A qualification run and every agentic run need the gate records, the signed decisions, a clean
tree and an adapter that runs the built solution. Only a deterministic development check may
start without them, and without an adapter it observes nothing: every oracle is then
``INSUFFICIENT_EVIDENCE``. Nothing written here is a verdict or an acceptance.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Final, get_args

from tests.qualification.scenario_factory_x.common.dataset import ReferenceCase, ReferenceDataset
from tests.qualification.scenario_factory_x.common.oracle import OracleResult, summarize
from tests.qualification.scenario_factory_x.common.preconditions import missing_preconditions
from tests.qualification.scenario_factory_x.common.run_bundle import (
    EngineeringMode,
    Purpose,
    RunBundle,
    RunBundleRefused,
    TreeReader,
    read_tree_state,
)

REQUIRED_RECORDS: Final = (
    "GATE-SFX-ENTRY",
    "GATE-INTELLIGENCE-CONSUME",
    "GATE-SEF-CONSUME",
    "SFS-W2-10",
)
REQUIRED_DECISIONS: Final = ("OD-SFX-07", "OD-SFX-08")
NO_ADAPTER: Final = "solution adapter: none runs the built solution against the reference fixtures"


class RunRefused(RuntimeError):
    def __init__(self, missing: Sequence[str]) -> None:
        super().__init__("refused; missing: " + "; ".join(missing))
        self.missing = tuple(missing)


@dataclass(frozen=True)
class CaseOutcome:
    """What one case produced. ``observation`` is JSON-able and ``None`` when not observed."""

    results: tuple[OracleResult, ...]
    observation: dict[str, Any] | None
    performance: tuple[Any, ...] = ()


#: Runs one case; receives the bundle reference under which its observation is stored.
CaseRunner = Callable[[ReferenceCase, str], CaseOutcome]


@dataclass(frozen=True)
class RunRequest:
    repo_root: Path
    run_id: str
    measurement_sha: str
    engineering_mode: EngineeringMode
    purpose: Purpose
    human_actions: str


def missing_for(request: RunRequest, *, has_adapter: bool, tree_state: TreeReader = read_tree_state) -> list[str]:
    gated = request.purpose == "QUALIFICATION_RUN" or request.engineering_mode != "DETERMINISTIC_SCAFFOLD"
    missing = missing_preconditions(
        request.repo_root,
        records=REQUIRED_RECORDS if gated else (),
        decisions=REQUIRED_DECISIONS if gated else (),
        tree_state=tree_state,
    )
    if gated and not has_adapter:
        missing.append(NO_ADAPTER)
    return missing


def run_reference(
    request: RunRequest,
    dataset: ReferenceDataset,
    run_case: CaseRunner,
    *,
    has_adapter: bool,
    tree_state: TreeReader = read_tree_state,
) -> str:
    """Return the product's own summary of the oracle results of one engineering mode."""
    missing = missing_for(request, has_adapter=has_adapter, tree_state=tree_state)
    if missing:
        raise RunRefused(missing)
    bundle = RunBundle.create(
        request.repo_root,
        request.run_id,
        request.measurement_sha,
        engineering_mode=request.engineering_mode,
        purpose=request.purpose,
        human_actions=request.human_actions,
        tree_state=tree_state,
    )
    bundle.add_json(
        "dataset.json",
        {"dataset_id": dataset.dataset_id, "version": dataset.version, "digest": dataset.digest},
    )
    results: list[OracleResult] = []
    cases: list[dict[str, Any]] = []
    for case in dataset.cases:
        for name, content in case.inputs.items():
            bundle.add_artifact(f"cases/{case.case_id}/inputs/{name}", content)
        reference = f"cases/{case.case_id}/observation.json"
        outcome = run_case(case, reference)
        if outcome.observation is not None:
            bundle.add_json(reference, outcome.observation)
        results.extend(outcome.results)
        cases.append(
            {
                "case_id": case.case_id,
                "negative": case.negative,
                "observed": outcome.observation is not None,
                "oracles": [item.to_json() for item in outcome.results],
                # Text, so that a measured float never enters the canonical form.
                "performance": [
                    {key: str(value) for key, value in asdict(item).items()} for item in outcome.performance
                ],
            }
        )
    summary = summarize(results)
    bundle.add_json(
        "results.json",
        {
            "engineering_mode": request.engineering_mode,
            "purpose": request.purpose,
            "oracle_summary": summary,
            "not_run_reason": "" if has_adapter else NO_ADAPTER,
            "cases": cases,
        },
    )
    bundle.seal()
    return summary


def argument_parser(description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--mode", required=True, choices=get_args(EngineeringMode))
    parser.add_argument("--purpose", default="DEVELOPMENT_CHECK", choices=get_args(Purpose))
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--measurement-sha", required=True)
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    return parser


def request_from(args: argparse.Namespace) -> RunRequest:
    from tests.qualification.scenario_factory_x.common.driver import ConsoleHumanActions

    return RunRequest(
        repo_root=args.repo_root.resolve(),
        run_id=args.run_id,
        measurement_sha=args.measurement_sha,
        engineering_mode=args.mode,
        purpose=args.purpose,
        human_actions=ConsoleHumanActions().kind if args.purpose == "QUALIFICATION_RUN" else "NONE",
    )


def exit_code(run: Callable[[], str]) -> int:
    """0 every oracle passed, 1 it did not, 2 refused."""
    try:
        summary = run()
    except RunRefused as refused:
        print("REFUSED, missing:", file=sys.stderr)
        for item in refused.missing:
            print(f"- {item}", file=sys.stderr)
        return 2
    except RunBundleRefused as refused:
        print(f"REFUSED: {refused}", file=sys.stderr)
        return 2
    print(f"oracle summary: {summary} (not a verdict)")
    return 0 if summary == "PASS" else 1
