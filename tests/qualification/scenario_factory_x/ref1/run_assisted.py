# © Artur Czarnecki. All rights reserved.

"""SFS-W2-12 REF-1 assisted POC.

``python -m tests.qualification.scenario_factory_x.ref1.run_assisted qualify --run-id ID
--base-url http://127.0.0.1:PORT``
``python -m tests.qualification.scenario_factory_x.ref1.run_assisted baseline --run-id ID``

``qualify`` refuses until every precondition exists; then it drives the agentic flow and waits
for a person to submit. ``baseline`` drives the deterministic
scaffold as a development check; it counts for nothing and its bundle says so.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from ..common.preconditions import missing_preconditions
from ..common.run_bundle import TreeReader, read_tree_state
from ..common.runs import drive_agentic
from .common_run import GATES, REPO_ROOT, development_baseline, refuse, write_evaluation
from .dataset import build_dataset
from .flow import flow_inputs

TASKS = (
    *(f"SFS-W1-0{n}" for n in range(1, 7)),
    *(f"SFS-W2-{n:02d}" for n in range(2, 12)),
)


def missing(repo_root: Path, *, tree_state: TreeReader = read_tree_state, base_url: str | None = None) -> list[str]:
    return missing_preconditions(repo_root, records=(*GATES, *TASKS), tree_state=tree_state, base_url=base_url)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    qualify = commands.add_parser("qualify")
    qualify.add_argument("--run-id")
    qualify.add_argument("--base-url")
    baseline = commands.add_parser("baseline")
    baseline.add_argument("--run-id", required=True)
    baseline.add_argument("--port", type=int, default=8199)
    baseline.add_argument("--pg-port", type=int, default=55433)
    baseline.add_argument("--person", action="store_true", help="ask a person for the human steps")
    args = parser.parse_args(argv)
    if args.command == "qualify":
        found = missing(REPO_ROOT, base_url=args.base_url)
        found += [f"input --{n.replace('_', '-')}" for n in ("run_id", "base_url") if not getattr(args, n)]
        if found:
            return refuse("SFS-W2-12", found)
        dataset = build_dataset()
        return drive_agentic(
            REPO_ROOT,
            flow_inputs(dataset, run_id=args.run_id),
            base_url=args.base_url,
            write=lambda bundle, flow: write_evaluation(bundle, dataset, flow, matching="TWO_WAY_ONLY"),
        )
    return development_baseline(run_id=args.run_id, port=args.port, pg_port=args.pg_port, person=args.person)


if __name__ == "__main__":
    raise SystemExit(main())
