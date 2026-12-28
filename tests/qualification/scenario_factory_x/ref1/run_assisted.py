# © Artur Czarnecki. All rights reserved.

"""SFS-W2-12 REF-1 assisted POC.

``python -m tests.qualification.scenario_factory_x.ref1.run_assisted qualify``
``python -m tests.qualification.scenario_factory_x.ref1.run_assisted baseline --run-id ID``

``qualify`` refuses until every precondition exists. ``baseline`` drives the deterministic
scaffold as a development check; it counts for nothing and its bundle says so.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from ..common.preconditions import missing_preconditions
from ..common.run_bundle import TreeReader, read_tree_state
from .common_run import GATES, REPO_ROOT, development_baseline, refuse

TASKS = (
    *(f"SFS-W1-0{n}" for n in range(1, 7)),
    *(f"SFS-W2-{n:02d}" for n in range(2, 12)),
)
#: The agentic leg needs a mechanism behind GATE-SEF-CONSUME; this runner does not drive it yet.
NOT_WIRED = "agentic drive: not implemented in this runner (needs the accepted SEF-X mechanism)"


def missing(repo_root: Path, *, tree_state: TreeReader = read_tree_state) -> list[str]:
    found = missing_preconditions(repo_root, records=(*GATES, *TASKS), tree_state=tree_state)
    return [*found, NOT_WIRED]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("qualify")
    baseline = commands.add_parser("baseline")
    baseline.add_argument("--run-id", required=True)
    baseline.add_argument("--port", type=int, default=8199)
    baseline.add_argument("--pg-port", type=int, default=55433)
    baseline.add_argument("--person", action="store_true", help="ask a person for the human steps")
    args = parser.parse_args(argv)
    if args.command == "qualify":
        return refuse("SFS-W2-12", missing(REPO_ROOT))
    return development_baseline(run_id=args.run_id, port=args.port, pg_port=args.pg_port, person=args.person)


if __name__ == "__main__":
    raise SystemExit(main())
