# © Artur Czarnecki. All rights reserved.

"""Command of the independent evaluator, given at the reveal:

``python -m tests.qualification.scenario_factory_x.gen --reveal-record F --custody-record F
--set F --runner module:factory --run-id ID --mode MODE --base-url URL``

``factory`` takes no argument and returns a ``ProblemRunner``; it is imported only after the
reveal, custody and seal records agree. Exit 0 reported, 2 refused, 3 void or incomplete.
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import get_args

from ..common.run_bundle import EngineeringMode, RunBundleRefused
from .runner import GenRequest, ProblemRunner, run_sealed_set
from .seal import GenRefused

_ROOT = Path(__file__).resolve().parents[4]


def _factory(reference: str) -> Callable[[], ProblemRunner]:
    def load() -> ProblemRunner:
        module, _, name = reference.partition(":")
        try:
            return getattr(importlib.import_module(module), name)()
        except (ImportError, AttributeError, ValueError) as error:
            raise GenRefused(f"the runner {reference} cannot be loaded: {error}") from error

    return load


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="sfx-gen")
    parser.add_argument("--reveal-record", type=Path, required=True)
    parser.add_argument("--custody-record", type=Path, required=True)
    parser.add_argument("--set", dest="set_path", type=Path, required=True)
    parser.add_argument("--runner", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--mode", choices=get_args(EngineeringMode), required=True)
    parser.add_argument("--base-url", help="the product host; without it the run is refused")
    args = parser.parse_args(argv)
    request = GenRequest(
        repo_root=_ROOT,
        reveal_record=args.reveal_record,
        custody_record=args.custody_record,
        set_path=args.set_path,
        run_id=args.run_id,
        engineering_mode=args.mode,
        base_url=args.base_url,
    )
    try:
        report = run_sealed_set(request, _factory(args.runner))
    except (GenRefused, RunBundleRefused) as refusal:
        print(f"REFUSED: {refusal}", file=sys.stderr)
        return 2
    print(json.dumps(report, indent=2))
    return 0 if report["result"] == "REPORTED" else 3


if __name__ == "__main__":
    sys.exit(main())
