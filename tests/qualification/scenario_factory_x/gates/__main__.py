# © Artur Czarnecki. All rights reserved.

"""``python -m tests.qualification.scenario_factory_x.gates [--evidence FILE] [--trace]``.

Exit 0 only when every gate is MET (or, with ``--trace``, every critical requirement is mapped).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .evaluator import MET, EvidenceError, evaluate_all, load_evidence
from .trace_replay import TraceError, replay_repository

_ROOT = Path(__file__).resolve().parents[4]
_RECORDED = Path(__file__).resolve().parent / "evidence" / "recorded.json"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="sfx-gates")
    parser.add_argument("--evidence", type=Path, default=_RECORDED)
    parser.add_argument("--trace", action="store_true", help="replay the requirement trace")
    args = parser.parse_args(argv)
    try:
        if args.trace:
            report = replay_repository(_ROOT)
            print(json.dumps(report, indent=2))
            return 0 if report["result"] == "ALL_CRITICAL_MAPPED" else 1
        results = evaluate_all(load_evidence(args.evidence), _ROOT)
    except (EvidenceError, TraceError, OSError) as refusal:
        print(f"REFUSED: {refusal}", file=sys.stderr)
        return 2
    print(json.dumps({"gates": results}, indent=2))
    return 0 if all(gate["result"] == MET for gate in results) else 1


if __name__ == "__main__":
    sys.exit(main())
