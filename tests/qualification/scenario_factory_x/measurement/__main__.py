# © Artur Czarnecki. All rights reserved.

"""``python -m tests.qualification.scenario_factory_x.measurement --records DIR --context FILE``
or ``... --bundle DIR --set REF --scenario ID``.

Prints the values of one scenario from a record directory or a sealed run bundle. It runs no product code path and
records no verdict.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .bundle import load_bundle
from .records import load_records
from .report import measure_scenario
from .values import RunContext


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="sfx-measurement")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--records", type=Path)
    source.add_argument("--bundle", type=Path)
    parser.add_argument("--context", type=Path)
    parser.add_argument("--set", dest="set_id", choices=("REF", "GEN"))
    parser.add_argument("--scenario")
    args = parser.parse_args(argv)
    try:
        if args.bundle:
            if not args.set_id or not args.scenario:
                raise ValueError("--bundle needs --set and --scenario")
            context, records = load_bundle(args.bundle, set_id=args.set_id, scenario_id=args.scenario)
        else:
            if not args.context:
                raise ValueError("--records needs --context")
            context = RunContext(**json.loads(args.context.read_text(encoding="utf-8")))
            records = load_records(args.records)
        result = measure_scenario(records, context)
    except (OSError, TypeError, ValueError) as refusal:
        print(f"REFUSED: {refusal}", file=sys.stderr)
        return 2
    print(json.dumps(result.as_dict(), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
