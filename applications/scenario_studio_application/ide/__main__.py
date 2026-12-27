# © Artur Czarnecki. All rights reserved.

"""``install|status|uninstall TARGET``: exit 0 success, 1 failure, 2 usage, 3 refusal."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence

from agents.scenario_factory.services import SfxError, SfxPolicyError

from .installer import install, status, uninstall

ACTIONS = {"install": install, "status": status, "uninstall": uninstall}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="scenario_studio_application.ide", description="Scenario Factory IDE extension"
    )
    parser.add_argument("action", choices=sorted(ACTIONS))
    parser.add_argument("target", help="folder that receives the extension files")
    arguments = parser.parse_args(argv)
    try:
        outcome = ACTIONS[arguments.action](arguments.target)
    except SfxError as error:
        sys.stderr.write(json.dumps({"sfx.error": error.payload()}, sort_keys=True) + "\n")
        return 3 if isinstance(error, SfxPolicyError) else 1
    sys.stdout.write(json.dumps(outcome.as_dict(), indent=2, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
