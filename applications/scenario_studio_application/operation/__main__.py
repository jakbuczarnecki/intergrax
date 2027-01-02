# © Artur Czarnecki. All rights reserved.

"""Operator commands of an installation: ``python -m scenario_studio_application.operation <command>``."""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Sequence

from dotenv import load_dotenv

from scenario_studio_application.operation.config import configuration_problems


def check() -> int:
    problems = configuration_problems(os.environ)
    for problem in problems:
        print(problem, file=sys.stderr)
    if not problems:
        print("configuration accepted")
    return 2 if problems else 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="scenario_studio_application.operation")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("check", help="check the configuration without starting the host")
    parser.parse_args(argv)
    load_dotenv()
    return check()


if __name__ == "__main__":
    sys.exit(main())
