# © Artur Czarnecki. All rights reserved.

"""Unified CLI: scaffold, run, doctor (Phase DX-3)."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from intergrax.cli.command_set import CliCommandSet, resolve_platform_command_set
from intergrax.scaffold.cli import main as scaffold_main
from intergrax.scaffold.cli import register_scaffold_commands


def build_parser(*, extra_command_sets: Sequence[CliCommandSet] = ()) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="intergrax",
        description="Intergrax harness developer CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    register_scaffold_commands(sub)
    from intergrax.cli.certify import register_parser as register_certify
    from intergrax.cli.doctor import register_parser as register_doctor
    from intergrax.cli.evidence import register_parser as register_evidence
    from intergrax.cli.external_work import register_parser as register_external_work
    from intergrax.cli.integrations_pick import register_parser as register_pick
    from intergrax.cli.mvp_evolution import register_parser as register_mvp
    from intergrax.cli.run import register_parser as register_run
    from intergrax.cli.trace import register_parser as register_trace

    platform_commands = resolve_platform_command_set()
    register_run(sub)
    register_doctor(sub, platform_commands=platform_commands)
    platform_commands.register_parsers(sub)
    register_pick(sub)
    register_certify(sub)
    register_trace(sub)
    register_evidence(sub)
    register_mvp(sub)
    register_external_work(sub)
    for command_set in extra_command_sets:
        command_set.register_parsers(sub)
    return parser


def main(
    argv: list[str] | None = None,
    *,
    extra_command_sets: Sequence[CliCommandSet] = (),
) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv:
        build_parser(extra_command_sets=extra_command_sets).print_help()
        return 0
    if argv[0] in {
        "new-agent",
        "new-application",
        "new-stack",
        "new-skill",
        "new-skill-bundle",
        "new-integration",
        "new-tool-bundle",
        "expand",
    }:
        return scaffold_main(argv)
    parser = build_parser(extra_command_sets=extra_command_sets)
    args = parser.parse_args(argv)
    if args.command == "run":
        from intergrax.cli.run import run_command

        return run_command(args)
    if args.command == "doctor":
        from intergrax.cli.doctor import run_doctor

        return run_doctor(args)
    if args.command == "integrations-pick":
        from intergrax.cli.integrations_pick import run_pick

        return run_pick(args)
    if args.command == "mvp":
        from intergrax.cli.mvp_evolution import run_mvp_command

        return run_mvp_command(args)
    if args.command == "certify":
        from intergrax.cli.certify import run_certify

        return run_certify(args)
    if args.command == "trace":
        from intergrax.cli.trace import run_trace

        return run_trace(args)
    if args.command == "evidence":
        from intergrax.cli.evidence import run_evidence

        return run_evidence(args)
    if args.command == "receipt":
        from intergrax.cli.external_work import run_receipt

        return run_receipt(args)
    run = vars(args).get("cli_run")
    if run is not None:
        return int(run(args))
    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
