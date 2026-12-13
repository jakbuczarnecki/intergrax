# © Artur Czarnecki. All rights reserved.

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[3]
_GOV = _REPO / "scripts" / "governance"


def _run(script: str, *args: str) -> int:
    completed = subprocess.run(
        [sys.executable, "-u", str(_REPO / script), *args],
        cwd=_REPO,
        check=False,
    )
    return completed.returncode


def cmd_bootstrap(_: argparse.Namespace) -> int:
    steps = [
        ("scripts/dev/install_git_hooks.py", ()),
        ("scripts/dev/verify_push_gate_readiness.py", ()),
    ]
    for script, args in steps:
        code = _run(script, *args)
        if code != 0:
            return code
    print("[INFO] igx_gov bootstrap: OK")
    return 0


def cmd_doctor(_: argparse.Namespace) -> int:
    from scripts.governance.igx_gov import doctor as doctor_mod

    return doctor_mod.run_doctor()


def cmd_prepush(args: argparse.Namespace) -> int:
    """The one pre-push gate; ``ticket`` is its alias for one release."""
    from scripts.governance.igx_gov import ticket as ticket_mod

    return ticket_mod.run_ticket(
        profile=args.profile, skip_smoke=args.skip_smoke, no_reuse=vars(args).get("no_reuse", False)
    )


cmd_ticket = cmd_prepush


def cmd_before_push(args: argparse.Namespace) -> int:
    if args.push_gate_only:
        return _run("scripts/ci/run_push_gate.py")
    return cmd_prepush(argparse.Namespace(profile="fast", skip_smoke=True))


def cmd_lint(_: argparse.Namespace) -> int:
    return _run("scripts/ci/run_ruff_changed_paths.py", "--mode", "push")


def cmd_inventory(_: argparse.Namespace) -> int:
    from scripts.governance.igx_gov import inventory as inventory_mod

    inventory_mod.print_inventory()
    return 0


def cmd_tests(args: argparse.Namespace) -> int:
    from scripts.governance.igx_gov import tests_scope

    return tests_scope.main(args.merge_argv)


def cmd_sdd(args: argparse.Namespace) -> int:
    from scripts.governance.igx_gov import sdd as sdd_mod

    return sdd_mod.main(args.sdd_argv)


def cmd_merge(args: argparse.Namespace) -> int:
    from scripts.governance import agent_merge

    return agent_merge.main(args.merge_argv, action=args.command)


def cmd_tier(args: argparse.Namespace) -> int:
    from scripts.governance import agent_merge

    return agent_merge.tier_main(args.merge_argv)


def cmd_authorize(args: argparse.Namespace) -> int:
    from scripts.governance import agent_merge

    return agent_merge.authorize_main(args.merge_argv)


def cmd_review_record(args: argparse.Namespace) -> int:
    from scripts.governance.igx_gov import review_record

    return review_record.main(args.merge_argv)


def cmd_publish_run(args: argparse.Namespace) -> int:
    from scripts.governance.igx_gov import publish_run

    return publish_run.main(args.merge_argv)


def cmd_review_run(args: argparse.Namespace) -> int:
    from scripts.governance.igx_gov import review_run

    return review_run.main(args.merge_argv)


def cmd_ci_run(args: argparse.Namespace) -> int:
    from scripts.governance.igx_gov import ci_run

    return ci_run.main(args.merge_argv)


def cmd_worktrees(args: argparse.Namespace) -> int:
    from scripts.hooks import igx_worktree_lifecycle

    return igx_worktree_lifecycle.main(args.merge_argv)


def cmd_sync_adapters(_: argparse.Namespace) -> int:
    print("[INFO] sync-adapters: agent-env adapters + Cursor MATRIX + advisory Claude/Codex fragments")
    code = _run("scripts/governance/sync_agent_env.py")
    if code != 0:
        return code
    code = _run("scripts/governance/generate_control_plane_matrix.py")
    if code != 0:
        return code
    return _run("scripts/governance/sync_adapter_fragments.py")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="igx_gov", description="InterGRAX Delivery DevOS governance CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("bootstrap", help="Install hooks + verify push gate readiness").set_defaults(func=cmd_bootstrap)
    sub.add_parser("doctor", help="Hooks, YAML, skills consistency checks").set_defaults(func=cmd_doctor)
    prepush_p = sub.add_parser(
        "prepush", aliases=["ticket"], help="The single pre-push gate (`ticket` is an alias, kept for one release)"
    )
    prepush_p.add_argument("--profile", default="fast", choices=("fast", "smoke", "enterprise", "full"))
    prepush_p.add_argument("--skip-smoke", action="store_true", help="Do not suggest smoke profile")
    prepush_p.add_argument(
        "--no-reuse", action="store_true", help="Run pytest fresh; never reuse recorded passing evidence"
    )
    prepush_p.set_defaults(func=cmd_prepush)
    bp = sub.add_parser("before-push", help="Alias for prepush or raw push gate")
    bp.add_argument("--push-gate-only", action="store_true")
    bp.set_defaults(func=cmd_before_push)
    sub.add_parser("lint", help="Ruff on changed Python paths (push mode)").set_defaults(func=cmd_lint)
    sub.add_parser("inventory", help="List DCP components").set_defaults(func=cmd_inventory)
    sub.add_parser(
        "tests",
        help="Initial test scope for the current diff (candidate test files; verify against the real diff)",
        add_help=False,
    ).set_defaults(func=cmd_tests)
    sub.add_parser(
        "sync-adapters",
        help="Regenerate agent-env adapters (.cursor/.claude), Cursor MATRIX + advisory Claude/Codex fragments",
    ).set_defaults(func=cmd_sync_adapters)

    sdd_p = sub.add_parser("sdd", help="IGX-SDD v0.2 opt-in delivery controls")
    sdd_p.add_argument("sdd_argv", nargs=argparse.REMAINDER, help=argparse.SUPPRESS)
    sdd_p.set_defaults(func=cmd_sdd)

    for name, text in (
        ("merge", "Guarded squash merge into development when C1-C8 pass (T-IGX-145-A)"),
        ("pr-ready", "Mark a draft PR ready when C1-C6 pass (T-IGX-145-A)"),
    ):
        sub.add_parser(name, help=text, add_help=False).set_defaults(func=cmd_merge)
    sub.add_parser(
        "tier",
        help="Read-only: the merge tier of --paths a b c or of --diff (HEAD against origin/development)",
        add_help=False,
    ).set_defaults(func=cmd_tier)
    sub.add_parser(
        "authorize",
        help="Operator only: sign a merge authorization for <pr>@<full 40-hex SHA> (run in your own terminal)",
        add_help=False,
    ).set_defaults(func=cmd_authorize)
    sub.add_parser(
        "review-record",
        help="Reviewer: record 'Review: PASS @ <sha>' in the PR ticket and push it (T-IGX-178-A)",
        add_help=False,
    ).set_defaults(func=cmd_review_record)
    sub.add_parser(
        "review-run",
        help="Orchestrator: headless read-only C4 review of a PR head, records PASS on success",
        add_help=False,
    ).set_defaults(func=cmd_review_run)
    sub.add_parser(
        "publish-run",
        help="Implementer/orchestrator: delegate the guarded merge to a headless publication session",
        add_help=False,
    ).set_defaults(func=cmd_publish_run)

    sub.add_parser(
        "ci-run",
        help="Agent channel for a heavy test profile: dispatch (or reuse) a CI run on an exact SHA, print its wait",
        add_help=False,
    ).set_defaults(func=cmd_ci_run)
    sub.add_parser(
        "worktrees",
        help="Worktree lifecycle: inventory (dry run), reclaim integrated worktrees, disk admission",
        add_help=False,
    ).set_defaults(func=cmd_worktrees)

    args, rest = parser.parse_known_args(argv)
    if args.command in {
        "merge",
        "pr-ready",
        "review-record",
        "review-run",
        "publish-run",
        "ci-run",
        "worktrees",
        "tests",
        "tier",
        "authorize",
    }:
        args.merge_argv = rest
    elif rest:
        parser.error(f"unrecognized arguments: {' '.join(rest)}")
    if args.command == "sdd":
        args.sdd_argv = args.sdd_argv or []
    return int(args.func(args))
