#!/usr/bin/env python3
# © Artur Czarnecki. All rights reserved.

"""Fail when getattr/setattr appear outside approved bridge modules (AST call sites only)."""

from __future__ import annotations

import ast
from collections import Counter
from pathlib import Path

SCAN_ROOTS = (
    "intergrax",
    "agents",
    "tests",
    "scripts",
    "testing_support",
)

# PR / pre-push smoke: Tier-2 agents only (ci_smoke pytest covers wider architecture gates).
SMOKE_SCAN_ROOTS = ("agents",)

GRANDFATHER: frozenset[str] = frozenset(
    {
        "intergrax/utils/attribute_access.py",
        "intergrax/utils/lazy_export.py",
        "scripts/codemods/codemod_remove_getattr.py",
        "scripts/codemods/codemod_remove_getattr_text.py",
        "scripts/codemods/patch_lazy_bundle_exports.py",
        "scripts/maintenance/add_provider_protocol_delegates.py",
        "scripts/maintenance/cutover_provider_runtime_integrations.py",
        "scripts/maintenance/fix_runtime_delegation.py",
        "tests/unit/integrations/providers/test_provider_category_contract_migration.py",
        "tests/unit/integrations/providers/test_provider_legacy_delegation_removed.py",
        "tests/unit/integrations/providers/test_provider_runtime_cutover.py",
        "tests/unit/integrations/providers/observability_backend/test_observability_legacy_delegation_removed.py",
        "tests/unit/integrations/providers/observability_backend/test_observability_provider_contract_migration.py",
        "tests/unit/runtime/integrations/test_provider_category_contracts.py",
        "tests/unit/runtime/token_optimization/test_signals.py",
        "tests/unit/hosting/signals/test_signal_adapter.py",
        "tests/unit/applications/local_workspace_application/test_lkw_core_platform_proof.py",
        "tools/ast_audit.py",
    }
)

_REFLECTION_NAMES = frozenset({"getattr", "setattr"})


def _call_name(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return None


# Exact per-site exemptions of existing call sites (an exemption, not a fix). The files stay scanned: a call that
# is not listed fails, one occurrence more than listed fails, and a listed call that no longer exists fails as
# stale. Key: repo-relative path; value: (enclosing function, normalised ast.unparse of the call) -> count.
# Reason: Windows-only subprocess creation flags (absent on POSIX) and optional argparse attributes in tooling
# the delivery step may not edit (hooks, guard, igx_gov, observer freeze); stand-in pytest configs of the
# test-admission guard may lack the attributes it reads.
SITE_ALLOWLIST: dict[str, dict[tuple[str, str], int]] = {
    "scripts/governance/agent_merge.py": {
        ("release_merged_worktree", "getattr(subprocess, 'DETACHED_PROCESS', 0)"): 1,
        ("release_merged_worktree", "getattr(subprocess, 'CREATE_NO_WINDOW', 0)"): 1,
    },
    "scripts/governance/igx_gov/cli.py": {
        ("cmd_prepush", "getattr(args, 'no_reuse', False)"): 1,
    },
    "scripts/hooks/igx_reconcile.py": {
        ("sweep", "getattr(subprocess, 'CREATE_NEW_PROCESS_GROUP', 0)"): 1,
        ("sweep", "getattr(subprocess, 'CREATE_NO_WINDOW', 0)"): 1,
    },
    "scripts/observer/autonomy_observer.py": {
        ("Env.__init__", "getattr(args, 'git_common_dir', None)"): 1,
        ("Env.__init__", "getattr(args, 'goals_dir', None)"): 1,
        ("Env.__init__", "getattr(args, 'reconcile_log', None)"): 1,
        ("Env.__init__", "getattr(args, 'projects_dir', None)"): 1,
        ("Env.__init__", "getattr(args, 'repo_prefix', None)"): 1,
        ("Env.__init__", "getattr(args, 'desktop_profile', None)"): 1,
        ("Env.__init__", "getattr(args, 'no_github', False)"): 1,
        ("data_root", "getattr(args, 'data_dir', None)"): 1,
        ("current_experiment", "getattr(args, 'exp', None)"): 1,
        ("_goals", "getattr(args, 'detected_goals', None)"): 1,
        ("_refuse_if_running", "getattr(args, 'allow_concurrent', False)"): 1,
        ("cmd_init", "getattr(args, 'since', None)"): 1,
        ("cmd_init", "getattr(args, 'interval', None)"): 1,
        ("cmd_init", "getattr(args, f, None)"): 1,
        ("cmd_start", "getattr(args, 'allow_concurrent', False)"): 1,
        ("spawn_daemon", "getattr(args, flag, None)"): 1,
        ("spawn_daemon", "getattr(args, 'no_github', False)"): 1,
        ("spawn_daemon", "getattr(args, 'start_timeout', None)"): 1,
        ("cmd_resume", "getattr(args, 'allow_concurrent', False)"): 1,
        ("_resume", "getattr(args, flag, None)"): 1,
        ("_resume", "setattr(args, flag, saved[flag])"): 1,
        ("run_loop", "getattr(signal, 'SIGBREAK', None)"): 1,
        ("cmd_stop", "getattr(args, 'no_finalize', False)"): 1,
        ("cmd_stop", "getattr(args, 'out', None)"): 1,
        ("cmd_reset", "getattr(args, flag, None)"): 1,
        ("cmd_reset", "setattr(args, flag, saved[flag])"): 1,
    },
    "scripts/observer/obs_sources.py": {
        ("gh_pr_list", "getattr(subprocess, 'CREATE_NO_WINDOW', 0)"): 1,
    },
    "scripts/observer/obs_store.py": {
        ("_read_shared_win", "getattr(os, 'O_BINARY', 0)"): 1,
    },
    "testing_support/pytest_admission.py": {
        ("_refuse_heavy_run", "getattr(config, 'rootpath', None)"): 1,
        ("_refuse_heavy_run", "getattr(config, 'invocation_params', None)"): 1,
        ("_refuse_heavy_run", "getattr(config, 'option', None)"): 1,
        ("_refuse_heavy_run", "getattr(option, 'file_or_dir', None)"): 1,
        ("_refuse_heavy_run", "getattr(config, 'args', None)"): 1,
        ("_refuse_heavy_run", "getattr(option, 'pyargs', False)"): 1,
        ("_refuse_heavy_run", "getattr(option, 'markexpr', '')"): 1,
        ("_refuse_heavy_run", "getattr(option, 'collectonly', False)"): 1,
    },
}

_Site = tuple[str, str, int, str]  # (enclosing function, normalised call, line number, source line)


def _collect_sites(rel: str, source: str) -> list[_Site] | str:
    """Every getattr/setattr call site (monkeypatch setattr excluded), or a syntax-error message."""
    try:
        tree = ast.parse(source, filename=rel)
    except SyntaxError as exc:
        return f"{rel}:{exc.lineno or 0}: syntax error ({exc.msg})"
    lines = source.splitlines()
    sites: list[_Site] = []

    def visit(node: ast.AST, scope: tuple[str, ...]) -> None:
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            scope = (*scope, node.name)
        if isinstance(node, ast.Call):
            name = _call_name(node.func)
            if name in _REFLECTION_NAMES and not (name == "setattr" and _is_monkeypatch_setattr(node, source)):
                line = lines[node.lineno - 1].strip() if node.lineno else name
                sites.append((".".join(scope) or "<module>", ast.unparse(node), node.lineno, line))
        for child in ast.iter_child_nodes(node):
            visit(child, scope)

    visit(tree, ())
    return sites


def _scan_source(rel: str, source: str) -> list[str]:
    sites = _collect_sites(rel, source)
    if isinstance(sites, str):
        return [sites]
    allowed = Counter(SITE_ALLOWLIST.get(rel, {}))
    violations: list[str] = []
    for function, call, lineno, line in sites:
        key = (function, call)
        if allowed[key] > 0:
            allowed[key] -= 1
            continue
        violations.append(f"{rel}:{lineno}: {line}")
    for (function, call), left in sorted(allowed.items()):
        if left > 0:
            violations.append(f"{rel}:0: stale allowlist entry x{left} in {function}: {call}")
    return violations


def _is_monkeypatch_setattr(node: ast.Call, source: str) -> bool:
    if node.lineno is None:
        return False
    line = source.splitlines()[node.lineno - 1]
    return "monkeypatch.setattr" in line or "mp.setattr" in line


def _scan_roots(roots: tuple[str, ...]) -> list[str]:
    repo_root = Path(__file__).resolve().parents[2]
    violations: list[str] = []
    scanned: set[str] = set()
    for root_name in roots:
        root = repo_root / root_name
        if not root.is_dir():
            continue
        for path in root.rglob("*.py"):
            rel = path.relative_to(repo_root).as_posix()
            if rel in GRANDFATHER:
                continue
            scanned.add(rel)
            source = path.read_text(encoding="utf-8", errors="replace")
            violations.extend(_scan_source(rel, source))
    for rel in sorted(SITE_ALLOWLIST):
        if rel not in scanned and rel.split("/", 1)[0] in roots:
            violations.append(f"{rel}:0: stale allowlist entry (file no longer scanned)")
    return violations


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description="AST getattr/setattr gate.")
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Scan intergrax/, agents/, scripts/ only (PR/pre-push default).",
    )
    args = parser.parse_args()
    roots = SMOKE_SCAN_ROOTS if args.smoke else SCAN_ROOTS
    violations = _scan_roots(roots)
    if violations:
        label = "smoke" if args.smoke else "full"
        print(f"getattr/setattr call violations ({label} scan, outside bridge modules):")
        print("\n".join(sorted(violations)))
        return 1
    label = "smoke" if args.smoke else "full"
    print(f"getattr/setattr audit: OK ({label} scan, bridge modules only)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
