# © Artur Czarnecki. All rights reserved.

"""``intergrax doctor`` — harness health checks (Phase DX-3.3, DX-8.1)."""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from intergrax.cli.command_set import PlatformCliCommandSet, resolve_platform_command_set
from intergrax.utils import attribute_access


def register_parser(
    sub: argparse._SubParsersAction,
    *,
    platform_commands: PlatformCliCommandSet | None = None,
) -> None:
    parser = sub.add_parser("doctor", help="Harness health checks and Tier-3 environment diff")
    parser.add_argument("--ci", action="store_true", help="Exit non-zero on violations")
    parser.add_argument("--root", type=Path, default=Path.cwd())
    doctor_sub = parser.add_subparsers(dest="doctor_command")
    doctor_sub.add_parser("check", help="Run harness health scripts (default)")
    (platform_commands or resolve_platform_command_set()).register_doctor_parsers(doctor_sub)


# Concurrency and limits. Audit of the 14 children (AFS-W3-22): each one only reads the repository and prints;
# none writes a shared file or reads another child's output, so all of them may run together. The only child
# that starts its own pytest (check_audit_ideal_gates) writes the pytest cache, which no other child touches.
# Measured times (KR-46): check_harness_no_getattr 45-125 s, check_audit_ideal_gates several minutes (CI total
# 4.5-6 min); the limits below are several times those on a slow host.
_MAX_WORKERS = 4
_DEFAULT_LIMIT_S = 600.0
_AUDIT_LIMIT_S = 1800.0
_KILL_GRACE_S = 15.0


@dataclass(frozen=True)
class CheckSpec:
    name: str
    script: Path
    limit_s: float
    extra_args: tuple[str, ...] = ()
    maturity: bool = False


@dataclass(frozen=True)
class ChildOutput:
    returncode: int
    stdout: str
    stderr: str


@dataclass(frozen=True)
class CheckResult:
    name: str
    passed: bool
    detail: str
    seconds: float = 0.0


def _kill_tree(proc: subprocess.Popen[str]) -> None:
    """End the child and everything it started (Windows: taskkill /T; POSIX: its own process group)."""
    if sys.platform == "win32":
        subprocess.run(
            ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
            capture_output=True,
            check=False,
            timeout=_KILL_GRACE_S,
        )
    else:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    try:
        proc.kill()
    except OSError:
        pass


def _execute(argv: list[str], cwd: Path, limit_s: float) -> ChildOutput:
    """Run one child with a time limit; raise subprocess.TimeoutExpired after its process tree is gone."""
    if sys.platform == "win32":
        proc = subprocess.Popen(
            argv,
            cwd=str(cwd),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            creationflags=subprocess.CREATE_NEW_PROCESS_GROUP,
        )
    else:
        proc = subprocess.Popen(
            argv,
            cwd=str(cwd),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
    try:
        out, err = proc.communicate(timeout=limit_s)
    except subprocess.TimeoutExpired:
        _kill_tree(proc)
        try:
            proc.communicate(timeout=_KILL_GRACE_S)
        except subprocess.TimeoutExpired:
            pass
        raise
    return ChildOutput(proc.returncode, out, err)


def _run_spec(spec: CheckSpec, root: Path) -> CheckResult:
    started = time.monotonic()

    def done(passed: bool, detail: str) -> CheckResult:
        return CheckResult(spec.name, passed, detail, time.monotonic() - started)

    if not spec.script.is_file():
        return done(True, f"skip missing {spec.script.name}")
    argv = [sys.executable, str(spec.script), *spec.extra_args]
    try:
        proc = _execute(argv, root, spec.limit_s)
    except subprocess.TimeoutExpired:
        return done(False, f"timed out after {spec.limit_s:g} s (limit); process tree ended")
    except Exception as exc:  # noqa: BLE001 - a child that cannot start is a FAIL, never a crash
        return done(False, f"could not run {spec.script.name}: {type(exc).__name__}: {exc}")
    if proc.returncode != 0:
        return done(False, proc.stderr.strip() or proc.stdout.strip() or f"exit {proc.returncode}")
    if not spec.maturity:
        return done(True, proc.stdout.strip() or "ok")
    try:
        report = json.loads(proc.stdout)
        l3 = report.get("l3_layers", 0)
        total = report.get("total_layers", 32)
    except (ValueError, AttributeError) as exc:
        return done(False, f"unreadable maturity report: {exc}")
    return done(True, f"{l3}/{total} layers L3+")


def run_checks(
    specs: list[CheckSpec],
    root: Path,
    *,
    max_workers: int = _MAX_WORKERS,
    progress: Callable[[CheckResult, int, int], None] | None = None,
) -> list[CheckResult]:
    """Run the checks with bounded concurrency; results come back in the order of ``specs``."""
    results: list[CheckResult | None] = [None] * len(specs)
    lock = threading.Lock()
    finished = 0

    def work(index: int) -> None:
        nonlocal finished
        spec = specs[index]
        try:
            result = _run_spec(spec, root)
        except Exception as exc:  # noqa: BLE001 - never lose a check
            result = CheckResult(spec.name, False, f"{type(exc).__name__}: {exc}")
        with lock:
            results[index] = result
            finished += 1
            if progress is not None:
                progress(result, finished, len(specs))

    with ThreadPoolExecutor(max_workers=max(1, max_workers)) as pool:
        for future in [pool.submit(work, i) for i in range(len(specs))]:
            future.result()
    return [r for r in results if r is not None]


def _print_progress(result: CheckResult, finished: int, total: int) -> None:
    status = "PASS" if result.passed else "FAIL"
    print(f"doctor progress {finished}/{total}: {result.name} {status} ({result.seconds:.1f} s)", flush=True)


def _declared_specs(root: Path) -> list[CheckSpec]:
    scripts = [
        ("agent_registry_bypass", "maintenance/check_agent_registry_bypass.py"),
        ("agents_no_tier3_imports", "maintenance/check_agents_no_tier3_imports.py"),
        ("scaffold_harness_alignment", "maintenance/check_scaffold_harness_alignment.py"),
        ("harness_no_getattr", "maintenance/check_harness_no_getattr.py"),
        ("harness_guardrail_wiring", "maintenance/check_harness_guardrail_wiring.py"),
        ("context_engine_wiring", "maintenance/check_context_engine_wiring.py"),
        ("llm_adapter_typed_returns", "maintenance/check_llm_adapter_typed_returns.py"),
        ("llm_profile_runtime", "maintenance/check_llm_profile_runtime.py"),
        ("model_catalog_coverage", "maintenance/check_model_catalog_coverage.py"),
        ("tool_injection_defense", "maintenance/check_tool_injection_defense.py"),
        ("legacy_tool_plan_booleans", "maintenance/check_legacy_tool_plan_booleans.py"),
        ("runtime_event_tenant", "maintenance/check_runtime_event_tenant_propagation.py"),
        ("audit_ideal_dx_subset", "gates/check_audit_ideal_gates.py"),
        ("skill_selection_hook", "maintenance/check_skill_selection_hook.py"),
    ]
    specs = [
        CheckSpec(
            name,
            root / "scripts" / script_name,
            _AUDIT_LIMIT_S if name == "audit_ideal_dx_subset" else _DEFAULT_LIMIT_S,
        )
        for name, script_name in scripts
    ]
    maturity_script = root / "scripts" / "gates" / "harness_maturity_report.py"
    if maturity_script.is_file():
        specs.append(
            CheckSpec(
                "harness_maturity_score", maturity_script, _DEFAULT_LIMIT_S, extra_args=("--json",), maturity=True
            )
        )
    return specs


def run_doctor(args: argparse.Namespace) -> int:
    contributed = attribute_access.optional(args, "cli_run", None)
    if contributed is not None:
        return int(contributed(args))

    root = args.root.resolve()
    checks = run_checks(_declared_specs(root), root, progress=_print_progress)

    for check in checks:
        status = "PASS" if check.passed else "FAIL"
        print(f"[{status}] {check.name}: {check.detail}")

    failed = [c for c in checks if not c.passed]
    if failed and args.ci:
        return 1
    if failed:
        print(f"\n{len(failed)} check(s) failed (run with --ci to enforce in CI).")
    else:
        print("\nAll doctor checks passed.")
    return 0
