#!/usr/bin/env python3
# © Artur Czarnecki. All rights reserved.

"""Run local CI profiles from .github/workflows/unit-tests.yml (Regression gate)."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]

from script_paths import SCRIPT_PATHS as _SCRIPT_PATHS  # noqa: E402


@dataclass(frozen=True)
class Step:
    name: str
    command: list[str]
    env: dict[str, str] | None = None


@dataclass(frozen=True)
class Job:
    name: str
    steps: tuple[Step, ...]


def _uv_sync() -> Step:
    return Step("Install dependencies (CI minimal)", ["uv", "sync", "--extra", "dev-ci", "--frozen"])


def _run_python(*args: str, direct: bool, frozen: bool = True) -> list[str]:
    """Run a script under the active venv (direct) or via ``uv run`` (local sync workflows)."""
    if direct:
        rest = args[1:] if args and args[0] == "python" else args
        return [sys.executable, "-u", *rest]
    command = ["uv", "run"]
    if frozen:
        command.append("--frozen")
    command.extend(args)
    return command


def fast_steps(*, direct: bool) -> tuple[Step, ...]:
    """Pre-push default: instant gates only (full ci_smoke runs on GitHub Actions)."""
    return (
        Step(
            "Environment conformance (CI profile)",
            _run_python(
                "python",
                "scripts/maintenance/check_environment_conformance.py",
                "--profile",
                "ci",
                direct=direct,
            ),
        ),
        Step("Workspace lock consistency", ["uv", "lock", "--check"]),
        Step(
            "Ruff on changed Python paths (push)",
            _run_python("python", "scripts/ci/run_ruff_changed_paths.py", "--mode", "push", direct=direct),
        ),
        Step(
            "Tier boundary: agents reflection (smoke)",
            _run_python(
                "python",
                "scripts/maintenance/check_harness_no_getattr.py",
                "--smoke",
                direct=direct,
            ),
        ),
        Step(
            "Tier boundary: agents tier-3 imports",
            _run_python("python", "scripts/maintenance/check_agents_no_tier3_imports.py", direct=direct),
        ),
    )


def smoke_steps(include_uv_sync: bool) -> tuple[Step, ...]:
    """SSOT for Regression gate ci-smoke (unit-tests.yml + pre-push)."""
    direct = not include_uv_sync
    steps: list[Step] = []
    if include_uv_sync:
        steps.append(_uv_sync())
    steps.extend(
        [
            Step(
                "Environment conformance (CI profile)",
                _run_python(
                    "python",
                    "scripts/maintenance/check_environment_conformance.py",
                    "--profile",
                    "ci",
                    direct=direct,
                ),
            ),
            Step(
                "CI smoke unit tests",
                _run_python("python", "scripts/ci/run_ci_smoke_pytest.py", direct=direct),
            ),
            Step(
                "Tier boundary: agents reflection (smoke)",
                _run_python(
                    "python",
                    "scripts/maintenance/check_harness_no_getattr.py",
                    "--smoke",
                    direct=direct,
                ),
            ),
            Step(
                "Tier boundary: agents tier-3 imports",
                _run_python("python", "scripts/maintenance/check_agents_no_tier3_imports.py", direct=direct),
            ),
        ]
    )
    return tuple(steps)


def split_command_chain(command: list[str]) -> list[list[str]]:
    """Split a command list on ``&&`` tokens (no shell)."""
    segments: list[list[str]] = []
    current: list[str] = []
    for token in command:
        if token == "&&":
            if current:
                segments.append(current)
                current = []
            continue
        current.append(token)
    if current:
        segments.append(current)
    return segments


def _ci_smoke_job(include_uv_sync: bool = True) -> Job:
    return Job("ci-smoke", smoke_steps(include_uv_sync))


def _fast_push_job(include_uv_sync: bool = True) -> Job:
    return Job("push-fast", fast_steps(direct=not include_uv_sync))


def enterprise_extra_steps(*, direct: bool) -> tuple[Step, ...]:
    """Enterprise-quality governance scripts on top of smoke (local / dispatch)."""
    scripts = (
        "check_agents_vendor_imports.py",
        "check_integration_vendor_imports.py",
        "check_application_production_gates.py",
        "check_docs_domain_pairs.py",
    )
    extra = tuple(
        Step(
            f"Enterprise governance: {script}",
            _run_python("python", f"scripts/{_SCRIPT_PATHS[script]}", direct=direct),
        )
        for script in scripts
    )
    full_harness = Step(
        "Enterprise: harness getattr/setattr (full scan)",
        _run_python("python", "scripts/maintenance/check_harness_no_getattr.py", direct=direct),
    )
    return (*extra, full_harness)


def _enterprise_job(include_uv_sync: bool = True) -> Job:
    direct = not include_uv_sync
    return Job(
        "enterprise-gate",
        (*smoke_steps(include_uv_sync), *enterprise_extra_steps(direct=direct)),
    )


def _gate_tests_job() -> Job:
    return Job(
        "gate-tests",
        (
            _uv_sync(),
            Step(
                "Full unit regression gate",
                [
                    "uv",
                    "run",
                    "pytest",
                    "tests/unit",
                    "-m",
                    "gate and not no_ci",
                    # CI keeps xdist; a local (Operator mode) run follows the no-xdist rule of the test budget.
                    *(["-n", "auto"] if os.environ.get("CI") else []),
                    "-q",
                    "--tb=line",
                ],
            ),
        ),
    )


def _gate_governance_tier_job() -> Job:
    scripts = [
        "check_agents_vendor_imports.py",
        "check_capability_routing.py",
        "check_agent_step_security.py",
        "check_agent_threat_model.py",
        "check_agent_acp_close_ci.py",
        "check_contract_schema_versions.py",
        "check_acp_ci_conformance_matrix.py --scripts-only",
        "check_agent_typed_state.py",
        "check_production_chat_agent_imports.py",
        "check_integration_vendor_imports.py",
        "check_harness_no_getattr.py",
        "check_ci_gate_test_purity.py",
        "check_application_production_gates.py",
        "check_legacy_modules_removed.py",
        "check_agent_skill_resolution.py",
        "check_harness_registry_resolution.py",
        "check_agent_registry_bypass.py",
        "check_langgraph_not_required.py",
        "check_agents_no_tier3_imports.py",
        "check_docs_domain_pairs.py",
        "check_scaffold_harness_alignment.py",
        "check_plugin_catalog.py",
        "check_legacy_tool_plan_booleans.py",
    ]
    purity = scripts.index("check_ci_gate_test_purity.py")

    def _chain(names: list[str]) -> list[str]:
        command: list[str] = []
        for index, script in enumerate(names):
            if index:
                command.append("&&")
            parts = script.split()
            command.extend(["uv", "run", "python", f"scripts/{_SCRIPT_PATHS[parts[0]]}", *parts[1:]])
        return command

    broad_env = {"INTERGRAX_CI_TEST_MARKER": "gate and not no_ci"}
    return Job(
        "gate-governance-tier",
        (
            Step(
                "Install dependencies (CI minimal)",
                ["uv", "sync", "--extra", "dev-ci", "--extra", "vector-qdrant", "--frozen"],
            ),
            Step("Tier boundary and registry audits", _chain(scripts[:purity]), env=broad_env),
            # The purity audit guards the fast PR gate, which is ci_smoke (a456acf7a), not the broad marker.
            Step(
                "CI gate purity audit (ci_smoke scope)",
                _chain(scripts[purity : purity + 1]),
                env={"INTERGRAX_CI_TEST_MARKER": "ci_smoke"},
            ),
            Step("Registry and docs audits", _chain(scripts[purity + 1 :]), env=broad_env),
        ),
    )


def _gate_governance_wiring_job() -> Job:
    scripts = [
        "check_harness_capability_graph_wiring.py",
        "check_harness_observability_wiring.py",
        "check_observability_gates.py",
        "check_harness_reliability_wiring.py",
        "check_harness_security_wiring.py",
        "check_harness_guardrail_wiring.py",
        "check_harness_security_promote_gate.py",
        "check_harness_security_defense_plugins.py",
        "check_harness_encryption_policy.py",
        "check_harness_security_spine_signals.py",
        "check_harness_cost_wiring.py",
        "check_harness_evaluation_wiring.py",
    ]
    command: list[str] = []
    for index, script in enumerate(scripts):
        if index:
            command.append("&&")
        command.extend(["uv", "run", "python", f"scripts/{_SCRIPT_PATHS[script]}"])
    command.extend(["&&", "uv", "run", "intergrax", "doctor", "--ci"])
    return Job(
        "gate-governance-wiring",
        (_uv_sync(), Step("Harness wiring and observability audits", command)),
    )


def _gate_closeout_job() -> Job:
    return Job(
        "gate-closeout",
        (
            _uv_sync(),
            Step(
                "Phase V architecture closeout gate",
                ["uv", "run", "python", "scripts/release/phase_v_closeout_gate.py", "--enforce", "--enforce-l4"],
            ),
            Step(
                "Phase W-ADAPT runtime L4 closeout gate",
                [
                    "uv",
                    "run",
                    "python",
                    "scripts/release/phase_w_adapt_closeout_gate.py",
                    "--enforce-l4-runtime",
                ],
            ),
            Step(
                "Phase W-OPS operational evidence (nightly / full dispatch)",
                ["uv", "run", "python", "scripts/release/phase_w_ops_evidence.py"],
            ),
            Step(
                # The label equals the step name in the unit-tests workflow file (workflows are out of scope).
                "RAG load/soak nightly report (RAG-MAINT-02)",  # neutrality-allow: equals workflow step name
                ["uv", "run", "python", "scripts/release/rag_load_soak_report.py"],
            ),
            Step(
                "Export harness spec schemas",
                ["uv", "run", "python", "scripts/release/export_harness_spec_schemas.py"],
            ),
            Step(
                "Export capability catalog feed",
                ["uv", "run", "python", "scripts/release/export_capability_catalog_feed.py"],
            ),
        ),
    )


def _jobs_for_profile(profile: str, include_uv_sync: bool = True) -> list[Job]:
    if profile == "fast":
        return [_fast_push_job(include_uv_sync)]
    if profile == "smoke":
        return [_ci_smoke_job(include_uv_sync)]
    if profile == "enterprise":
        return [_enterprise_job(include_uv_sync)]
    if profile == "full":
        return [
            _gate_tests_job(),
            _gate_governance_tier_job(),
            _gate_governance_wiring_job(),
            _gate_closeout_job(),
        ]
    if profile == "all":
        return [_ci_smoke_job(include_uv_sync), *_jobs_for_profile("full", include_uv_sync)]
    raise ValueError(f"unsupported profile: {profile}")


def _run_step(step: Step) -> tuple[int, float]:
    env = os.environ.copy()
    env.setdefault("PYTHONUNBUFFERED", "1")
    if step.env:
        env.update(step.env)
    command = step.command
    segments = split_command_chain(command) if "&&" in command else [command]
    started = time.monotonic()
    for segment in segments:
        print(f"  $ {' '.join(segment)}", flush=True)
        completed = subprocess.run(segment, cwd=_REPO, env=env, check=False)
        if completed.returncode != 0:
            return completed.returncode, time.monotonic() - started
    return 0, time.monotonic() - started


def _run_job(job: Job) -> tuple[int, float]:
    started = time.monotonic()
    print(f"\n=== job: {job.name} ===")
    for step in job.steps:
        print(f"\n-- {step.name}")
        code, step_elapsed = _run_step(step)
        print(f"   ({step_elapsed:.1f}s)", flush=True)
        if code != 0:
            elapsed = time.monotonic() - started
            print(f"\nFAILED job={job.name} step={step.name} exit={code}")
            return code, elapsed
    elapsed = time.monotonic() - started
    print(f"\nPASSED job={job.name} ({elapsed:.1f}s)")
    return 0, elapsed


def _print_summary(results: Sequence[tuple[str, int, float]]) -> int:
    print("\n=== summary ===")
    overall = 0
    for job_name, code, elapsed in results:
        status = "PASS" if code == 0 else "FAIL"
        print(f"{status:4}  {job_name:28}  exit={code}  {elapsed:.1f}s")
        if code != 0:
            overall = code
    return overall


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Regression gate CI profiles locally (unit-tests.yml parity).")
    parser.add_argument(
        "--profile",
        choices=("fast", "smoke", "enterprise", "full", "all"),
        default="all",
        help="fast=pre-push (seconds); smoke=PR CI pytest; enterprise=smoke+governance; full=nightly.",
    )
    parser.add_argument(
        "--skip-uv-sync",
        action="store_true",
        help="Skip uv sync step (use when dependencies are already installed, e.g. GitHub Actions).",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    if str(_REPO) not in sys.path:
        sys.path.insert(0, str(_REPO))
    from scripts.governance.igx_gov.ticket import gate_profile_refusal  # noqa: PLC0415 - one refusal for every entry

    refusal = gate_profile_refusal(args.profile)
    if refusal:
        print(f"[ERROR] {refusal}", file=sys.stderr)
        return 2

    jobs = _jobs_for_profile(args.profile, include_uv_sync=not args.skip_uv_sync)
    results: list[tuple[str, int, float]] = []
    for job in jobs:
        code, elapsed = _run_job(job)
        results.append((job.name, code, elapsed))
        if code != 0:
            return _print_summary(results)

    return _print_summary(results)


if __name__ == "__main__":
    raise SystemExit(main())
