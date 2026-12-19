# © Artur Czarnecki. All rights reserved.

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from testing_support.checkpoint import checkpoint_active, operator_or_ci

_REPO = Path(__file__).resolve().parents[3]
_CI = _REPO / "scripts" / "ci"
OPERATOR_HEAVY_ENV = "IGX_OPERATOR_HEAVY_TESTS"
CHECKPOINT_ENV = "IGX_TEST_CHECKPOINT"  # same name as testing_support.pytest_admission.CHECKPOINT_ENV
HEAVY_PROFILES = ("enterprise", "full", "all")


def _push_touches_runtime(paths: frozenset[str]) -> bool:
    prefixes = ("intergrax/runtime/", "agents/")  # product source only: a tests-only diff never asks for smoke
    for path in paths:
        normalized = path.replace("\\", "/")
        if any(normalized.startswith(p) for p in prefixes):
            return True
    return False


def heavy_profile_refusal(profile: str, env: dict[str, str] | os._Environ[str] | None = None) -> str | None:
    """Refusal text for an enterprise or full profile outside Operator mode (CI runs them), else ``None``."""
    env = os.environ if env is None else env
    if profile not in HEAVY_PROFILES or operator_or_ci(env):
        return None
    return (
        f"prepush --profile {profile} runs whole-directory governance and gate-marker suites: Operator mode only "
        f"(CI runs them). Agents use the default profile (fast) or --profile smoke plus targeted test files. "
        f"Operator mode: set {OPERATOR_HEAVY_ENV}=1 in the process environment."
    )


def gate_profile_refusal(profile: str, env: dict[str, str] | os._Environ[str] | None = None) -> str | None:
    """Refusal text for a regression-gate profile an agent may not start directly, else ``None``.

    ``enterprise``, ``full`` and ``all`` need Operator mode or CI. ``smoke`` (the whole ci_smoke suite) is the
    checkpoint run: only through ``prepush --profile smoke`` or the push gate (they set the checkpoint variable),
    Operator mode or CI. ``fast`` runs no tests and is never refused.
    """
    env = os.environ if env is None else env
    heavy = heavy_profile_refusal(profile, env)
    if heavy or profile != "smoke" or operator_or_ci(env):
        return heavy
    if checkpoint_active(env):
        return None
    return (
        "regression gate profile smoke runs the whole ci_smoke suite: a checkpoint, started through "
        "`prepush --profile smoke` (or the push gate), not directly. Otherwise run the test files that follow from "
        f"your diff. Operator mode: set {OPERATOR_HEAVY_ENV}=1 in the process environment."
    )


def _evidence_mode(profile: str, no_reuse: bool) -> str | None:
    """``reuse`` / ``record`` for the smoke profile only (the one prepush pytest run); other profiles are unchanged."""
    from scripts.governance.igx_gov import prepush_evidence  # noqa: PLC0415

    if profile != "smoke":
        return None
    why = prepush_evidence.reuse_refusal(os.environ, no_reuse)
    if why == "CI always runs fresh":
        print(f"[INFO] prepush evidence: ran fresh, {why}")
        return None
    return "record" if why else "reuse"


def run_ticket(*, profile: str = "fast", skip_smoke: bool = False, no_reuse: bool = False) -> int:
    refusal = heavy_profile_refusal(profile)
    if refusal:
        print(f"[ERROR] {refusal}", file=sys.stderr)
        return 2
    previous = os.environ.get(CHECKPOINT_ENV)
    previous_mode = os.environ.pop("IGX_PREPUSH_EVIDENCE", None)  # never inherited: prepush decides it
    os.environ[CHECKPOINT_ENV] = "prepush"  # the gate's own pytest runs are the agreed checkpoint
    mode = _evidence_mode(profile, no_reuse)
    if mode:
        os.environ["IGX_PREPUSH_EVIDENCE"] = mode
    try:
        return _run_ticket(profile=profile, skip_smoke=skip_smoke)
    finally:
        os.environ.pop("IGX_PREPUSH_EVIDENCE", None)
        if previous_mode is not None:
            os.environ["IGX_PREPUSH_EVIDENCE"] = previous_mode
        if previous is None:
            os.environ.pop(CHECKPOINT_ENV, None)
        else:
            os.environ[CHECKPOINT_ENV] = previous


def _pytest_stage(profile: str) -> str:
    if profile == "fast":
        return "not part of the fast profile"
    if profile == "smoke":
        return "see the [evidence] line above (reused evidence or ran)"
    return "ran now (no evidence reuse for this profile)"


def _run_ticket(*, profile: str, skip_smoke: bool) -> int:
    try:
        from scripts.governance.igx_gov import sdd

        ok, detail = sdd.verify_publication_alignment(_REPO, read_remote=False)
        if detail.get("enrolled") and not ok:
            print(f"[ERROR] SDD enrolled contract invalid: {detail.get('error')}", file=sys.stderr)
            return 14
    except Exception as exc:  # noqa: BLE001
        print(f"[ERROR] SDD enrollment check failed: {exc}", file=sys.stderr)
        return 14

    registry = subprocess.run(
        [sys.executable, str(_REPO / "scripts/governance/validate_policy_registry.py")],
        cwd=_REPO,
        check=False,
    )
    if registry.returncode != 0:
        return registry.returncode

    gate_command = [
        sys.executable,
        str(_REPO / "scripts/ci/run_regression_gate_ci.py"),
        "--profile",
        profile,
    ]
    if profile == "fast":
        # Match the existing pre-push fast path: validate the active environment
        # and lock without synchronizing a venv another process may be using.
        gate_command.append("--skip-uv-sync")
    gate = subprocess.run(gate_command, cwd=_REPO, check=False)
    if gate.returncode != 0:
        return gate.returncode

    if not skip_smoke and profile == "fast":
        sys.path.insert(0, str(_CI))
        from git_changed_paths import push_paths  # noqa: E402

        if _push_touches_runtime(push_paths()):
            print(
                "[WARN] Diff touches runtime or agents source; the smoke profile is available: "
                "uv run python -m scripts.governance.igx_gov prepush --profile smoke",
                file=sys.stderr,
            )

    print(f"[INFO] prepush stages: non-pytest checks ran now; pytest: {_pytest_stage(profile)}")
    print("[INFO] igx_gov prepush: OK")
    return 0
