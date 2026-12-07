#!/usr/bin/env python3
# © Artur Czarnecki. All rights reserved.

"""Preflight for Cursor-allowed ``git push origin development`` (fast-forward only)."""

from __future__ import annotations

import importlib.util
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

_ALLOWED_REFS = frozenset({"development", "refs/heads/development", "HEAD:refs/heads/development", "HEAD:development"})


def _load_contract():
    path = Path(__file__).resolve().parents[1] / "governance" / "file_exchange_contract.py"
    spec = importlib.util.spec_from_file_location("igx_file_exchange_contract", path)
    if spec is None or spec.loader is None:
        raise ImportError("File Exchange contract is unavailable")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


fxc = _load_contract()
_RANGE_CHECK = Path(__file__).resolve().parents[1] / "governance" / "check_file_exchange.py"
ZERO_SHA = "0" * 40


def _truthy_env(name: str) -> bool:
    value = os.environ.get(name)
    if value is None:
        return False
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _run_git(repo: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args],
        cwd=repo,
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )


def push_target_is_allowed_development(push_tail: str) -> bool:
    """Return True when the refspec targets only ``origin`` → ``development`` (no force)."""
    tokens = push_tail.split()
    # Only the documented, single-ref form. In particular, never allow --no-verify,
    # arbitrary options, multiple refspecs, or refspecs that change the destination.
    return len(tokens) == 2 and tokens[0] == "origin" and tokens[1] in _ALLOWED_REFS


def _uv_executable() -> str | None:
    executable = shutil.which("uv")
    if executable:
        return executable
    # Match the Windows Git pre-push hook's PATH recovery without changing global PATH.
    homes = [Path.home()]
    if os.environ.get("USERPROFILE"):
        homes.append(Path(os.environ["USERPROFILE"]))
    for home in homes:
        for name in ("uv.exe", "uv"):
            candidate = home / ".local" / "bin" / name
            if candidate.is_file():
                return str(candidate)
    return None


def _child_env_with_uv(uv: str) -> dict[str, str]:
    """Copy the process environment and ensure the uv directory is visible to child gates."""
    env = os.environ.copy()
    uv_dir = str(Path(uv).resolve().parent)
    path = env.get("PATH", "")
    parts = [segment.casefold() for segment in path.split(os.pathsep) if segment]
    if uv_dir.casefold() not in parts:
        env["PATH"] = uv_dir + (os.pathsep + path if path else "")
    return env


def _run_gate(root: Path, uv: str, script: str, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [uv, "run", "--no-sync", "--project", str(root), "python", str(root / script), *args],
        cwd=root,
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=_child_env_with_uv(uv),
    )


def _hook_repository_root() -> Path:
    return Path(__file__).resolve().parents[2]


_SDD_MODULE_ORIGIN_PROBE = (
    "import importlib.util, pathlib; "
    "spec = importlib.util.find_spec('scripts.governance.igx_gov.sdd'); "
    "assert spec and spec.origin; "
    "print(pathlib.Path(spec.origin).resolve())"
)


def _verify_trusted_sdd_module_origin(host: Path, uv: str, env: dict[str, str], cwd: Path) -> str | None:
    """Return an error when publication would import SDD from outside the trusted host tree."""
    expected = (host / "scripts/governance/igx_gov/sdd.py").resolve()
    probe = subprocess.run(
        [
            uv,
            "run",
            "--no-sync",
            "--project",
            str(host),
            "python",
            "-P",
            "-c",
            _SDD_MODULE_ORIGIN_PROBE,
        ],
        cwd=cwd,
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
    )
    if probe.returncode != 0:
        detail = (probe.stderr + probe.stdout).strip()
        return f"SDD publication preflight: module origin probe failed ({detail[-400:]})"
    try:
        origin = Path(probe.stdout.strip()).resolve()
    except OSError:
        return "SDD publication preflight: module origin probe returned invalid path"
    if origin != expected:
        return f"SDD publication preflight: module origin mismatch ({origin} != {expected})"
    return None


def _run_sdd_publication_gate(execution: Path, uv: str) -> subprocess.CompletedProcess[str]:
    """Run SDD publication-check with host module origin when enrollment binds a nested repo."""
    execution = execution.resolve()
    host = _hook_repository_root().resolve()
    sdd = None
    try:
        host_str = str(host)
        if host_str not in sys.path:
            sys.path.insert(0, host_str)
        from scripts.governance.igx_gov import sdd as sdd_mod

        sdd = sdd_mod
    except (ImportError, OSError, ValueError):
        sdd = None

    if sdd is None or not sdd.is_sdd_enrolled(execution):
        return _run_gate(execution, uv, "scripts/governance/igx_gov/sdd.py", "publication-check")

    handoff = sdd.enrolled_handoff(execution)
    if handoff is None:
        return subprocess.CompletedProcess([], 1, "", "SDD publication preflight: ambiguous SDD enrollment.")

    binding = sdd.read_cursor_binding(execution, handoff)
    nested_under_host = False
    if execution != host:
        try:
            execution.relative_to(host)
            nested_under_host = True
        except ValueError:
            nested_under_host = False

    if nested_under_host:
        if binding is None:
            return subprocess.CompletedProcess(
                [],
                1,
                "",
                "SDD publication preflight: missing or invalid host enrollment binding.",
            )
        host_raw = binding.get("host_workspace_root")
        if not isinstance(host_raw, str) or not host_raw.strip():
            return subprocess.CompletedProcess([], 1, "", "SDD publication preflight: host workspace binding missing.")
        bound_host = Path(host_raw).resolve()
        exec_raw = binding.get("execution_repository")
        if not isinstance(exec_raw, str) or Path(exec_raw).resolve() != execution:
            return subprocess.CompletedProcess(
                [],
                1,
                "",
                "SDD publication preflight: execution repository binding mismatch.",
            )
        if bound_host != host:
            return subprocess.CompletedProcess(
                [],
                1,
                "",
                "SDD publication preflight: unauthorized host workspace routing.",
            )
        if not sdd._execution_repository_authorized(host, execution, handoff):
            return subprocess.CompletedProcess(
                [],
                1,
                "",
                "SDD publication preflight: unauthorized nested SDD execution.",
            )
        if not (host / "scripts/governance/igx_gov/sdd.py").is_file():
            return subprocess.CompletedProcess(
                [],
                1,
                "",
                "SDD publication preflight: trusted host module origin missing.",
            )
        env = _child_env_with_uv(uv)
        env.pop("PYTHONPATH", None)
        env.setdefault("PYTHONNOUSERSITE", "1")
        origin_error = _verify_trusted_sdd_module_origin(host, uv, env, execution)
        if origin_error:
            return subprocess.CompletedProcess([], 1, "", origin_error)
        return subprocess.run(
            [
                uv,
                "run",
                "--no-sync",
                "--project",
                host_str,
                "python",
                "-P",
                "-m",
                "scripts.governance.igx_gov.sdd",
                "publication-check",
            ],
            cwd=execution,
            check=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
        )

    return _run_gate(execution, uv, "scripts/governance/igx_gov/sdd.py", "publication-check")


def _gate_failure(name: str, result: subprocess.CompletedProcess[str]) -> str:
    details = (result.stderr + "\n" + result.stdout).strip()
    return f"{name} failed (exit {result.returncode}): {details[-1200:] or 'no diagnostic output'}"


def validate_development_push(repo: Path | None = None) -> str | None:
    """Return an error message to deny, or None when push preflight passes."""
    if os.environ.get("IGX_HOOKS", "").strip().lower() == "off":
        return None
    if _truthy_env("IGX_CURSOR_PUSH_PRECHECK_SKIP"):
        return None
    checkout = repo or Path.cwd()
    try:
        top = _run_git(checkout, "rev-parse", "--show-toplevel")
        if top.returncode != 0 or not top.stdout.strip():
            return "Cursor push preflight: cannot resolve Git checkout from the shell working directory."
        root = Path(top.stdout.strip()).resolve()
        return _validate_checkout(root)
    except (OSError, ValueError) as exc:
        return f"Cursor push preflight could not execute: {exc}"


def _validate_checkout(root: Path) -> str | None:
    sym = _run_git(root, "symbolic-ref", "HEAD")
    if sym.returncode != 0:
        return "Cannot resolve current branch (detached HEAD?)."
    branch = sym.stdout.strip()
    if branch != "refs/heads/development":
        return "Push is allowed only from branch development."

    origin = _run_git(root, "rev-parse", "origin/development")
    if origin.returncode != 0:
        return "Missing origin/development; run git fetch origin development first."
    head = _run_git(root, "rev-parse", "HEAD")
    if head.returncode != 0:
        return "Cannot resolve HEAD."

    ancestor = _run_git(root, "merge-base", "--is-ancestor", origin.stdout.strip(), head.stdout.strip())
    if ancestor.returncode != 0:
        return (
            "Local development is not a fast-forward of origin/development. "
            "Fetch and reconcile — force push is not allowed."
        )

    scope = range_error(root, origin.stdout.strip(), head.stdout.strip(), "PRODUCT")
    if scope:
        return scope
    return _validate_gates(root, origin.stdout.strip(), head.stdout.strip())


def range_error(root: Path, base: str, tip: str, expect: str | None = None) -> str | None:
    """Shared development-range verdict (same CLI the pre-push gate runs); None means accepted.

    The checker is frozen at the range base, as in the pre-push gate, so the candidate being
    published cannot weaken its own range check; only a base that predates it bootstraps.
    """
    if _run_git(root, "rev-parse", "--verify", "-q", f"{base}^{{commit}}").returncode:
        return f"Unknown range base {base}: failing closed"
    with tempfile.TemporaryDirectory(prefix="igx-fx-range-") as raw:
        tmp = Path(raw)
        checker = _trusted_range_checker(root, base, tmp)
        if checker is None:
            if _base_requires_trusted_checker(root, base):
                return f"Range base {base} lacks the trusted range checker: failing closed"
            checker = _RANGE_CHECK
        command = [sys.executable, "-E", "-s", str(checker), "--repo", str(root), "range", "--from", base, "--to", tip]
        if expect:
            command += ["--expect", expect]
        result = subprocess.run(
            command, check=False, capture_output=True, text=True, encoding="utf-8", errors="replace", cwd=tmp
        )
    if result.returncode:
        return f"File Exchange range check failed: {(result.stderr + result.stdout).strip()[-600:]}"
    prepublication = _product_prepublication_error(root, base, tip)
    if prepublication:
        return f"File Exchange prepublication check failed: {prepublication}"
    return None


def _base_requires_trusted_checker(root: Path, base: str) -> bool:
    """A base at or after the 1.5 activation (which ships the range checker) never bootstraps."""
    shown = _run_git(root, "show", f"{base}:scripts/governance/file_exchange_contract.py")
    activations = {
        line.split('"')[1]
        for line in shown.stdout.splitlines()
        if not shown.returncode and line.startswith("CONTRACT_1_5_ACTIVATION") and line.count('"') >= 2
    }
    host = _RANGE_CHECK.with_name("file_exchange_contract.py")
    host_lines = host.read_text(encoding="utf-8").splitlines() if host.is_file() else []
    activations |= {
        line.split('"')[1] for line in host_lines if line.startswith("CONTRACT_1_5_ACTIVATION") and line.count('"') >= 2
    }
    return any(
        _run_git(root, "merge-base", "--is-ancestor", activation, base).returncode == 0 for activation in activations
    )


def _trusted_range_checker(root: Path, base: str, tmp: Path) -> Path | None:
    """Materialize the range-capable checker + contract frozen at ``base`` (None if base predates it)."""
    names = ("check_file_exchange.py", "file_exchange_contract.py")
    texts: list[str] = []
    for name in names:
        shown = _run_git(root, "show", f"{base}:scripts/governance/{name}")
        if shown.returncode:
            return None
        texts.append(shown.stdout)
    if '"--from"' not in texts[0] or 'add_parser("range")' not in texts[0]:
        return None
    for name, body in zip(names, texts, strict=True):
        (tmp / name).write_text(body, encoding="utf-8", newline="\n")
    return tmp / names[0]


def _load_publication_admission():
    path = Path(__file__).resolve().parents[1] / "governance" / "file_exchange_publication_admission.py"
    spec = importlib.util.spec_from_file_location("igx_fx_publication_admission", path)
    if spec is None or spec.loader is None:
        raise ImportError("File Exchange publication admission is unavailable")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _product_prepublication_error(root: Path, base: str, tip: str) -> str | None:
    admission = _load_publication_admission()
    host = _RANGE_CHECK.parents[2]
    return admission.trusted_product_publication_admission_error(root, base, tip, host_root=host)


def artifact_kind(root: Path) -> str | None:
    """Artifact type (SPEC or REPORT) of the real ``origin/development..HEAD`` range, else None."""
    base = _run_git(root, "rev-parse", "origin/development")
    tip = _run_git(root, "rev-parse", "HEAD")
    if base.returncode or tip.returncode:
        return None
    for kind in ("REPORT", "SPEC"):
        if range_error(root, base.stdout.strip(), tip.stdout.strip(), kind) is None and (
            _run_git(root, "diff", "--name-only", f"{base.stdout.strip()}..{tip.stdout.strip()}").stdout.strip()
        ):
            return kind
    return None


def hooks_error(root: Path) -> str | None:
    """Canonical pre-push hook check; accepts the main checkout's hooksPath from a linked worktree."""
    hooks = Path(_checked_git(root, "config", "--get", "core.hooksPath"))
    common = Path(_checked_git(root, "rev-parse", "--path-format=absolute", "--git-common-dir"))
    effective = (root / hooks).resolve()
    canonical = root / ".githooks"
    if effective not in {canonical.resolve(), (common.parent / ".githooks").resolve()}:
        return "Canonical .githooks must be installed."
    # Linked worktrees can inherit the main checkout's absolute hooksPath.
    # Accept it only if the actual pre-push hook is byte-identical.
    installed = effective / "pre-push"
    expected = canonical / "pre-push"
    if not installed.is_file() or not expected.is_file() or installed.read_bytes() != expected.read_bytes():
        return "Canonical Git pre-push hook is missing or differs from the checked-out hook."
    return None


def _validate_gates(root: Path, origin_sha: str, head_sha: str) -> str | None:
    uv = _uv_executable()
    if uv is None:
        return "Cursor push preflight: uv not found on PATH or in the user .local/bin directory."
    # Use the same project environment as the actual Git pre-push hook; the hook
    # launcher itself may be a system Python without PyYAML or other dependencies.
    ref_gate = _run_gate(
        root,
        uv,
        "scripts/governance/verify_commit_ticket_refs.py",
        "--ci",
        "--mode",
        "range",
        "--rev-range",
        f"{origin_sha}..{head_sha}",
    )
    if ref_gate.returncode != 0:
        return _gate_failure("Ticket Ref gate", ref_gate)
    policy = _run_gate(root, uv, "scripts/governance/validate_policy_registry.py")
    if policy.returncode != 0:
        return _gate_failure("Policy registry validation", policy)
    sdd = _run_sdd_publication_gate(root, uv)
    if sdd.returncode != 0:
        return _gate_failure("SDD publication preflight", sdd)
    return None


def _checked_git(root: Path, *args: str) -> str:
    result = _run_git(root, *args)
    if result.returncode:
        raise ValueError(f"Git preflight failed: {' '.join(args[:2])}")
    return result.stdout.strip()


def validate_coordination_push(
    repo: Path,
    *,
    artifact: str = "REPORT",
    expected_path: str | None = None,
    allowed_roadmaps: set[str] | None = None,
    spec_commit: str | None = None,
) -> str | None:
    """Strict artifact-only fast-forward from an owned, clean checkout.

    A single new SPEC (coordinator) or matching REPORT (executor) is allowed.
    This is transport, not approval of the report's verdict or product scope.
    The existing ticket/policy/SDD checks and Git pre-push hook still apply.
    """
    try:
        if _truthy_env("IGX_CURSOR_PUSH_PRECHECK_SKIP") or os.environ.get("IGX_HOOKS", "").strip().lower() == "off":
            return "Coordination publication cannot skip preflight."
        if any(key.startswith("INTERGRAX_SKIP_") and value for key, value in os.environ.items()):
            return "Coordination publication cannot use governance skip variables."
        root = Path(_checked_git(repo, "rev-parse", "--show-toplevel")).resolve()
        _checked_git(root, "symbolic-ref", "HEAD")
        hook_problem = hooks_error(root)
        if hook_problem:
            return hook_problem
        if _checked_git(root, "status", "--porcelain"):
            return "Coordination publication checkout is not clean."
        origin = _checked_git(root, "rev-parse", "origin/development")
        head = _checked_git(root, "rev-parse", "HEAD")
        parents = _checked_git(root, "rev-list", "--parents", "-n", "1", head).split()
        if parents != [head, origin]:
            return "Coordination publication requires one non-merge commit directly on origin/development."
        delta = _checked_git(root, "diff-tree", "--no-commit-id", "--name-status", "--no-renames", "-r", head)
        if not delta.startswith("A\t") or "\n" in delta:
            return "Coordination publication must add exactly one new artifact, not modify existing files."
        path = delta[2:]
        if not fxc.artifact_path_valid(path, root) or path.rsplit("/", 1)[1] != f"{artifact}.md":
            return f"Expected exactly one new coordination {artifact}.md."
        if expected_path is not None and path != expected_path:
            return "Coordination artifact is outside the assigned task."
        if allowed_roadmaps is not None and path.split("/")[1] not in allowed_roadmaps:
            return "Coordination artifact is outside the assigned roadmap."
        tree = _checked_git(root, "ls-tree", head, "--", path)
        if not tree.startswith("100644 blob "):
            return "Coordination artifact must be a regular tracked Markdown file."
        if artifact == "REPORT":
            spec = path.removesuffix("REPORT.md") + "SPEC.md"
            history = _checked_git(root, "log", "--format=%H", origin, "--", spec).splitlines()
            if len(history) != 1 or (spec_commit is not None and history[0] != spec_commit):
                return "Matching immutable published SPEC is absent or mismatched."
            _checked_git(root, "show", f"{history[0]}:{spec}")
        scope = range_error(root, origin, head, artifact)
        if scope:
            return scope
        return _validate_gates(root, origin, head)
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        return f"Coordination publication preflight failed: {exc}"
