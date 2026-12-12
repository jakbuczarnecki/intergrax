#!/usr/bin/env python3
# © Artur Czarnecki. All rights reserved.

"""AFS-W2-07 (PT-E02) expected-red trial: every required gate is red on a seeded defect, green on the clean tree.

The gate inventory is read from the CI definitions (``boundary-gates.yml``, ``smoke_steps`` and the two
governance jobs of ``unit-tests.yml``), so a gate without a seed fails the trial. Each seed is applied to a
clean checkout, the gate command is run, and the tree is restored. A red result counts only when the output
names the seeded defect.

``python scripts/qualification/afs_w2_07_expected_red_trial.py`` (under ``uv run --frozen``).
"""

from __future__ import annotations

import hashlib
import json
import re
import shlex
import subprocess
import sys
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path

import yaml

_REPO = Path(__file__).resolve().parents[2]
# ``run_regression_gate_ci`` imports its siblings by bare name, as when it runs as a script.
for _entry in (_REPO, _REPO / "scripts" / "ci"):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

from scripts.ci.run_regression_gate_ci import smoke_steps  # noqa: E402
from testing_support.checkpoint import child_env  # noqa: E402

_MARK = "zz_afs_w2_07"
_TIMEOUT_SECONDS = 600


class TrialError(RuntimeError):
    """The trial cannot give a verdict (dirty tree, unclassified CI step, seed that changes nothing)."""


@dataclass(frozen=True)
class NewFile:
    path: str
    content: str


@dataclass(frozen=True)
class Edit:
    path: str
    pattern: str
    replacement: str


@dataclass(frozen=True)
class Seed:
    signature: str
    changes: tuple[NewFile | Edit, ...]


@dataclass(frozen=True)
class Gate:
    gate_id: str
    command: tuple[str, ...]
    red_command: tuple[str, ...]
    clean_command: tuple[str, ...] | None


@dataclass(frozen=True)
class RunRecord:
    command: tuple[str, ...]
    exit_code: int
    output_sha256: str
    log: str


@dataclass(frozen=True)
class GateResult:
    gate_id: str
    seeded_paths: tuple[str, ...]
    signature: str
    signature_found: bool
    red: RunRecord
    clean: RunRecord | None

    # ``clean`` is None for the two broad suites: their clean-tree run is the CI job.
    @property
    def accepted(self) -> bool:
        clean_ok = self.clean is None or self.clean.exit_code == 0
        return self.red.exit_code != 0 and self.signature_found and clean_ok


def _new(path: str, content: str, signature: str) -> Seed:
    return Seed(signature, (NewFile(path, content),))


def _edit(signature: str, *changes: Edit) -> Seed:
    return Seed(signature, changes)


def _failed(test_file: str, node: str) -> str:
    return f"FAILED {test_file}::{node}"


_ARCH = "tests/unit/architecture"
_BYPASS_TEST = "tests/unit/maintenance/test_check_agent_registry_bypass_ast.py"
_GOVERNANCE_SEED = f"tests/unit/governance/test_{_MARK}_seed.py"
_SEEDED_PROFILE = "\n\nclass ZzAfsW207Profile(BaseModel):\n    pass\n"
_FAILING_TEST = "def test_seeded_defect() -> None:\n    assert False, 'AFS-W2-07 seeded defect'\n"

SEEDS: Mapping[str, Seed] = {
    "ci-smoke/check_environment_conformance": _edit(
        "ENVIRONMENT_CONFORMANCE: FAIL",
        Edit("pyproject.toml", r'(?m)^version = "[^"]+"', 'version = "999.0.0"'),
    ),
    "ci-smoke/run_ci_smoke_pytest": _new(
        f"tests/unit/contracts/test_{_MARK}_seed.py",
        _FAILING_TEST,
        _failed(f"tests/unit/contracts/test_{_MARK}_seed.py", "test_seeded_defect"),
    ),
    "ci-smoke/check_harness_no_getattr": _new(
        f"agents/{_MARK}_seed.py",
        "def read(target: object) -> object:\n    return getattr(target, 'name')\n",
        f"agents/{_MARK}_seed.py",
    ),
    "ci-smoke/check_agents_no_tier3_imports": _new(
        f"agents/{_MARK}_seed.py", "import applications\n", f"agents/{_MARK}_seed.py"
    ),
    "boundary-gates/check_intergrax_no_applications_imports": _new(
        f"intergrax/{_MARK}_seed.py", "import applications\n", f"{_MARK}_seed.py"
    ),
    "boundary-gates/check_agents_no_tier3_imports": _new(
        f"agents/{_MARK}_seed.py", "from intergrax.applications import contracts\n", f"agents/{_MARK}_seed.py"
    ),
    "boundary-gates/check_agents_vendor_imports": _new(
        f"agents/{_MARK}_seed.py", "import openai\n", f"agents/{_MARK}_seed.py"
    ),
    "boundary-gates/check_agent_registry_bypass": _new(
        f"agents/{_MARK}_seed.py", "import intergrax.tools\n", f"agents/{_MARK}_seed.py"
    ),
    "boundary-gates/check_integration_vendor_imports": _new(
        f"intergrax/rag/{_MARK}_seed.py", "import redis\n", f"{_MARK}_seed.py"
    ),
    "boundary-gates/test_g01_seam_ledger_closed_world": _new(
        f"intergrax/{_MARK}_package/leaky.py",
        "from intergrax.applications.contracts import thing\n",
        _failed(f"{_ARCH}/test_g01_seam_ledger_closed_world.py", "test_repository_has_no_undeclared_cross_seam_import"),
    ),
    "boundary-gates/test_seam_ledger_gate": _edit(
        _failed(f"{_ARCH}/test_seam_ledger_gate.py", "test_canonical_ledger_passes_mechanical_check"),
        Edit(
            "governance/architecture/seam_ledger.yaml",
            r"validation_mechanism: intergrax/hosting/runner\.py",
            f"validation_mechanism: intergrax/hosting/{_MARK}_missing.py",
        ),
    ),
    "boundary-gates/test_closed_world_tier_gate": _new(
        f"intergrax/{_MARK}_seed.py",
        "import applications\n",
        _failed(f"{_ARCH}/test_closed_world_tier_gate.py", "test_closed_world_tier_gate_is_green_on_the_live_tree"),
    ),
    "boundary-gates/test_g01_ebh3_scan_roots": _new(
        f"testing_support/{_MARK}_seed.py",
        "import intergrax.integrations._shared\n",
        _failed(f"{_ARCH}/test_g01_ebh3_scan_roots.py", "test_no_new_private_import_outside_ebh3_roots"),
    ),
    "boundary-gates/test_ebh_3_dependency_ownership_gate": _new(
        f"intergrax/{_MARK}_seed.py",
        "import intergrax.integrations._shared\n",
        _failed(
            f"{_ARCH}/test_ebh_3_dependency_ownership_gate.py",
            "test_ebh_3_production_must_not_import_integrations_shared",
        ),
    ),
    "boundary-gates/test_rw_gates_construction_ownership": _new(
        f"intergrax/applications/{_MARK}_seed.py",
        "from intergrax.runtime.execution.agent_runtime_context import RuntimeContext\n\n\n"
        "def rogue() -> None:\n    RuntimeContext()\n",
        _failed(f"{_ARCH}/test_rw_gates_construction_ownership.py", "test_construction_ownership_is_closed_world"),
    ),
    "boundary-gates/test_g01_profile_parity": _edit(
        _failed(f"{_ARCH}/test_g01_profile_parity.py", "test_every_mirrored_profile_pair_has_a_verified_projection"),
        # The defect is a pair: one new class name in the Tier-0 and in the Tier-3 profile module.
        Edit("intergrax/contracts/host_profile_slices.py", r"\Z", _SEEDED_PROFILE),
        Edit("intergrax/applications/contracts/environment_profile/sub_profiles.py", r"\Z", _SEEDED_PROFILE),
    ),
    "boundary-gates/test_g01_direct_serving_count": _new(
        f"intergrax/applications/{_MARK}_seed.py",
        "import uvicorn\n\n\ndef serve(app: object) -> None:\n    uvicorn.run(app)\n",
        _failed(f"{_ARCH}/test_g01_direct_serving_count.py", "test_direct_serving_sites_match_the_closed_count"),
    ),
    "boundary-gates/test_g01_import_loader_prefix_check": _new(
        f"intergrax/applications/{_MARK}_seed.py",
        "import importlib\n\n\ndef load(name: str) -> object:\n    return importlib.import_module(name)\n",
        _failed(f"{_ARCH}/test_g01_import_loader_prefix_check.py", "test_every_data_driven_import_is_guarded"),
    ),
    "boundary-gates/test_check_agent_registry_bypass_ast": _edit(
        _failed(_BYPASS_TEST, "test_ast_denies_non_contract_integrations_and_tools"),
        Edit(
            "scripts/maintenance/check_agent_registry_bypass.py",
            r'_module_under_package\(module, "intergrax\.tools"\)',
            f'_module_under_package(module, "intergrax.{_MARK}")',
        ),
    ),
    "governance-fast/validate_policy_registry": _edit(
        "missing artifact",
        Edit("governance/policy-registry.yaml", r"(?m)^      - AGENTS\.md$", f"      - {_MARK}_missing.md"),
    ),
    "governance-fast/unit-governance": _new(
        _GOVERNANCE_SEED, _FAILING_TEST, _failed(_GOVERNANCE_SEED, "test_seeded_defect")
    ),
    "governance-policy-pin/verify_trusted_policy_pin": _edit(
        "pin mismatch",
        # The gate hashes the blob at HEAD, so the drift is seeded on the pin side. The digest has
        # letters only: YAML reads an all-digit value as a number, which is a different error.
        Edit(
            "governance/TRUSTED_POLICY_PIN.yaml",
            r"(governance/policy-registry\.yaml: )[0-9a-f]+",
            r"\g<1>" + "f" * 64,
        ),
    ),
}


def _run_steps(workflow: Path, job: str) -> Iterator[list[str]]:
    document = yaml.safe_load(workflow.read_text(encoding="utf-8"))
    for step in document["jobs"][job]["steps"]:
        if "run" in step:
            yield shlex.split(step["run"])


def _script_stem(tokens: list[str]) -> str | None:
    scripts = [token for token in tokens if token.startswith("scripts/") and token.endswith(".py")]
    return Path(scripts[0]).stem if len(scripts) == 1 else None


def _same(gate_id: str, command: tuple[str, ...]) -> Gate:
    return Gate(gate_id, command, command, command)


def _per_file_command(tokens: list[str], test_file: str) -> tuple[str, ...]:
    kept = [t for t in tokens if not (t.startswith("tests/") and t.endswith(".py") and t != test_file)]
    return tuple(kept)


def _workflow_gates(root: Path, workflow: str, job: str) -> Iterator[Gate]:
    for tokens in _run_steps(root / ".github/workflows" / workflow, job):
        stem = _script_stem(tokens)
        if tokens[:2] == ["uv", "sync"] or tokens[:1] == ["echo"]:
            continue
        if "pytest" in tokens:
            files = [t for t in tokens if t.startswith("tests/") and t.endswith(".py")]
            if files:
                # Red: one file of the CI step. Clean: the whole CI step.
                for test_file in files:
                    command = _per_file_command(tokens, test_file)
                    yield Gate(f"{job}/{Path(test_file).stem}", tuple(tokens), command, tuple(tokens))
                continue
            if "tests/unit/governance/" in tokens:
                # One seeded file, serially: the broad ``-n auto`` suite run belongs to CI.
                red = (*tokens[: tokens.index("pytest") + 1], _GOVERNANCE_SEED, "-q", "--tb=line")
                yield Gate(f"{job}/unit-governance", tuple(tokens), red, None)
                continue
        elif stem is not None:
            yield _same(f"{job}/{stem}", tuple(tokens))
            continue
        raise TrialError(f"unclassified CI step in {workflow}:{job}: {' '.join(tokens)}")


def gate_inventory(root: Path = _REPO) -> tuple[Gate, ...]:
    """Every required gate, read from the CI definitions."""
    gates: list[Gate] = []
    for step in smoke_steps(include_uv_sync=False):
        stem = _script_stem([Path(token).as_posix() for token in step.command[1:]])
        if stem is None:
            raise TrialError(f"unclassified ci-smoke step: {step.name}")
        command = tuple(step.command)
        if stem == "run_ci_smoke_pytest":
            # The launcher passes extra arguments to pytest: the red run selects the seeded file only.
            gates.append(Gate(f"ci-smoke/{stem}", command, (*command, "-k", _MARK), None))
        else:
            gates.append(_same(f"ci-smoke/{stem}", command))
    gates.extend(_workflow_gates(root, "boundary-gates.yml", "boundary-gates"))
    gates.extend(_workflow_gates(root, "unit-tests.yml", "governance-fast"))
    gates.extend(_workflow_gates(root, "unit-tests.yml", "governance-policy-pin"))
    return tuple(gates)


def coverage_findings(gates: tuple[Gate, ...], seeds: Mapping[str, Seed], required_checks: list[str]) -> list[str]:
    ids = {gate.gate_id for gate in gates}
    findings = [f"gate without a seed: {gate_id}" for gate_id in ids - set(seeds)]
    findings += [f"seed without a gate: {gate_id}" for gate_id in set(seeds) - ids]
    jobs = {gate_id.split("/", 1)[0] for gate_id in ids}
    findings += [f"required check not covered: {c}" for c in required_checks if c.split(" / ")[-1] not in jobs]
    return sorted(findings)


def required_checks(root: Path = _REPO) -> list[str]:
    policy = yaml.safe_load((root / "governance/merge_policy/protected_paths.yaml").read_text(encoding="utf-8"))
    return list(policy["required_checks"])


def _git(root: Path, *args: str) -> str:
    done = subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, check=True)
    return done.stdout.strip()


@contextmanager
def applied(root: Path, seed: Seed) -> Iterator[None]:
    """Apply the seeded defect and restore the tree on exit, also after an error."""
    undo: list[Callable[[], None]] = []
    try:
        for change in seed.changes:
            path = root / change.path
            if isinstance(change, NewFile):
                if path.exists():
                    raise TrialError(f"seed target already exists: {change.path}")
                missing = [parent for parent in path.parents if not parent.exists()]
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(change.content, encoding="utf-8", newline="\n")
                undo.append(_remove(root, change.path, missing))
                # Intent-to-add: gates that read ``git ls-files`` must see the seeded file.
                _git(root, "add", "--intent-to-add", "--", change.path)
            else:
                original = path.read_bytes()
                text = original.decode("utf-8")
                seeded, count = re.subn(change.pattern, change.replacement, text, count=1)
                if count != 1 or seeded == text:
                    raise TrialError(f"seed pattern does not apply: {change.path}")
                undo.append(_restore(path, original))
                path.write_bytes(seeded.encode("utf-8"))
        yield
    finally:
        for step in reversed(undo):
            step()


def _restore(path: Path, original: bytes) -> Callable[[], None]:
    def undo() -> None:
        path.write_bytes(original)

    return undo


def _remove(root: Path, relative: str, created_dirs: list[Path]) -> Callable[[], None]:
    def undo() -> None:
        _git(root, "reset", "--quiet", "--", relative)
        (root / relative).unlink()
        for directory in created_dirs:
            for cache in directory.glob("__pycache__/*"):
                cache.unlink()
            if (directory / "__pycache__").exists():
                (directory / "__pycache__").rmdir()
            directory.rmdir()

    return undo


def _run(command: tuple[str, ...], log: Path) -> tuple[RunRecord, str]:
    done = subprocess.run(
        list(command),
        cwd=_REPO,
        env=child_env(),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=_TIMEOUT_SECONDS,
    )
    log.write_bytes(done.stdout)
    record = RunRecord(command, done.returncode, hashlib.sha256(done.stdout).hexdigest(), log.name)
    return record, done.stdout.decode("utf-8", errors="replace")


def run_trial(output: Path) -> int:
    if _git(_REPO, "status", "--porcelain"):
        raise TrialError("the trial needs a clean tree")
    sha = _git(_REPO, "rev-parse", "HEAD")
    gates = gate_inventory()
    findings = coverage_findings(gates, SEEDS, required_checks())
    if findings:
        raise TrialError("; ".join(findings))
    logs = output / sha
    logs.mkdir(parents=True, exist_ok=True)

    clean_runs: dict[tuple[str, ...], RunRecord] = {}
    results: list[GateResult] = []
    for index, gate in enumerate(gates):
        clean: RunRecord | None = None
        command = gate.clean_command
        if command is not None:
            if command not in clean_runs:
                clean_runs[command] = _run(command, logs / f"{index:02d}-clean.log")[0]
            clean = clean_runs[command]
        seed = SEEDS[gate.gate_id]
        with applied(_REPO, seed):
            red, text = _run(gate.red_command, logs / f"{index:02d}-red.log")
        if _git(_REPO, "status", "--porcelain"):
            raise TrialError(f"tree not restored after {gate.gate_id}")
        found = seed.signature in text.replace("\\", "/")
        paths = tuple(change.path for change in seed.changes)
        result = GateResult(gate.gate_id, paths, seed.signature, found, red, clean)
        results.append(result)
        clean_text = "ci" if clean is None else str(clean.exit_code)
        print(f"{'OK  ' if result.accepted else 'FAIL'} {gate.gate_id} red={red.exit_code} clean={clean_text}")

    report = {
        "schema_id": "intergrax.afs_w2_07.expected_red_trial.v1",
        "source_commit_sha": sha,
        "accepted": all(result.accepted for result in results),
        "gates": [{**asdict(result), "accepted": result.accepted} for result in results],
    }
    path = logs / "report.json"
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"report: {path.relative_to(_REPO).as_posix()}")
    return 0 if report["accepted"] else 1


def main() -> int:
    try:
        return run_trial(_REPO / ".tmp" / "proof" / "afs-w2-07")
    except TrialError as exc:
        print(f"TRIAL ERROR: {exc}")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
