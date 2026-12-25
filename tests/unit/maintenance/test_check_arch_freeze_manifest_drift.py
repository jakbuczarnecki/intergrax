# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.
"""Contract of the freeze manifest generator and drift gate (T-AF2-MANIFESTS, T-IGX-052-B Part A)."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml

pytestmark = [pytest.mark.unit, pytest.mark.gate]

_ROOT = Path(__file__).resolve().parents[3]
_SCRIPT = _ROOT / "scripts" / "maintenance" / "check_arch_freeze_manifest_drift.py"
_WORKFLOW = _ROOT / ".github" / "workflows" / "arch-freeze-manifest-drift.yml"
_QUAL = "docs/project/maintainers/qualification"
_LADDER = f"{_QUAL}/ARCH_FREEZE_SHA_LADDER.md"
_MANIFESTS = f"{_QUAL}/arch_freeze_program/manifests"
_FINALS = ("layer_manifest.json", "contract_manifest.json", "ownership_manifest.json", "composition_manifest.json")
_INDEX = "FINAL_INDEX.json"
_OTHER_SHA = "0" * 40

_FIXTURE = {
    "intergrax/__init__.py": "",
    "intergrax/runtime/engine.py": "import json\n",
    "intergrax/contracts/ports.py": "class Port:\n    pass\n",
    "intergrax/integrations/contracts/base.py": 'class IntegrationCategory:\n    CACHE = "cache"\n',
    "scripts/maintenance/check_intergrax_no_applications_imports.py": (
        'SCAN_ROOTS = (REPO_ROOT / "agents", REPO_ROOT / "intergrax" / "runtime")\n'
    ),
    "tests/qualification/prod_q/_prod_q_r1_r7_q_p1_strict_reachability.py": "STRICT_PRODUCTION_ROOTS: tuple = ()\n",
    "tests/qualification/config_x/_config_x_concern_inventory.py": "",
    "tests/qualification/ebh_5/_runtime_platform_concerns.py": "",
    "tests/qualification/ebh_5/_fixed_substrate_registry.py": "",
    f"{_QUAL}/PDC_TO_ARCH_FREEZE_RESIDUAL_QUALIFICATION.md": "## 2. Table A\n\n## 3. Table B\n",
    f"{_QUAL}/ARCH_FREEZE_FRZ_ACCEPTANCE_MATRIX.md": "# Matrix\n",
}


def _env(tmp: Path) -> dict[str, str]:
    env = {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}
    empty = tmp / "empty.gitconfig"
    empty.touch()
    env.update(
        GIT_CONFIG_GLOBAL=str(empty),
        GIT_CONFIG_NOSYSTEM="1",
        GIT_AUTHOR_NAME="fixture",
        GIT_AUTHOR_EMAIL="fixture@example.invalid",
        GIT_COMMITTER_NAME="fixture",
        GIT_COMMITTER_EMAIL="fixture@example.invalid",
    )
    return env


class _Repo:
    def __init__(self, tmp: Path) -> None:
        self.env = _env(tmp)
        self.root = tmp / "repo"
        for rel, text in _FIXTURE.items():
            self.write(rel, text)
        self.set_g2("NOT SET")
        self.git("init", "-q")
        self.commit()

    def git(self, *args: str) -> str:
        done = subprocess.run(
            ["git", "-C", str(self.root), *args], check=True, capture_output=True, text=True, env=self.env
        )
        return done.stdout.strip()

    def write(self, rel: str, text: str) -> None:
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(text.encode("utf-8"))

    def commit(self) -> str:
        self.git("add", "-A")
        self.git("commit", "-q", "--allow-empty", "-m", "fixture")
        return self.git("rev-parse", "HEAD")

    def set_g2(self, value: str) -> None:
        self.write(_LADDER, f"| Field | SHA | Status |\n| --- | --- | --- |\n| G2 | {value} | fixture |\n")

    def run(self, *args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run([sys.executable, "-I", str(_SCRIPT), *args], capture_output=True, text=True, env=self.env)

    def check(self) -> subprocess.CompletedProcess[str]:
        return self.run("check", "--root", str(self.root))

    def final(self, name: str) -> Path:
        return self.root / _MANIFESTS / name

    def write_index(self, g2: str) -> None:
        files = {name: hashlib.sha256(self.final(name).read_bytes()).hexdigest() for name in _FINALS}
        index = {"schema": "af2.manifest.final-index.v1", "g2_commit": g2, "files": files}
        self.write(f"{_MANIFESTS}/{_INDEX}", json.dumps(index, indent=1, sort_keys=True) + "\n")

    def publish_finals(self) -> str:
        """Record the current HEAD as G2, generate the finals from it and commit them with the index."""
        g2 = self.git("rev-parse", "HEAD")
        done = self.run("generate", "--root", str(self.root), "--out", str(self.root / _MANIFESTS))
        assert done.returncode == 0, done.stdout + done.stderr
        for name in _FINALS:
            # Keeps the fixture buildable against a generator that writes nothing.
            if not self.final(name).is_file():
                self.write(f"{_MANIFESTS}/{name}", "{}\n")
        self.set_g2(g2)
        self.write_index(g2)
        self.commit()
        return g2

    def snapshot(self) -> dict[str, bytes]:
        return {
            path.relative_to(self.root).as_posix(): path.read_bytes()
            for path in self.root.rglob("*")
            if path.is_file() and ".git" not in path.parts
        }


@pytest.fixture
def repo(tmp_path: Path) -> _Repo:
    return _Repo(tmp_path)


def _assert_fails(done: subprocess.CompletedProcess[str], reason: str) -> None:
    assert done.returncode == 1, done.stdout + done.stderr
    assert "FAIL" in done.stdout
    assert reason in done.stdout


def _assert_passes(done: subprocess.CompletedProcess[str], state: str) -> None:
    assert done.returncode == 0, done.stdout + done.stderr
    assert done.stdout.startswith(state), done.stdout


def test_seeded_drift_is_rejected(repo: _Repo) -> None:
    repo.publish_finals()
    assert repo.check().returncode == 0
    repo.write("intergrax/runtime/engine.py", "import json\nimport applications.demo\n")
    repo.commit()
    done = repo.check()
    assert done.returncode == 1, done.stdout + done.stderr
    assert "layer_manifest.json" in done.stdout


def test_g2_not_set_without_finals_is_inactive(repo: _Repo) -> None:
    _assert_passes(repo.check(), "INACTIVE")


def test_g2_set_without_finals_is_pending(repo: _Repo) -> None:
    repo.set_g2(repo.git("rev-parse", "HEAD"))
    repo.commit()
    _assert_passes(repo.check(), "PENDING")


@pytest.mark.parametrize("shape", ["index_only", "missing_final", "finals_without_index"])
def test_partial_finals_fail(repo: _Repo, shape: str) -> None:
    repo.publish_finals()
    doomed = {
        "index_only": _FINALS,
        "missing_final": _FINALS[:1],
        "finals_without_index": (_INDEX,),
    }[shape]
    for name in doomed:
        repo.final(name).unlink()
    repo.commit()
    _assert_fails(repo.check(), "missing")


@pytest.mark.parametrize("value", ["abc123", "SET", ""])
def test_malformed_ladder_fails(repo: _Repo, value: str) -> None:
    repo.set_g2(value)
    repo.commit()
    _assert_fails(repo.check(), "ladder")


@pytest.mark.parametrize("text", ["not json\n", "[]\n", '{"schema": "other"}\n'])
def test_malformed_index_fails(repo: _Repo, text: str) -> None:
    repo.publish_finals()
    repo.write(f"{_MANIFESTS}/{_INDEX}", text)
    repo.commit()
    _assert_fails(repo.check(), "index")


def test_finals_while_g2_not_set_fail(repo: _Repo) -> None:
    repo.publish_finals()
    repo.set_g2("NOT SET")
    repo.commit()
    _assert_fails(repo.check(), "NOT SET")


def test_provenance_not_pinning_g2_fails(repo: _Repo) -> None:
    repo.publish_finals()
    repo.set_g2(_OTHER_SHA)
    repo.write_index(_OTHER_SHA)
    repo.commit()
    _assert_fails(repo.check(), "provenance")


def test_index_hash_mismatch_fails(repo: _Repo) -> None:
    repo.publish_finals()
    path = repo.final(_FINALS[0])
    document: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    document["provenance"]["generator_sha256"] = "f" * 64
    path.write_bytes((json.dumps(document) + "\n").encode("utf-8"))
    repo.commit()
    _assert_fails(repo.check(), "hash")


def test_matching_finals_pass(repo: _Repo) -> None:
    repo.publish_finals()
    path = repo.final(_FINALS[1])
    path.write_bytes(path.read_bytes().replace(b"\n", b"\r\n"))
    _assert_passes(repo.check(), "OK")


def test_generate_is_deterministic(repo: _Repo, tmp_path: Path) -> None:
    outputs = []
    for label in ("one", "two"):
        out = tmp_path / label
        done = repo.run("generate", "--root", str(repo.root), "--out", str(out))
        assert done.returncode == 0, done.stdout + done.stderr
        outputs.append({path.name: path.read_bytes() for path in out.iterdir()})
        # Only the committed tree counts: the second run must not see this file.
        repo.write("intergrax/untracked.py", "import applications.demo\n")
    assert sorted(outputs[0]) == sorted((*_FINALS, "FINAL_SUMMARY.md"))
    assert outputs[0] == outputs[1]
    assert all(b"\r" not in data and b"DRAFT" not in data for data in outputs[0].values())
    layer = json.loads(outputs[0]["layer_manifest.json"])
    assert layer["meta"]["status"] == "FINAL"
    assert layer["provenance"]["baseline_commit"] == repo.git("rev-parse", "HEAD")


def test_fixed_substrate_names_the_surfaces_of_its_concern_records(repo: _Repo, tmp_path: Path) -> None:
    repo.write(
        "tests/qualification/ebh_5/_runtime_platform_concerns.py",
        "def _row(concern_id, *, vendor_path):\n"
        "    return VendorBackendConcernRecord(concern_id=concern_id, vendor_code_location=vendor_path)\n"
        'ROWS = (_row("a.store", vendor_path="intergrax/runtime/engine.py"),)\n',
    )
    repo.write(
        "tests/qualification/ebh_5/_fixed_substrate_registry.py",
        'RECORD = FixedSubstrateDecisionRecord(substrate_id="s", scope_paths="intergrax/agents/*sqlite*",\n'
        '    inventory_concern_ids=("a.store", "a.unknown"))\n',
    )
    repo.commit()
    out = tmp_path / "out"
    done = repo.run("generate", "--root", str(repo.root), "--out", str(out))
    assert done.returncode == 0, done.stdout + done.stderr
    ownership = json.loads((out / "ownership_manifest.json").read_text(encoding="utf-8"))
    (record,) = ownership["fixed_substrate_decisions"]
    assert record["scope_paths_checked"] == [{"path": "intergrax/agents/*sqlite*", "exists_at_baseline": False}]
    assert record["inventory_concern_surfaces"] == [
        {"concern_id": "a.store", "path": "intergrax/runtime/engine.py", "exists_at_baseline": True},
        {"concern_id": "a.unknown", "surface": "no concern record"},
    ]
    # The unmatched glob, and the factory path of the fixture's one integration row.
    assert ownership["counts"]["paths_checked_missing"] == 2


def test_check_never_writes(repo: _Repo) -> None:
    repo.publish_finals()
    repo.write("intergrax/runtime/engine.py", "import applications.demo\n")
    repo.commit()
    before = repo.snapshot()
    _assert_fails(repo.check(), "layer_manifest.json")
    assert repo.snapshot() == before


def test_workflow_contract() -> None:
    assert _WORKFLOW.is_file(), "drift gate workflow is missing"
    data = yaml.safe_load(_WORKFLOW.read_text(encoding="utf-8"))
    name = "arch-freeze-manifest-drift"
    assert data["name"] == name
    assert list(data["jobs"]) == [name]
    # YAML 1.1 reads a bare `on` key as the boolean True.
    triggers = data["on"] if "on" in data else data[True]
    assert set(triggers) == {"pull_request", "push"}
    assert not triggers["pull_request"], "pull_request trigger must be unfiltered"
    assert triggers["push"] == {"branches": ["main", "development"]}
    assert data["permissions"] == {"contents": "read"}
    job = data["jobs"][name]
    assert not {"if", "env", "permissions", "continue-on-error"} & set(job)
    steps = job["steps"]
    assert not any({"if", "env", "continue-on-error"} & set(step) for step in steps)
    assert steps[0]["with"] == {"fetch-depth": 0}
    commands = [str(step["run"]).strip() for step in steps if "run" in step]
    assert commands == [
        "uv sync --extra dev-ci --frozen",
        "uv run --frozen python scripts/maintenance/check_arch_freeze_manifest_drift.py check --root .",
    ]
    # Reference workflow: held-path-freeze.yml is the tracked, active governance workflow whose only
    # actions are checkout and setup-uv, the same two actions this gate uses (ticket-governance.yml was
    # removed by PR #1346). Other workflows add actions or pin an older setup-uv, so they are not a
    # like-for-like reference.
    pins = (_ROOT / ".github" / "workflows" / "held-path-freeze.yml").read_text(encoding="utf-8")
    shared = _uses(yaml.safe_load(pins)["jobs"]["held-path-freeze"]["steps"])
    assert _uses(steps) == shared


def _uses(steps: list[dict]) -> set[str]:
    return {step["uses"] for step in steps if "uses" in step}


def test_workflow_pin_comparison_detects_a_changed_pin() -> None:
    reference = yaml.safe_load((_ROOT / ".github" / "workflows" / "held-path-freeze.yml").read_text(encoding="utf-8"))[
        "jobs"
    ]["held-path-freeze"]["steps"]
    drift = yaml.safe_load(_WORKFLOW.read_text(encoding="utf-8"))["jobs"]["arch-freeze-manifest-drift"]["steps"]
    assert _uses(drift) == _uses(reference)
    changed = [dict(step) for step in drift]
    for step in changed:
        if str(step.get("uses", "")).startswith("astral-sh/setup-uv@"):
            step["uses"] = "astral-sh/setup-uv@" + "0" * 40
    assert _uses(changed) != _uses(reference)


def _residual(trigger: str | None) -> str:
    """Two scoped Table A rows; ``trigger`` adds a later fact for the first one."""
    scoped = "DS-EXC disposition: ACCEPTABLE_SCOPED_WITH_EVIDENCE. Scoped."
    rows = "".join(
        f"| {row_id} | r | intergrax/runtime/engine.py. | c | s | p | {scoped} | n | d | o | w | a | f |\n"
        for row_id in ("EX-T-01", "EX-T-02")
    )
    text = f"## 2. Table A\n\n{rows}\n## 3. Table B\n"
    if trigger is not None:
        text += f"\n## Facts at M3 (fixture)\n\n| EX-T-01 | {trigger} | Composed opt-in. | src | test |\n"
    return text


_RESIDUAL_REL = f"{_QUAL}/PDC_TO_ARCH_FREEZE_RESIDUAL_QUALIFICATION.md"


def _composition(repo: _Repo, out: Path) -> dict[str, Any]:
    done = repo.run("generate", "--root", str(repo.root), "--out", str(out))
    assert done.returncode == 0, done.stdout + done.stderr
    return json.loads((out / "composition_manifest.json").read_text(encoding="utf-8"))


def test_occurred_trigger_is_stated_instead_of_not_composed(repo: _Repo, tmp_path: Path) -> None:
    repo.write(_RESIDUAL_REL, _residual("yes"))
    repo.commit()
    manifest = _composition(repo, tmp_path / "one")
    assert manifest["not_composed"] == []
    assert [e["id"] for e in manifest["non_composition_not_proven"]] == ["EX-T-02"]
    (entry,) = manifest["reopen_trigger_occurred"]
    assert entry["id"] == "EX-T-01"
    assert entry["later_fact"]["fact_quoted"] == "Composed opt-in."
    assert "section 'Facts at M3 (fixture)', table row EX-T-01" in entry["later_fact"]["fact_source"]
    assert _composition(repo, tmp_path / "two") == manifest


@pytest.mark.parametrize("trigger", [None, "no"])
def test_scoped_row_without_declared_gate_is_not_marked(repo: _Repo, tmp_path: Path, trigger: str | None) -> None:
    repo.write(_RESIDUAL_REL, _residual(trigger))
    repo.commit()
    manifest = _composition(repo, tmp_path / "out")
    assert manifest["not_composed"] == []
    assert [e["id"] for e in manifest["non_composition_not_proven"]] == ["EX-T-01", "EX-T-02"]
    for entry in manifest["non_composition_not_proven"]:
        assert entry["mark"] == "NONE (non-composition not proven)"
        assert entry["non_composition_gate"].startswith("PENDING")
        assert f"Table A row {entry['id']}" in entry["source"]
        assert "mark_covers" not in entry
    assert manifest["reopen_trigger_occurred"] == []
    summary = (tmp_path / "out" / "FINAL_SUMMARY.md").read_text(encoding="utf-8")
    assert "NOT_COMPOSED entries (each with a declared non-composition gate): 0" in summary
    assert "non-composition not proven (no declared gate): 2" in summary


def test_gated_row_states_the_symbols_its_mark_covers(repo: _Repo, tmp_path: Path) -> None:
    repo.write(_RESIDUAL_REL, _residual("see block").replace("Composed opt-in.", "See the dedicated block below."))
    repo.write(
        _RESIDUAL_REL,
        (repo.root / _RESIDUAL_REL).read_text(encoding="utf-8") + "\n- Spill (EX-T-01, R1): inert.\n",
    )
    repo.write(
        "scripts/gates/not_composed_declarations.py",
        'DECLARATIONS: dict = {"EX-T-01": (Entry(KIND_METHOD, "stop", ("x.py",), owner="Engine"),)}\n',
    )
    repo.commit()
    manifest = _composition(repo, tmp_path / "out")
    (first,) = manifest["not_composed"]
    assert first["mark"] == "NOT_COMPOSED"
    assert [e["id"] for e in manifest["non_composition_not_proven"]] == ["EX-T-02"]
    summary = (tmp_path / "out" / "FINAL_SUMMARY.md").read_text(encoding="utf-8")
    assert "NOT_COMPOSED entries (each with a declared non-composition gate): 1" in summary
    assert "non-composition not proven (no declared gate): 1" in summary
    assert first["mark_covers"] == ["Engine.stop"]
    assert first["later_fact"]["fact_quoted"] == "Spill (EX-T-01, R1): inert."
    assert "check_not_composed_reachability.py" in first["non_composition_gate"]


@pytest.mark.parametrize("trigger", ["ambiguous", "yes (key only)", "see block"])
def test_unknown_later_value_fails_closed(repo: _Repo, tmp_path: Path, trigger: str) -> None:
    repo.write(_RESIDUAL_REL, _residual(trigger))
    repo.commit()
    done = repo.run("generate", "--root", str(repo.root), "--out", str(tmp_path / "out"))
    _assert_fails(done, "cannot classify EX-T-01")


def test_pointer_without_later_fact_fails_closed(repo: _Repo, tmp_path: Path) -> None:
    repo.write(_RESIDUAL_REL, _residual(None).replace("| f |", "| facts differ at M3 |"))
    repo.commit()
    done = repo.run("generate", "--root", str(repo.root), "--out", str(tmp_path / "out"))
    _assert_fails(done, "does not state")
