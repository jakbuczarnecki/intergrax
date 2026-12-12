"""T13: bind ``independent-pass:pre`` to eligible File Exchange product publication (local guards)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts" / "governance"))
import check_file_exchange as fx  # noqa: E402
from scripts.governance import file_exchange_contract as fxc  # noqa: E402

SPEC = "coordination/arch-freeze/0001-demo/SPEC.md"
FIXTURE = ROOT / "tests/unit/governance/fixtures/file_exchange/spec_v15_valid.md"


def git(repo: Path, *args: str) -> str:
    return subprocess.check_output(
        ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t", *args],
        text=True,
        encoding="utf-8",
    ).strip()


def commit(repo: Path, files: dict[str, str], message: str = "step") -> str:
    for rel, text in files.items():
        target = repo / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8", newline="\n")
        git(repo, "add", rel)
    git(repo, "commit", "-q", "-m", message)
    return git(repo, "rev-parse", "HEAD")


def write(repo: Path, rel: str, text: str) -> None:
    path = repo / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")


@pytest.fixture
def bound_world(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    root.mkdir()
    git(root, "init", "-q", "-b", "development")
    write(root, "product.py", "x = 0\n")
    commit(root, {"product.py": "x = 0\n"}, "root")
    git(root, "branch", "old")
    write(root, "product.py", "x = 1\n")
    activation = commit(root, {"product.py": "x = 1\n"}, "activation")
    monkeypatch.setattr(fxc, "CONTRACT_1_5_ACTIVATION", activation)
    write(root, "product.py", "x = 2\n")
    baseline = commit(root, {"product.py": "x = 2\n"}, "baseline")
    tree = git(root, "rev-parse", "HEAD^{tree}")
    spec_text = (
        FIXTURE.read_text(encoding="utf-8")
        .replace("{BASELINE}", baseline)
        .replace("{TREE}", tree)
        .replace("Publication mode: REPORT_ONLY", "Publication mode: DIRECT_DEVELOPMENT")
        .replace("Product write paths: NONE", "Product write paths: product.py")
        .replace(
            "Mandatory gates: ticket-governance:pre; report-publication-governance:post",
            "Mandatory gates: independent-pass:pre; ticket-governance:pre; report-publication-governance:post",
        )
    )
    spec_parent = commit(root, {SPEC: spec_text}, "spec")
    git(root, "update-ref", "refs/remotes/origin/development", spec_parent)
    return {
        "repo": root,
        "activation": activation,
        "spec_parent": spec_parent,
        "spec_text": spec_text,
        "tree_at_spec": git(root, "rev-parse", f"{spec_parent}^{{tree}}"),
    }


def witness(exit_code: int) -> dict:
    return {
        "status": "PASS",
        "command": "pytest -q",
        "exit_code": exit_code,
        "observed": "passed",
        "evidence": "log",
    }


def receipt_for(world: dict, tip: str, **override) -> dict:
    tree = git(world["repo"], "rev-parse", f"{tip}^{{tree}}")
    witnesses = {"R01": witness(0), "R02": witness(1), "CP01": witness(0)}
    base = {
        "spec_commit": world["spec_parent"],
        "spec_path": SPEC,
        "candidate": tip,
        "tree": tree,
        "executor_session": "executor-a",
        "verifier": {
            "session_id": override.get("verifier_id", "verifier-a"),
            "request_id": "req-1",
            "result": {
                "verdict": override.get("verdict", "PASS"),
                "spec_commit": world["spec_parent"],
                "candidate": tip,
                "tree": tree,
                "witnesses": witnesses,
            },
        },
    }
    if override.get("verdict") == "FAIL":
        base["verifier"]["result"]["witnesses"]["R01"]["status"] = "FAIL"
    return base


def write_receipt(world: dict, tip: str, **override) -> None:
    data = receipt_for(world, tip, **override)
    path = fx.prepublication_receipt_path(world["repo"], world["spec_parent"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8", newline="\n")


def product_commit(world: dict) -> tuple[str, str]:
    repo = world["repo"]
    base = world["spec_parent"]
    tip = commit(repo, {"product.py": "x = 9\n"}, "product")
    return base, tip


def test_missing_independent_evidence_denied(bound_world):
    base, tip = product_commit(bound_world)
    with pytest.raises(ValueError, match="Missing prepublication independent-pass evidence"):
        fx.check_range(bound_world["repo"], base, tip, "PRODUCT")


def test_verifier_fail_denied(bound_world):
    base, tip = product_commit(bound_world)
    write_receipt(bound_world, tip, verdict="FAIL")
    with pytest.raises(ValueError, match="Verifier did not return PASS"):
        fx.check_range(bound_world["repo"], base, tip, "PRODUCT")


def test_executor_self_verifier_denied(bound_world):
    base, tip = product_commit(bound_world)
    data = receipt_for(bound_world, tip)
    data["verifier"]["session_id"] = data["executor_session"]
    path = fx.prepublication_receipt_path(bound_world["repo"], bound_world["spec_parent"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="distinct verifier identity"):
        fx.check_range(bound_world["repo"], base, tip, "PRODUCT")


def test_candidate_mismatch_denied(bound_world):
    base, tip = product_commit(bound_world)
    data = receipt_for(bound_world, tip)
    data["candidate"] = "0" * 40
    path = fx.prepublication_receipt_path(bound_world["repo"], bound_world["spec_parent"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="candidate mismatch"):
        fx.check_range(bound_world["repo"], base, tip, "PRODUCT")


def test_tree_mismatch_denied(bound_world):
    base, tip = product_commit(bound_world)
    data = receipt_for(bound_world, tip)
    data["tree"] = "1" * 40
    path = fx.prepublication_receipt_path(bound_world["repo"], bound_world["spec_parent"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="tree mismatch"):
        fx.check_range(bound_world["repo"], base, tip, "PRODUCT")


def test_spec_commit_mismatch_denied(bound_world):
    base, tip = product_commit(bound_world)
    data = receipt_for(bound_world, tip)
    data["spec_commit"] = "2" * 40
    path = fx.prepublication_receipt_path(bound_world["repo"], bound_world["spec_parent"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="SPEC commit mismatch"):
        fx.check_range(bound_world["repo"], base, tip, "PRODUCT")


def test_valid_receipt_allows_product_range(bound_world):
    base, tip = product_commit(bound_world)
    write_receipt(bound_world, tip)
    assert fx.check_range(bound_world["repo"], base, tip, "PRODUCT") == "PRODUCT"


def test_tier_product_without_spec_binding_denied(bound_world):
    repo = bound_world["repo"]
    base = bound_world["spec_parent"]
    tip = commit(repo, {"intergrax/_pkg.py": "pass\n"}, "tier-product")
    with pytest.raises(ValueError, match="Unbound File Exchange product publication"):
        fx.check_range(repo, base, tip, "PRODUCT")


def test_infrastructure_product_push_without_spec_binding_allowed(tmp_path, monkeypatch):
    root = tmp_path / "infra"
    root.mkdir()
    git(root, "init", "-q", "-b", "development")
    base = commit(root, {"scripts/governance/x.py": "a\n"}, "base")
    tip = commit(root, {"scripts/governance/x.py": "b\n"}, "product")
    assert fx.check_range(root, base, tip, "PRODUCT") == "PRODUCT"


def test_spec_route_unaffected(bound_world):
    repo = bound_world["repo"]
    base = bound_world["spec_parent"]
    spec_path = "coordination/arch-freeze/0002-other/SPEC.md"
    text = bound_world["spec_text"]
    tip = commit(repo, {spec_path: text}, "new-spec")
    assert fx.check_range(repo, base, tip, "SPEC") == "SPEC"


def test_three_guards_deny_missing_prepass_consistently(bound_world, monkeypatch):
    import importlib.util

    def load(rel: str, name: str):
        spec = importlib.util.spec_from_file_location(name, ROOT / rel)
        mod = importlib.util.module_from_spec(spec)
        assert spec and spec.loader
        spec.loader.exec_module(mod)
        return mod

    base, tip = product_commit(bound_world)
    repo = bound_world["repo"]
    cursor = load("scripts/hooks/cursor_development_push.py", "t13_cursor")
    codex = load(".codex/hooks/igx_codex_guard.py", "t13_codex")
    gate = load("scripts/ci/run_push_gate.py", "t13_gate")
    for label, err in (
        ("cursor", cursor.range_error(repo, base, tip, "PRODUCT")),
        ("codex", codex._publication_helper().range_error(repo, base, tip, "PRODUCT")),
        ("gate", gate.file_exchange_error(repo, [(base, tip)])),
    ):
        assert err is not None, label
        assert "prepublication independent-pass" in err or "File Exchange" in err, (label, err)


def test_ambiguous_dual_spec_binding_fails_closed(bound_world):
    repo = bound_world["repo"]
    second = "coordination/arch-freeze/0002-other/SPEC.md"
    commit(repo, {second: bound_world["spec_text"]}, "spec-two")
    base = git(repo, "rev-parse", "HEAD")
    tip = commit(repo, {"product.py": "x = 9\n"}, "product")
    with pytest.raises(ValueError, match="Ambiguous File Exchange product task binding"):
        fx.check_range(repo, base, tip, "PRODUCT")


def test_unknown_product_path_without_spec_binding_denied(tmp_path):
    root = tmp_path / "r"
    root.mkdir()
    git(root, "init", "-q", "-b", "development")
    base = commit(root, {"readme.txt": "a\n"}, "base")
    tip = commit(root, {"readme.txt": "b\n"}, "product")
    with pytest.raises(ValueError, match="Unbound File Exchange product publication"):
        fx.check_range(root, base, tip, "PRODUCT")
