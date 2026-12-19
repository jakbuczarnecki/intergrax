"""S01/S02 recovery witnesses: trusted contract activation and T13 publication admission.

Every adapter (Cursor hook, Codex guard, canonical pre-push gate) must reach the same verdict
from the checker frozen at the range base; no environment variable selects the contract.
"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts" / "governance"))
import check_file_exchange as fx  # noqa: E402
from scripts.governance import file_exchange_contract as fxc  # noqa: E402
from scripts.governance import file_exchange_publication_admission as fpa  # noqa: E402

_spec = importlib.util.spec_from_file_location("fx_trusted_fixture", Path(__file__).with_name("fx_trusted_fixture.py"))
assert _spec and _spec.loader
trusted = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(trusted)

SPEC = "coordination/arch-freeze/0001-demo/SPEC.md"
SUCCESSOR = "coordination/arch-freeze/0002-successor/SPEC.md"
BACKDATED = "coordination/arch-freeze/0004-backdated/SPEC.md"
FIXTURE = ROOT / "tests/unit/governance/fixtures/file_exchange/spec_v15_valid.md"
ENV = "IGX_FILE_EXCHANGE_CONTRACT_1_5_ACTIVATION"
WEAK_CHECKER = (
    "def product_prepublication_error(*_a, **_k):\n    return None\n\n"
    "def check_product_prepublication_independent_pass(*_a, **_k):\n    return None\n"
)


def git(repo: Path, *args: str) -> str:
    return subprocess.check_output(
        ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t", *args], text=True, encoding="utf-8"
    ).strip()


def commit(repo: Path, files: dict[str, str], message: str = "step") -> str:
    for rel, text in files.items():
        target = repo / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8", newline="\n")
        git(repo, "add", rel)
    git(repo, "commit", "-q", "-m", message)
    return git(repo, "rev-parse", "HEAD")


def spec_text(baseline: str, tree: str, scope: str, *, version: str = "1.5", predecessor: str | None = None) -> str:
    text = (
        FIXTURE.read_text(encoding="utf-8")
        .replace("{BASELINE}", baseline)
        .replace("{TREE}", tree)
        .replace("Publication mode: REPORT_ONLY", "Publication mode: DIRECT_DEVELOPMENT")
        .replace("Product write paths: NONE", f"Product write paths: {scope}")
        .replace(
            "Mandatory gates: ticket-governance:pre; report-publication-governance:post",
            "Mandatory gates: independent-pass:pre; ticket-governance:pre; report-publication-governance:post",
        )
    )
    if predecessor:
        text = text.replace(f"- Predecessor: {baseline}", f"- Predecessor: {predecessor}")
    if version != "1.5":
        text = text.replace("Template version: 1.5.", f"Template version: {version}.")
    return text


def new_repo(tmp_path: Path) -> Path:
    root = tmp_path / "repo"
    root.mkdir()
    git(root, "init", "-q", "-b", "development")
    return root


@pytest.fixture
def world(tmp_path):
    """Fixture-bound trusted checker at the range base; host activation constant untouched."""
    root = new_repo(tmp_path)
    commit(root, {"product.py": "x = 0\n"}, "root")
    activation = commit(root, {"product.py": "x = 1\n"}, "activation")
    baseline = trusted.install_trusted_checker(root, activation)
    tree = git(root, "rev-parse", "HEAD^{tree}")
    scope = "product.py; scripts/governance/check_file_exchange.py"
    text = spec_text(baseline, tree, scope)
    spec_commit = commit(root, {SPEC: text}, "spec")
    return {"repo": root, "activation": activation, "baseline": baseline, "tree": tree, "spec": spec_commit}


def receipt(repo: Path, spec_commit: str, spec_path: str, tip: str, *, drop: str | None = None) -> None:
    tree = git(repo, "rev-parse", f"{tip}^{{tree}}")
    witnesses = {
        key: {"status": "PASS", "command": "pytest -q", "exit_code": code, "observed": "ok", "evidence": "log"}
        for key, code in (("R01", 0), ("R02", 1), ("CP01", 0))
    }
    if drop:
        witnesses.pop(drop)
    data = {
        "spec_commit": spec_commit,
        "spec_path": spec_path,
        "candidate": tip,
        "tree": tree,
        "executor_session": "executor-a",
        "verifier": {
            "session_id": "verifier-b",
            "request_id": "req-1",
            "result": {
                "verdict": "PASS",
                "spec_commit": spec_commit,
                "candidate": tip,
                "tree": tree,
                "witnesses": witnesses,
            },
        },
    }
    path = fx.prepublication_receipt_path(repo, spec_commit)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8", newline="\n")


def load(rel: str, name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def adapter_verdicts(repo: Path, base: str, tip: str) -> dict[str, str | None]:
    cursor = load("scripts/hooks/cursor_development_push.py", "fx_trust_cursor")
    codex = load(".codex/hooks/igx_codex_guard.py", "fx_trust_codex")
    gate = load("scripts/ci/run_push_gate.py", "fx_trust_gate")
    return {
        "cursor": cursor.range_error(repo, base, tip, "PRODUCT"),
        "codex": codex._publication_helper().range_error(repo, base, tip, "PRODUCT"),
        "gate": gate.file_exchange_error(repo, [(base, tip)]),
    }


# ---------------------------------------------------------------- S01 trusted activation


def test_contract_module_reads_no_process_environment():
    source = (ROOT / "scripts/governance/file_exchange_contract.py").read_text(encoding="utf-8")
    assert "os.environ" not in source and "getenv" not in source and ENV not in source


def test_environment_cannot_upgrade_or_downgrade_contract_in_process(tmp_path, monkeypatch):
    root = new_repo(tmp_path)
    a = commit(root, {"f": "a\n"})
    b = commit(root, {"f": "b\n"})
    c = commit(root, {"f": "c\n"})
    monkeypatch.setattr(fxc, "CONTRACT_1_5_ACTIVATION", b)
    monkeypatch.setenv(ENV, c)  # would downgrade the applicable task
    assert fxc.contract_for(root, b) == fxc.CURRENT_VERSION
    monkeypatch.setenv(ENV, a)  # would upgrade an older task
    assert fxc.contract_for(root, a) == fxc.LEGACY_VERSION


def test_environment_cannot_change_contract_of_trusted_subprocess(tmp_path):
    root = new_repo(tmp_path)
    activation = commit(root, {"product.py": "x = 1\n"}, "fixture-only activation")
    tree = git(root, "rev-parse", "HEAD^{tree}")
    spec_commit = commit(root, {SPEC: spec_text(activation, tree, "product.py")}, "spec")
    env = {**os.environ, ENV: activation}
    result = subprocess.run(
        [
            sys.executable,
            "-E",
            "-s",
            str(ROOT / "scripts/governance/check_file_exchange.py"),
            "--repo",
            str(root),
            "spec",
            SPEC,
            "--commit",
            spec_commit,
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=env,
        cwd=tmp_path,
        check=False,
    )
    # The production activation is not in this history: the 1.5 header is not admissible.
    assert result.returncode == 1, result.stdout + result.stderr
    assert "not admitted under" in result.stderr


def test_shallow_history_fails_closed(world, tmp_path, monkeypatch):
    clone = tmp_path / "shallow"
    subprocess.run(["git", "clone", "-q", "--depth", "1", "--no-local", str(world["repo"]), str(clone)], check=True)
    monkeypatch.setattr(fxc, "CONTRACT_1_5_ACTIVATION", world["activation"])
    with pytest.raises(ValueError, match="activation history is unavailable"):
        fxc.contract_for(clone, git(clone, "rev-parse", "HEAD"))


def test_managed_tree_without_activation_commit_fails_closed(world, monkeypatch):
    monkeypatch.setattr(fxc, "CONTRACT_1_5_ACTIVATION", "a" * 40)
    with pytest.raises(ValueError, match="activation history is unavailable"):
        fxc.contract_for(world["repo"], world["spec"])


def test_unmanaged_history_without_activation_stays_legacy(tmp_path, monkeypatch):
    root = new_repo(tmp_path)
    head = commit(root, {"f": "a\n"})
    monkeypatch.setattr(fxc, "CONTRACT_1_5_ACTIVATION", "a" * 40)
    assert fxc.contract_for(root, head) == fxc.LEGACY_VERSION


# ---------------------------------------------------------------- S02 admission


def test_trusted_base_copy_judges_with_its_own_contract(world):
    repo, base = world["repo"], world["spec"]
    tip = commit(repo, {"product.py": "x = 9\n"}, "product")
    receipt(repo, base, SPEC, tip)
    assert fpa.trusted_product_publication_admission_error(repo, base, tip) is None


def test_adapters_allow_valid_exact_evidence(world):
    repo, base = world["repo"], world["spec"]
    tip = commit(repo, {"product.py": "x = 9\n"}, "product")
    receipt(repo, base, SPEC, tip)
    assert adapter_verdicts(repo, base, tip) == {"cursor": None, "codex": None, "gate": None}


def test_adapters_deny_missing_evidence(world):
    repo, base = world["repo"], world["spec"]
    tip = commit(repo, {"product.py": "x = 9\n"}, "product")
    for label, error in adapter_verdicts(repo, base, tip).items():
        assert error and "Missing prepublication independent-pass evidence" in error, label


def test_adapters_deny_missing_mandatory_witness(world):
    repo, base = world["repo"], world["spec"]
    tip = commit(repo, {"product.py": "x = 9\n"}, "product")
    receipt(repo, base, SPEC, tip, drop="CP01")
    for label, error in adapter_verdicts(repo, base, tip).items():
        assert error and "witness" in error, label


def test_candidate_changed_after_verification_denied(world):
    repo, base = world["repo"], world["spec"]
    verified = commit(repo, {"product.py": "x = 9\n"}, "product")
    receipt(repo, base, SPEC, verified)
    tip = commit(repo, {"product.py": "x = 10\n"}, "changed after verification")
    for label, error in adapter_verdicts(repo, base, tip).items():
        assert error and "candidate mismatch" in error, label


def test_candidate_cannot_weaken_its_own_admission(world):
    repo, base = world["repo"], world["spec"]
    tip = commit(
        repo, {"product.py": "x = 9\n", "scripts/governance/check_file_exchange.py": WEAK_CHECKER}, "weaken admission"
    )
    for label, error in adapter_verdicts(repo, base, tip).items():
        assert error and "Missing prepublication independent-pass evidence" in error, label


def test_unbound_mixed_product_range_denied(world):
    repo, base = world["repo"], world["spec"]
    tip = commit(repo, {"product.py": "x = 9\n", "docs/unbound.md": "x\n"}, "mixed")
    receipt(repo, base, SPEC, tip)
    for label, error in adapter_verdicts(repo, base, tip).items():
        assert error and "exceeds the write scope" in error, label


def test_product_path_outside_every_spec_denied(world):
    repo, base = world["repo"], world["spec"]
    tip = commit(repo, {"docs/unbound.md": "x\n"}, "unbound")
    for label, error in adapter_verdicts(repo, base, tip).items():
        assert error and "Unbound File Exchange product publication" in error, label


def test_infrastructure_only_range_allowed(world):
    repo, base = world["repo"], world["spec"]
    tip = commit(repo, {"scripts/hooks/new_helper.py": "x = 1\n"}, "infrastructure")
    assert adapter_verdicts(repo, base, tip) == {"cursor": None, "codex": None, "gate": None}


REPORT = SPEC.replace("SPEC.md", "REPORT.md")
REPORT_TEMPLATE = ROOT / "tests/unit/governance/fixtures/file_exchange_accept/exec_REPORT.md"
LEGACY_SPEC = "coordination/arch-freeze/0003-legacy/SPEC.md"


def valid_report(repo: Path, spec_commit: str, status: str = "PARTIAL") -> str:
    """A contract-1.5 REPORT whose identity block the trusted checker accepts (non-COMPLETE status)."""
    tree = git(repo, "rev-parse", f"{spec_commit}^{{tree}}")
    return (
        REPORT_TEMPLATE.read_text(encoding="utf-8")
        .replace("{STATUS}", status)
        .replace("{SPEC_COMMIT}", spec_commit)
        .replace("{CAND}", spec_commit)
        .replace("{TREE}", tree)
        .replace(
            '"file-exchange-ci": {"status": "PENDING"}',
            '"independent-pass": {"status": "PENDING"},\n    "report-publication-governance": {"status": "PENDING"}',
        )
    )


def assert_all_denied(verdicts: dict[str, str | None], expected: str) -> None:
    for label, error in verdicts.items():
        assert error and expected in error, (label, error)


def _close_by_disjoint_successor(world: dict[str, object], predecessor: str = "AF-0001") -> str:
    """Close AF-0001 through a product-writing successor that no longer covers ``product.py``."""
    text = spec_text(world["baseline"], world["tree"], "other.py", predecessor=predecessor)
    return commit(world["repo"], {SUCCESSOR: text}, "disjoint successor")


def test_closed_spec_no_longer_binds(world):
    repo = world["repo"]
    base = _close_by_disjoint_successor(world)
    tip = commit(repo, {"product.py": "x = 9\n"}, "product after closure")
    receipt(repo, world["spec"], SPEC, tip)  # stale evidence of a closed task never re-admits product
    assert_all_denied(adapter_verdicts(repo, base, tip), "Unbound File Exchange product publication")


def test_prose_predecessor_supersedes(world):
    """Published SPECs follow the predecessor ID with prose; the leading ID still closes it."""
    repo = world["repo"]
    base = _close_by_disjoint_successor(world, f"AF-0001, {SPEC} @ {world['spec']}")
    tip = commit(repo, {"product.py": "x = 9\n"}, "product after closure")
    assert_all_denied(adapter_verdicts(repo, base, tip), "Unbound File Exchange product publication")


def test_embedded_task_id_does_not_supersede(world):
    repo = world["repo"]
    base = _close_by_disjoint_successor(world, "see AF-0001")
    tip = commit(repo, {"product.py": "x = 9\n"}, "product")
    assert_all_denied(adapter_verdicts(repo, base, tip), "Missing prepublication independent-pass evidence")


@pytest.mark.parametrize("status", ["PARTIAL", "BLOCKED"])
def test_non_complete_report_keeps_task_binding(world, status):
    repo = world["repo"]
    base = commit(repo, {REPORT: valid_report(repo, world["spec"], status)}, "non-complete report")
    tip = commit(repo, {"product.py": "x = 9\n"}, "product")
    assert_all_denied(adapter_verdicts(repo, base, tip), "Missing prepublication independent-pass evidence")
    receipt(repo, world["spec"], SPEC, tip)
    assert adapter_verdicts(repo, base, tip) == {"cursor": None, "codex": None, "gate": None}


def test_invalid_report_does_not_close_spec(world):
    repo = world["repo"]
    base = commit(repo, {REPORT: "closed\n"}, "unvalidated report")
    tip = commit(repo, {"product.py": "x = 9\n"}, "product")
    assert_all_denied(adapter_verdicts(repo, base, tip), "Missing prepublication independent-pass evidence")
    receipt(repo, world["spec"], SPEC, tip)
    assert adapter_verdicts(repo, base, tip) == {"cursor": None, "codex": None, "gate": None}


def test_report_added_in_candidate_range_does_not_close_spec(world):
    """Closure is judged at the range base: a candidate cannot close its own binding."""
    repo, base = world["repo"], world["spec"]
    tip = commit(repo, {REPORT: valid_report(repo, base), "product.py": "x = 9\n"}, "self-closing candidate")
    for label, error in adapter_verdicts(repo, base, tip).items():
        assert error, label  # the range-level mixing control denies before closure is considered


def test_infrastructure_paths_do_not_launder_product_after_closure(world):
    repo = world["repo"]
    base = _close_by_disjoint_successor(world)
    tip = commit(repo, {"scripts/hooks/new_helper.py": "x = 1\n", "product.py": "x = 9\n"}, "mixed")
    assert_all_denied(adapter_verdicts(repo, base, tip), "Unbound File Exchange product publication")


def test_non_product_successor_does_not_supersede(world):
    repo = world["repo"]
    text = spec_text(world["baseline"], world["tree"], "NONE", predecessor="AF-0001").replace(
        "Publication mode: DIRECT_DEVELOPMENT", "Publication mode: REPORT_ONLY"
    )
    base = commit(repo, {SUCCESSOR: text}, "report-only successor")
    tip = commit(repo, {"product.py": "x = 9\n"}, "product")
    assert_all_denied(adapter_verdicts(repo, base, tip), "Missing prepublication independent-pass evidence")


def _overlap_world(tmp_path: Path, legacy_scope: str = "product.py") -> dict[str, object]:
    root = new_repo(tmp_path)
    old = commit(root, {"product.py": "x = 0\n"}, "root")
    old_tree = git(root, "rev-parse", "HEAD^{tree}")
    commit(root, {LEGACY_SPEC: spec_text(old, old_tree, legacy_scope, version="1.4.2")}, "legacy spec")
    activation = commit(root, {"other.txt": "x\n"}, "activation")
    baseline = trusted.install_trusted_checker(root, activation)
    tree = git(root, "rev-parse", "HEAD^{tree}")
    spec_commit = commit(root, {SPEC: spec_text(baseline, tree, "product.py")}, "current spec")
    return {"repo": root, "spec": spec_commit}


def test_legacy_and_current_overlap_is_ambiguous(tmp_path):
    w = _overlap_world(tmp_path)
    repo = w["repo"]
    tip = commit(repo, {"product.py": "x = 9\n"}, "product")
    receipt(repo, w["spec"], SPEC, tip)
    assert_all_denied(adapter_verdicts(repo, w["spec"], tip), "Ambiguous File Exchange product task binding")


def test_invalid_report_cannot_drop_current_task_into_legacy_route(tmp_path):
    w = _overlap_world(tmp_path)
    repo = w["repo"]
    base = commit(repo, {REPORT: "closed\n"}, "unvalidated report")
    tip = commit(repo, {"product.py": "x = 9\n"}, "product")
    assert_all_denied(adapter_verdicts(repo, base, tip), "Ambiguous File Exchange product task binding")


def test_partial_report_cannot_drop_current_task_into_legacy_route(tmp_path):
    w = _overlap_world(tmp_path)
    repo = w["repo"]
    base = commit(repo, {REPORT: valid_report(repo, w["spec"])}, "partial report")
    tip = commit(repo, {"product.py": "x = 9\n"}, "product")
    assert_all_denied(adapter_verdicts(repo, base, tip), "Ambiguous File Exchange product task binding")


def test_closed_current_task_does_not_reopen_legacy_route(tmp_path):
    """A 1.5 task that once owned the path keeps the legacy SPEC from admitting it without evidence."""
    w = _overlap_world(tmp_path)
    repo = w["repo"]
    baseline = git(repo, "rev-parse", f"{w['spec']}^")
    tree = git(repo, "rev-parse", f"{baseline}^{{tree}}")
    text = spec_text(baseline, tree, "other.py", predecessor="AF-0001")
    base = commit(repo, {SUCCESSOR: text}, "disjoint successor")
    tip = commit(repo, {"product.py": "x = 9\n"}, "product")
    assert_all_denied(adapter_verdicts(repo, base, tip), "Legacy route of")


def test_superseded_spec_yields_to_its_successor(world):
    repo = world["repo"]
    text = spec_text(world["baseline"], world["tree"], "product.py", predecessor="AF-0001")
    base = commit(repo, {SUCCESSOR: text}, "successor")
    tip = commit(repo, {"product.py": "x = 9\n"}, "product")
    receipt(repo, world["spec"], SPEC, tip)  # evidence of the superseded task is not reassigned
    assert_all_denied(adapter_verdicts(repo, base, tip), "Missing prepublication independent-pass evidence")
    receipt(repo, base, SUCCESSOR, tip)
    assert adapter_verdicts(repo, base, tip) == {"cursor": None, "codex": None, "gate": None}


def test_active_legacy_task_route_preserved(tmp_path):
    root = new_repo(tmp_path)
    old = commit(root, {"product.py": "x = 0\n"}, "root")
    tree = git(root, "rev-parse", "HEAD^{tree}")
    commit(root, {SPEC: spec_text(old, tree, "product.py", version="1.4.2")}, "legacy spec")
    activation = commit(root, {"other.txt": "x\n"}, "activation")
    base = trusted.install_trusted_checker(root, activation)
    tip = commit(root, {"product.py": "x = 9\n"}, "legacy product")
    assert adapter_verdicts(root, base, tip) == {"cursor": None, "codex": None, "gate": None}


def test_bound_current_task_without_prepass_gate_denied(tmp_path):
    root = new_repo(tmp_path)
    commit(root, {"product.py": "x = 0\n"}, "root")
    activation = commit(root, {"product.py": "x = 1\n"}, "activation")
    baseline = trusted.install_trusted_checker(root, activation)
    tree = git(root, "rev-parse", "HEAD^{tree}")
    text = spec_text(baseline, tree, "product.py").replace("independent-pass:pre; ", "")
    base = commit(root, {SPEC: text}, "spec without prepass")
    tip = commit(root, {"product.py": "x = 9\n"}, "product")
    assert_all_denied(adapter_verdicts(root, base, tip), "does not declare independent-pass:pre")


def test_host_contract_fails_closed_in_managed_fixture_history(world):
    """Without the trusted base copy, the host contract cannot prove activation: fail closed, never legacy."""
    repo, base = world["repo"], world["spec"]
    tip = commit(repo, {"product.py": "x = 9\n"}, "product")
    with pytest.raises(ValueError, match="activation history is unavailable"):
        fx.check_product_prepublication_independent_pass(repo, base, tip, [("M", "product.py")], "PRODUCT")


# ---------------------------------------------------------------- binding is judged at the base


def _edit_and_revert(repo: Path, spec_path: str) -> None:
    original = (repo / spec_path).read_text(encoding="utf-8")
    commit(repo, {spec_path: original + "\nedited\n"}, "edit spec")
    commit(repo, {spec_path: original}, "revert spec")


def test_edit_and_revert_cannot_collapse_ambiguity_into_legacy_route(tmp_path):
    w = _overlap_world(tmp_path)
    repo, base = w["repo"], w["spec"]
    _edit_and_revert(repo, SPEC)
    tip = commit(repo, {"product.py": "x = 9\n"}, "product")
    assert_all_denied(adapter_verdicts(repo, base, tip), "Ambiguous File Exchange product task binding")


def test_edit_and_revert_cannot_unbind_infrastructure_scope(world):
    repo, base = world["repo"], world["spec"]
    _edit_and_revert(repo, SPEC)
    tip = commit(repo, {"scripts/governance/check_file_exchange.py": "# weakened\n"}, "infra in scope")
    assert_all_denied(adapter_verdicts(repo, base, tip), "Missing prepublication independent-pass evidence")


def test_extra_out_of_scope_path_does_not_drop_binding(world):
    repo, base = world["repo"], world["spec"]
    files = {"scripts/governance/check_file_exchange.py": "# weakened\n", "scripts/hooks/new_helper.py": "x = 1\n"}
    tip = commit(repo, files, "in-scope plus extra infrastructure")
    receipt(repo, base, SPEC, tip)
    assert_all_denied(adapter_verdicts(repo, base, tip), "exceeds the write scope")


def test_partial_overlap_keeps_both_bindings(tmp_path):
    w = _overlap_world(tmp_path, legacy_scope="product.py; other.py")
    repo, base = w["repo"], w["spec"]
    tip = commit(repo, {"product.py": "x = 9\n", "other.py": "y = 1\n"}, "touch both scopes")
    receipt(repo, base, SPEC, tip)
    assert_all_denied(adapter_verdicts(repo, base, tip), "Ambiguous File Exchange product task binding")


def test_unreadable_current_spec_fails_closed(tmp_path):
    root = new_repo(tmp_path)
    commit(root, {"product.py": "x = 0\n"}, "root")
    activation = commit(root, {"product.py": "x = 1\n"}, "activation")
    baseline = trusted.install_trusted_checker(root, activation)
    tree = git(root, "rev-parse", "HEAD^{tree}")
    text = spec_text(baseline, tree, "product.py").replace("- Product write paths: product.py\n", "")
    assert "Product write paths" not in text
    base = commit(root, {SPEC: text}, "spec without write scope")
    tip = commit(root, {"product.py": "x = 9\n"}, "product")
    assert_all_denied(adapter_verdicts(root, base, tip), "Unreadable write scope")


def test_receipt_location_ignores_environment(world, monkeypatch):
    monkeypatch.setenv("IGX_FILE_EXCHANGE_PREPUBLICATION_RECEIPT", str(world["repo"] / "elsewhere.json"))
    expected = world["repo"] / ".tmp" / "file_exchange" / "prepublication" / f"{world['spec']}.json"
    assert fx.prepublication_receipt_path(world["repo"], world["spec"]) == expected


def test_single_file_infrastructure_entries_match_exactly():
    assert fxc.paths_explicit_sdd_infrastructure({"coordination/README.md"})
    assert not fxc.paths_explicit_sdd_infrastructure({"coordination/README.md_x.py"})
    assert fxc.paths_explicit_sdd_infrastructure({"scripts/hooks/any.py"})


def test_backdated_legacy_spec_merged_after_activation_denied(world):
    """A side branch cut before activation cannot introduce a SPEC that takes the legacy route."""
    repo = world["repo"]
    root_commit = git(repo, "rev-list", "--max-parents=0", "HEAD")
    root_tree = git(repo, "rev-parse", f"{root_commit}^{{tree}}")
    git(repo, "checkout", "-q", "-b", "backdated", root_commit)
    commit(repo, {BACKDATED: spec_text(root_commit, root_tree, "late.py", version="1.4.2")}, "backdated spec")
    git(repo, "checkout", "-q", "development")
    git(repo, "merge", "-q", "--no-ff", "-m", "merge backdated", "backdated")
    base = git(repo, "rev-parse", "HEAD")
    tip = commit(repo, {"late.py": "x = 1\n"}, "product under backdated spec")
    assert_all_denied(adapter_verdicts(repo, base, tip), "was not published before contract 1.5 activation")


def test_local_routes_do_not_bootstrap_after_checker_removal(world):
    """Once the base descends from activation, a missing range checker fails closed instead of bootstrapping."""
    repo = world["repo"]
    git(repo, "rm", "-q", "scripts/governance/check_file_exchange.py")
    git(repo, "commit", "-q", "-m", "drop checker")
    base = git(repo, "rev-parse", "HEAD")
    tip = commit(repo, {"product.py": "x = 9\n"}, "product")
    receipt(repo, world["spec"], SPEC, tip)
    verdicts = adapter_verdicts(repo, base, tip)
    for label in ("cursor", "codex"):
        assert verdicts[label] and "lacks the trusted range checker" in verdicts[label], (label, verdicts[label])
