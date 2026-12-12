# © Artur Czarnecki. All rights reserved.
"""Shared File Exchange contract tests (roadmap T01, T02, T03, T10, T11, T15)."""

from __future__ import annotations

import ast
import copy
import json
import subprocess
from pathlib import Path

import pytest
from intergrax.utils.attribute_access import optional as optional_attr
from scripts.governance import check_file_exchange as fx
from scripts.governance import file_exchange_contract as fxc

FIXTURES = Path(__file__).parent / "fixtures" / "file_exchange"
SPEC = "coordination/arch-freeze/0001-proof/SPEC.md"
REPORT = SPEC.replace("SPEC.md", "REPORT.md")
LEGACY_SPEC = "coordination/arch-freeze/0002-old/SPEC.md"
LEGACY_REPORT = LEGACY_SPEC.replace("SPEC.md", "REPORT.md")


def fixture(name: str) -> str:
    return (FIXTURES / name).read_text(encoding="utf-8")


def run_git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), "-c", "user.name=Test", "-c", "user.email=test@example.invalid", *args],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def commit(repo: Path, message: str = "test") -> str:
    run_git(repo, "add", ".")
    run_git(repo, "commit", "-qm", message)
    return run_git(repo, "rev-parse", "HEAD")


def write(repo: Path, rel: str, text: str) -> None:
    target = repo / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding="utf-8", newline="\n")


class World:
    """Throwaway repo: root -> (old side branch) ; root -> activation -> baseline."""

    def __init__(self, repo: Path) -> None:
        self.repo = repo
        run_git(repo, "init", "-q")
        write(repo, "product.py", "x = 0\n")
        self.root = commit(repo, "root")
        self.main = run_git(repo, "branch", "--show-current")
        run_git(repo, "branch", "old")
        write(repo, "product.py", "x = 1\n")
        self.activation = commit(repo, "activation")
        write(repo, "product.py", "x = 2\n")
        self.baseline = commit(repo, "baseline")
        self.tree = run_git(repo, "rev-parse", "HEAD^{tree}")

    def spec_text(self, **replace: str) -> str:
        text = fixture("spec_v15_valid.md").replace("{BASELINE}", self.baseline).replace("{TREE}", self.tree)
        for old, new in replace.items():
            text = text.replace(old.replace("__", " "), new)
        return text

    def publish_spec(self, text: str, path: str = SPEC) -> str:
        write(self.repo, path, text)
        return commit(self.repo, "spec")

    def receipt(self, spec_commit: str, **override) -> dict:
        ok = {
            "status": "PASS",
            "command": "pytest -q",
            "exit_code": 0,
            "observed": "one actual assertion passed",
            "evidence": "test.log",
        }
        identity = {"spec_commit": spec_commit, "candidate": self.baseline, "tree": self.tree}
        witnesses = {
            "R01": dict(ok),
            "R02": {**ok, "command": "pytest -q negative", "exit_code": 1},
            "CP01": dict(ok),
        }
        data = {
            **identity,
            "executor_session": "executor",
            "product_commits": [],
            "witnesses": witnesses,
            "gates": {
                "ticket-governance": {"status": "PASS", "evidence": "exit 0, gate.log"},
                "report-publication-governance": {"status": "PENDING", "evidence": ""},
            },
            "verifier": {
                "session_id": "reviewer",
                "request_id": "request",
                "result": {**identity, "verdict": "PASS", "witnesses": copy.deepcopy(witnesses)},
            },
        }
        data.update(override)
        return data

    @staticmethod
    def report_body(data: dict, status: str = "COMPLETE", header: str = "1.5") -> str:
        return (
            f"# Report\n\nTemplate version: {header}.\n\n- Status: {status}\n<!-- FILE_EXCHANGE_RECEIPT -->\n"
            + "\x60" * 3
            + "json\n"
            + json.dumps(data)
            + "\n"
            + "\x60" * 3
            + "\n"
        )

    def publish_report(self, data: dict, status: str = "COMPLETE", header: str = "1.5", path: str = REPORT) -> str:
        write(self.repo, path, self.report_body(data, status, header))
        return commit(self.repo, "report")


@pytest.fixture
def world(tmp_path, monkeypatch):
    built = World(tmp_path)
    monkeypatch.setattr(fxc, "CONTRACT_1_5_ACTIVATION", built.activation)
    return built


def reject(fn, *args, match: str, **kwargs) -> None:
    with pytest.raises(ValueError, match=match):
        fn(*args, **kwargs)


# ----------------------------------------------------------------- module hygiene and shared rules


def test_contract_module_has_no_product_tier_imports():
    tree = ast.parse((Path(fxc.__file__)).read_text(encoding="utf-8"))
    roots = {
        (node.module or "").split(".")[0] if isinstance(node, ast.ImportFrom) else alias.name.split(".")[0]
        for node in ast.walk(tree)
        for alias in (optional_attr(node, "names", None) or [None])
        if isinstance(node, (ast.Import, ast.ImportFrom))
    }
    assert not roots & {"intergrax", "agents", "applications"}


def test_activation_constant_matches_w26_baseline():
    assert fxc.CONTRACT_1_5_ACTIVATION == "47c50fc84aa455d6dcacc9576c52e5209dc4de80"


def test_artifact_path_requires_an_existing_coordination_domain(tmp_path):
    (tmp_path / "coordination" / "known").mkdir(parents=True)
    assert fxc.domains(tmp_path) == ("known",)
    assert fxc.artifact_path_valid("coordination/known/0001-x/SPEC.md", tmp_path)
    assert fxc.artifact_path_valid("coordination/known/0001-x/REPORT.md", tmp_path)
    assert not fxc.artifact_path_valid("coordination/other/0001-x/SPEC.md", tmp_path)
    assert not fxc.artifact_path_valid("coordination/known/1-x/SPEC.md", tmp_path)
    assert not fxc.artifact_path_valid("coordination/known/0001-x/SPEC.md", tmp_path / "missing")


def test_coordination_paths_and_publication_modes():
    assert fxc.SPEC_PATH.fullmatch(SPEC) and fxc.REPORT_PATH.fullmatch(REPORT)
    assert fxc.ARTIFACT_PATH.fullmatch(SPEC) and fxc.ARTIFACT_PATH.fullmatch(REPORT)
    assert not fxc.SPEC_PATH.fullmatch(REPORT)
    assert not fxc.ARTIFACT_PATH.fullmatch("coordination/arch-freeze/1-x/SPEC.md")
    assert fxc.PUBLICATION_MODES == {"REPORT_ONLY", "DIRECT_DEVELOPMENT", "AUTHORIZED_INTEGRATION"}
    assert "REPORT_ONLY" not in fxc.PRODUCT_WRITING_MODES


def test_strict_field_parser_requires_exactly_one():
    assert fxc.field("- Status: PASS\n", "Status") == "PASS"
    assert fxc.field("- Status: PASS\r\n", "Status") == "PASS"
    reject(fxc.field, "- Status: A\n- Status: B\n", "Status", match="exactly one")
    reject(fxc.field, "nothing\n", "Status", match="exactly one")


# ----------------------------------------------------------------- legacy mode, real artifacts


@pytest.mark.parametrize("name", ["AF-0007", "II-0004", "AHE-0003", "EC-0005"])
def test_real_spec_passes_under_legacy_mode(name):
    fxc.validate_spec(None, fixture(f"{name}_SPEC.md"), fxc.LEGACY_VERSION)


@pytest.mark.parametrize("name", ["II-0004", "EC-0005"])
def test_real_report_passes_under_legacy_mode(name):
    assert fxc.validate_report(fixture(f"{name}_SPEC.md"), fixture(f"{name}_REPORT.md"), fxc.LEGACY_VERSION) is None


def test_real_report_statuses_cover_complete_and_partial():
    assert fxc.report_status(fixture("EC-0005_REPORT.md")) == "COMPLETE"
    assert fxc.report_status(fixture("II-0004_REPORT.md")) == "PARTIAL"


# T01 ------------------------------------------------------------------------------------------


def test_T01_valid_complete_spec_is_admitted(world):
    fxc.validate_spec(world.repo, world.spec_text(), fxc.CURRENT_VERSION)
    world.publish_spec(world.spec_text())
    fx.check_spec(world.repo, SPEC, run_git(world.repo, "rev-parse", "HEAD"))


@pytest.mark.parametrize(
    "case, mutate, message",
    [
        ("missing_heading", lambda t: t.replace("## 2. Objective\n", ""), "Missing or duplicated heading"),
        ("missing_directive", lambda t: t.replace("## Execution Directive", "## Notes"), "Execution Directive"),
        ("duplicated_heading", lambda t: t + "\n## 5. Constraints & Delivery\n", "Missing or duplicated heading"),
        (
            "duplicated_field",
            lambda t: t.replace(
                "- Publication mode: REPORT_ONLY\n",
                "- Publication mode: REPORT_ONLY\n- Publication mode: REPORT_ONLY\n",
            ),
            "exactly one",
        ),
        ("duplicated_r_id", lambda t: t.replace("| R02 |", "| R01 |"), "Duplicate requirement"),
        ("duplicated_evidence_id", lambda t: t.replace("R01; R02; CP01", "R01; R01; CP01"), "Duplicate evidence IDs"),
        ("row_missing_for_id", lambda t: t.replace("R01; R02; CP01", "R01; R02; R03; CP01"), "rows must match"),
        ("missing_source", lambda t: t.replace("Source: AF-1.01; ", ""), "needs one 'Source:'"),
        ("no_exit_or_oracle", lambda t: t.replace("Expected exit: 0", "passes"), "Expected exit"),
        ("exit_125_expected", lambda t: t.replace("Expected exit: 1", "Expected exit: 125"), "125"),
        ("gate_without_phase", lambda t: t.replace("ticket-governance:pre", "ticket-governance"), "needs a phase"),
        (
            "new_file_not_in_scope",
            lambda t: t.replace("- New files: NONE", "- New files: other.py"),
            "New files",
        ),
        ("missing_new_files_field", lambda t: t.replace("- New files: NONE\n", ""), "exactly one"),
        (
            "missing_acceptance_record",
            lambda t: t.replace("- Acceptance record: RW_PLAN.md FRZ-FRZ-01 row\n", ""),
            "exactly one",
        ),
        (
            "placeholder_acceptance_record",
            lambda t: t.replace("RW_PLAN.md FRZ-FRZ-01 row", "<register row>"),
            "Acceptance record",
        ),
        (
            "invalid_mode",
            lambda t: t.replace("Publication mode: REPORT_ONLY", "Publication mode: SOMETIMES"),
            "publication mode",
        ),
    ],
)
def test_T01_incomplete_spec_rejected(world, case, mutate, message):
    reject(fxc.validate_spec, world.repo, mutate(world.spec_text()), fxc.CURRENT_VERSION, match=message)


def test_T01_direct_development_with_write_paths_and_new_files_is_valid(world):
    text = (
        world.spec_text()
        .replace("Publication mode: REPORT_ONLY", "Publication mode: DIRECT_DEVELOPMENT")
        .replace("- Product write paths: NONE", "- Product write paths: product.py; new_module.py")
        .replace("- New files: NONE", "- New files: new_module.py")
    )
    fxc.validate_spec(world.repo, text, fxc.CURRENT_VERSION)


def test_T01_report_only_with_write_paths_rejected(world):
    text = world.spec_text().replace("- Product write paths: NONE", "- Product write paths: product.py")
    reject(fxc.validate_spec, world.repo, text, fxc.CURRENT_VERSION, match="REPORT_ONLY requires")


# T02 ------------------------------------------------------------------------------------------


@pytest.mark.parametrize("wrong", ["Template version: 1.4.2.", "Template version: 1.3.", ""])
def test_T02_header_cannot_select_legacy_for_new_artifact(world, wrong):
    text = world.spec_text().replace("Template version: 1.5.", wrong)
    spec_commit = world.publish_spec(text)
    reject(fx.check_spec, world.repo, SPEC, spec_commit, match="Template version must be 1.5")


def test_T02_new_report_cannot_downgrade_by_header(world):
    spec_commit = world.publish_spec(world.spec_text())
    head = world.publish_report(world.receipt(spec_commit), header="1.4.2")
    reject(fx.check_report, world.repo, REPORT, head, match="Template version must be 1.5")


def test_T02_genuine_old_fixture_still_processed_under_pinned_legacy_contract(world):
    run_git(world.repo, "checkout", "-q", "old")
    legacy_commit = world.publish_spec(fixture("AHE-0003_SPEC.md"), LEGACY_SPEC)
    assert fxc.contract_for(world.repo, legacy_commit) == fxc.LEGACY_VERSION
    fx.check_spec(world.repo, LEGACY_SPEC, legacy_commit)
    run_git(world.repo, "checkout", "-q", world.main)
    assert fxc.contract_for(world.repo, world.baseline) == fxc.CURRENT_VERSION


def test_T02_header_claiming_15_without_activation_ancestry_rejected(world):
    run_git(world.repo, "checkout", "-q", "old")
    claimed = world.publish_spec(world.spec_text(), LEGACY_SPEC)
    assert fxc.contract_for(world.repo, claimed) == fxc.LEGACY_VERSION
    reject(fx.check_spec, world.repo, LEGACY_SPEC, claimed, match="not admitted under")
    run_git(world.repo, "checkout", "-q", world.main)


def test_T02_without_activation_everything_is_legacy(world, monkeypatch):
    monkeypatch.setattr(fxc, "CONTRACT_1_5_ACTIVATION", None)
    assert fxc.contract_for(world.repo, world.baseline) == fxc.LEGACY_VERSION
    spec_commit = world.publish_spec(world.spec_text())
    reject(fx.check_spec, world.repo, SPEC, spec_commit, match="not admitted under")
    head = world.publish_report(world.receipt(spec_commit))
    reject(fx.check_report, world.repo, REPORT, head, match="1.5 without activation")


def test_T02_real_old_spec_is_rejected_when_introduced_after_activation(world):
    for name in ("AF-0007", "EC-0005"):
        reject(
            fxc.validate_spec,
            None,
            fixture(f"{name}_SPEC.md"),
            fxc.CURRENT_VERSION,
            match="Template version must be 1.5",
        )


# T03 ------------------------------------------------------------------------------------------


def test_T03_valid_shas_and_tree_admitted(world):
    fxc.validate_spec(world.repo, world.spec_text(), fxc.CURRENT_VERSION)


def test_T03_short_sha_rejected(world):
    text = world.spec_text().replace("- Predecessor: " + world.baseline, "- Predecessor: " + world.baseline[:12])
    reject(fxc.validate_spec, world.repo, text, fxc.CURRENT_VERSION, match="Short SHA")
    reject(fxc.validate_spec, None, text, fxc.CURRENT_VERSION, match="Short SHA")


def test_T03_unknown_sha_rejected(world):
    text = world.spec_text().replace("- Predecessor: " + world.baseline, "- Predecessor: " + "ab" * 20)
    reject(fxc.validate_spec, world.repo, text, fxc.CURRENT_VERSION, match="Unknown SHA")


def test_T03_punctuated_baseline_rejected_for_new_artifact(world):
    text = world.spec_text().replace(f"{world.baseline} / {world.tree}", f"{world.baseline} / {world.tree}.")
    reject(fxc.validate_spec, world.repo, text, fxc.CURRENT_VERSION, match="full SHA / tree")


def test_T03_wrong_tree_rejected(world):
    text = world.spec_text().replace(world.tree, run_git(world.repo, "rev-parse", f"{world.root}^{{tree}}"))
    reject(fxc.validate_spec, world.repo, text, fxc.CURRENT_VERSION, match="Baseline tree mismatch")


def test_T03_baseline_must_be_a_commit_not_a_tree(world):
    text = world.spec_text().replace(f"{world.baseline} / {world.tree}", f"{world.tree} / {world.tree}")
    reject(fxc.validate_spec, world.repo, text, fxc.CURRENT_VERSION, match="not a known commit")


def test_T03_historical_real_spec_baseline_verified_against_real_git_when_present(world):
    # AF-0007's baseline is not in this throwaway repo: historical SPEC stays compatible, but a known
    # commit with a wrong tree is still refused under legacy mode.
    fxc.validate_spec(world.repo, fixture("AF-0007_SPEC.md"), fxc.LEGACY_VERSION)
    wrong = f"- Product baseline: {world.baseline} / {world.root}.\n"
    text = fixture("AF-0007_SPEC.md").replace(
        next(line for line in fixture("AF-0007_SPEC.md").splitlines() if line.startswith("- Product baseline:")) + "\n",
        wrong,
    )
    reject(fxc.validate_spec, world.repo, text, fxc.LEGACY_VERSION, match="Baseline tree mismatch")


# T10 ------------------------------------------------------------------------------------------


def complete_check(world, **override):
    spec_commit = world.publish_spec(world.spec_text())
    head = world.publish_report(world.receipt(spec_commit, **override))
    fx.check_report(world.repo, REPORT, head)


def test_T10_complete_with_pending_post_gate_is_accepted(world):
    complete_check(world)


def test_T10_complete_with_pending_pre_gate_rejected(world):
    gates = {
        "ticket-governance": {"status": "PENDING", "evidence": ""},
        "report-publication-governance": {"status": "PENDING", "evidence": ""},
    }
    reject(complete_check, world, gates=gates, match="pre gate is PENDING")


@pytest.mark.parametrize("state", ["FAIL", "NOT_RUN"])
def test_T10_complete_with_failed_pre_gate_rejected(world, state):
    gates = {
        "ticket-governance": {"status": state, "evidence": "x"},
        "report-publication-governance": {"status": "PENDING", "evidence": ""},
    }
    reject(complete_check, world, gates=gates, match=f"pre gate is {state}")


def test_T10_complete_with_failed_post_gate_rejected(world):
    gates = {
        "ticket-governance": {"status": "PASS", "evidence": "x"},
        "report-publication-governance": {"status": "FAIL", "evidence": "x"},
    }
    reject(complete_check, world, gates=gates, match="post gate is FAIL")


@pytest.mark.parametrize("state", ["NOT_RUN", "PENDING", "FAIL"])
def test_T10_complete_with_unfinished_witness_rejected(world, state):
    data = world.receipt("0" * 40)
    witnesses = data["witnesses"]
    witnesses["R01"] = {**witnesses["R01"], "status": state}
    reject(complete_check, world, witnesses=witnesses, match="COMPLETE requires PASS witness")


def test_T10_complete_missing_gate_rejected(world):
    gates = {"ticket-governance": {"status": "PASS", "evidence": "x"}}
    reject(complete_check, world, gates=gates, match="Missing or unexpected mandatory gates")


def test_T10_complete_missing_witness_rejected(world):
    witnesses = {"R01": world.receipt("0" * 40)["witnesses"]["R01"]}
    reject(complete_check, world, witnesses=witnesses, match="Missing or unexpected witness")


def test_T10_non_complete_report_may_record_pending(world):
    spec_commit = world.publish_spec(world.spec_text())
    data = world.receipt(spec_commit, gates={"ticket-governance": {"status": "PENDING", "evidence": ""}})
    head = world.publish_report(data, status="PARTIAL")
    fx.check_report(world.repo, REPORT, head)


# T11 ------------------------------------------------------------------------------------------


def with_exit(world, key, code):
    data = world.receipt("0" * 40)
    data["witnesses"][key] = {**data["witnesses"][key], "exit_code": code}
    return data["witnesses"]


def test_T11_exit_125_rejected(world):
    reject(complete_check, world, witnesses=with_exit(world, "R01", 125), match="exit 125")


def test_T11_exit_125_rejected_even_when_oracle_declared(world):
    reject(complete_check, world, witnesses=with_exit(world, "CP01", 125), match="exit 125")


@pytest.mark.parametrize("key, code", [("R01", 1), ("R02", 0)])
def test_T11_unexpected_exit_rejected(world, key, code):
    reject(complete_check, world, witnesses=with_exit(world, key, code), match=f"unexpected exit {code}")


def test_T11_genuine_nonzero_negative_witness_passes(world):
    complete_check(world)  # R02 declares and records exit 1


def test_T11_verifier_witnesses_are_exit_checked_too(world):
    data = world.receipt("0" * 40)
    result = data["verifier"]["result"]
    result["witnesses"]["R01"] = {**result["witnesses"]["R01"], "exit_code": 2}
    spec_commit = world.publish_spec(world.spec_text())
    data = {
        **data,
        "spec_commit": spec_commit,
        "verifier": {**data["verifier"], "result": {**result, "spec_commit": spec_commit}},
    }
    head = world.publish_report(data)
    reject(fx.check_report, world.repo, REPORT, head, match="unexpected exit 2")


# T15 ------------------------------------------------------------------------------------------


def failed_data(world, spec_commit):
    data = world.receipt(spec_commit)
    data["witnesses"] = {
        "R01": {
            "status": "FAIL",
            "command": "pytest -q",
            "exit_code": 125,
            "observed": "checkout refused",
            "evidence": "run.log",
        },
    }
    data["gates"] = {"ticket-governance": {"status": "FAIL", "evidence": "gate.log"}}
    data.pop("verifier")
    return data


@pytest.mark.parametrize("status", ["PARTIAL", "BLOCKED", "FAILED"])
def test_T15_valid_non_complete_report_transports_and_keeps_failure_data(world, status):
    spec_commit = world.publish_spec(world.spec_text())
    data = failed_data(world, spec_commit)
    head = world.publish_report(data, status=status)
    fx.check_report(world.repo, REPORT, head)
    kept = fxc.parse_receipt(run_git(world.repo, "show", f"{head}:{REPORT}"))
    assert kept["witnesses"]["R01"]["exit_code"] == 125 and kept["witnesses"]["R01"]["status"] == "FAIL"


@pytest.mark.parametrize("status", ["BLOCKED", "PARTIAL", "FAILED"])
@pytest.mark.parametrize(
    "key, value, message",
    [
        ("spec_commit", "1" * 40, "Wrong SPEC commit"),
        ("tree", "2" * 40, "Candidate tree mismatch"),
        ("candidate", "3" * 40, "Unknown candidate commit"),
        ("candidate", "short", "Expected a full SHA"),
    ],
)
def test_T15_contradictory_identity_rejected_for_non_complete(world, status, key, value, message):
    spec_commit = world.publish_spec(world.spec_text())
    head = world.publish_report({**failed_data(world, spec_commit), key: value}, status=status)
    reject(fx.check_report, world.repo, REPORT, head, match=message)


@pytest.mark.parametrize("key, value", [("spec_commit", "1" * 40), ("tree", "2" * 40)])
def test_T15_contradictory_identity_rejected_for_complete(world, key, value):
    spec_commit = world.publish_spec(world.spec_text())
    head = world.publish_report({**world.receipt(spec_commit), key: value})
    reject(
        fx.check_report,
        world.repo,
        REPORT,
        head,
        match=f"Verifier {key} mismatch",
    )


def test_T15_non_complete_report_without_receipt_rejected(world):
    spec_commit = world.publish_spec(world.spec_text())
    write(world.repo, REPORT, "Template version: 1.5.\n\n- Status: BLOCKED\n")
    head = commit(world.repo, "report")
    reject(fx.check_report, world.repo, REPORT, head, match="one structured receipt")
    assert spec_commit


def test_T15_pass_witness_in_blocked_report_still_exit_checked(world):
    spec_commit = world.publish_spec(world.spec_text())
    data = world.receipt(spec_commit)
    data["witnesses"]["R01"] = {**data["witnesses"]["R01"], "exit_code": 125}
    head = world.publish_report(data, status="BLOCKED")
    reject(fx.check_report, world.repo, REPORT, head, match="exit 125")


# ----------------------------------------------------------------- review fixes (N1-N4)


def test_T15_not_run_witness_without_exit_code_in_blocked_report(world):
    spec_commit = world.publish_spec(world.spec_text())
    data = failed_data(world, spec_commit)
    data["witnesses"]["R02"] = {"status": "NOT_RUN", "command": "pytest -q negative"}
    data["witnesses"]["CP01"] = {"status": "PENDING", "exit_code": None}
    head = world.publish_report(data, status="BLOCKED")
    fx.check_report(world.repo, REPORT, head)


def test_T15_fail_witness_still_needs_exit_code(world):
    spec_commit = world.publish_spec(world.spec_text())
    data = failed_data(world, spec_commit)
    data["witnesses"]["R01"].pop("exit_code")
    head = world.publish_report(data, status="BLOCKED")
    reject(fx.check_report, world.repo, REPORT, head, match="missing exit code")


def test_template_version_trailing_text_and_repeats():
    assert fxc.template_version("Template version: 1.4.2.\n") == "1.4.2"
    assert fxc.template_version("Template version: 1.5. (draft)\n") == "1.5"
    assert fxc.template_version("no header\n") is None
    reject(fxc.template_version, "Template version: 1.5.\nTemplate version: 1.4.2.\n", match="at most one")
    reject(fxc.template_version, "Template version: next\n", match="Malformed")


def test_header_with_trailing_text_is_still_a_15_claim_without_activation(world, monkeypatch):
    monkeypatch.setattr(fxc, "CONTRACT_1_5_ACTIVATION", None)
    text = world.spec_text().replace("Template version: 1.5.", "Template version: 1.5. extra text")
    spec_commit = world.publish_spec(text)
    reject(fx.check_spec, world.repo, SPEC, spec_commit, match="not admitted under")
    head = world.publish_report(world.receipt(spec_commit))
    reject(fx.check_report, world.repo, REPORT, head, match="1.5 without activation")


def test_N3_spec_edited_after_publication_rejected_for_15(world):
    world.publish_spec(world.spec_text())
    edited = world.publish_spec(world.spec_text() + "\nExtra note.\n")
    reject(fx.check_spec, world.repo, SPEC, edited, match="changed after publication")


def test_N3_legacy_spec_edit_is_not_retroactively_rejected(world):
    run_git(world.repo, "checkout", "-q", "old")
    world.publish_spec(fixture("AHE-0003_SPEC.md"), LEGACY_SPEC)
    edited = world.publish_spec(fixture("AHE-0003_SPEC.md") + "\nNote.\n", LEGACY_SPEC)
    fx.check_spec(world.repo, LEGACY_SPEC, edited)
    run_git(world.repo, "checkout", "-q", world.main)


def test_N4_crlf_spec_is_validated_like_lf(world):
    crlf = world.spec_text().replace("\n", "\r\n")
    fxc.validate_spec(world.repo, crlf, fxc.CURRENT_VERSION)
    wrong = crlf.replace(f"{world.baseline} / {world.tree}", f"{world.baseline} / {world.root}")
    reject(fxc.validate_spec, world.repo, wrong, fxc.CURRENT_VERSION, match="Baseline tree mismatch")


@pytest.mark.parametrize(
    "mutate, message",
    [
        (lambda d: d.pop("verifier"), "Missing independent verifier"),
        (lambda d: d["verifier"].update(session_id="executor"), "non-distinct"),
        (lambda d: d["verifier"]["result"].update(candidate="4" * 40), "candidate mismatch"),
        (lambda d: d["verifier"]["result"].update(verdict="FAIL"), "did not return PASS"),
    ],
    ids=["missing_verifier", "same_session", "other_candidate", "not_pass"],
)
def test_1_5_complete_requires_distinct_candidate_bound_verifier(world, mutate, message):
    data = world.receipt("0" * 40)
    mutate(data)
    reject(fxc.validate_report, world.spec_text(), world.report_body(data), fxc.CURRENT_VERSION, match=message)


def test_1_5_non_complete_report_needs_no_verifier(world):
    data = world.receipt("0" * 40)
    data.pop("verifier")
    body = world.report_body(data, "PARTIAL")
    assert fxc.validate_report(world.spec_text(), body, fxc.CURRENT_VERSION)
