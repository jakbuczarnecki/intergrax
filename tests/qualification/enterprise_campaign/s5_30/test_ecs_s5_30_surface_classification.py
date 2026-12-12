# ruff: noqa: E501
"""ECS-S5-30 (R1): Campaign C drift classification of 18 surfaces (R16).

The test loads the committed builder and the committed outputs. It checks the 18 rows, the class set, the
required evidence fields, that `--check` reproduces the git-derived parts (rows and the B2 path file), the class
rules (a FULL row lowered to TARGETED_REPLAY with an irrelevant witness turns red), the repaired path sets, the
owner statements and the blocker states.
"""

import copy
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest
from intergrax.core.qualification.campaign_c_requalification import CAMPAIGN_C_LAYER_IDS

ROOT = Path(__file__).resolve().parents[4]
DIR = ROOT / "docs/project/maintainers/qualification/enterprise_campaign/ECS-S5-30"
_spec = importlib.util.spec_from_file_location("build_surface_classification", DIR / "build_surface_classification.py")
B = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(B)

CLASSES = {"NO_PRODUCT_DELTA", "TARGETED_REPLAY", "FULL_REQUAL_REQUIRED"}


def load() -> dict:
    return json.loads((DIR / "SURFACE_CLASSIFICATION.json").read_text(encoding="utf-8"))


def row(surface: str) -> dict:
    return next(r for r in load()["rows"] if r["surface"] == surface)


def test_eighteen_rows_equal_the_gate_surface_set():
    doc = load()
    ids = [r["surface"] for r in doc["rows"]]
    assert len(ids) == 18 == doc["surface_count"]
    assert len(set(ids)) == 18
    assert set(ids) == set(CAMPAIGN_C_LAYER_IDS)
    assert "EBH-5/6/7" in ids and len([i for i in ids if i.startswith("EBH")]) == 1


def test_no_unknown_and_classes_are_the_three_allowed():
    doc = load()
    assert {r["class"] for r in doc["rows"]} <= CLASSES
    assert all(r["class"] != "UNKNOWN" for r in doc["rows"])
    assert doc["class_counts"] == {"FULL_REQUAL_REQUIRED": 17, "NO_PRODUCT_DELTA": 1}


def test_every_row_has_the_required_evidence_fields():
    doc = load()
    assert B.problems(doc) == []
    for r in doc["rows"]:
        for part in r["parts"]:
            assert part["qualified_revision_type"] == "commit"
            assert part["ancestor_of_base"] is True
            assert len(part["qualified_revision"]) == 40
            assert part["record_naming_revision"], (r["surface"], part["part"])
        assert r["delta"]["base"] == B.BASE
        assert r["impact_judgement"] and r["class_reason"] and r["limits"]
        assert r["binding"]["strength"] in ("STRONG", "WEAK") and r["binding"]["why"]
        assert r["second_level_check"]["method"] and r["second_level_check"]["not_proven"]


def test_class_matches_its_derived_delta():
    for r in load()["rows"]:
        kinds = set(r["delta"]["changed_by_kind"])
        if r["class"] == "NO_PRODUCT_DELTA":
            assert kinds <= {"textual", "record_text"}, r["surface"]
            assert r["binding"]["strength"] == "STRONG"
        if r["class"] == "TARGETED_REPLAY":
            assert r["witness_check"]["covers_every_behaviour_delta"], r["surface"]
        if r["class"] == "FULL_REQUAL_REQUIRED":
            roa = r["replay_or_owner"]
            assert roa.get("owner") or roa.get("missing_input"), r["surface"]
            assert roa.get("owner_task") or roa.get("owner_task_missing"), r["surface"]


def test_no_row_stays_targeted_on_a_witness_that_does_not_exist_or_reach():
    """F1/F2/F3: PDC-X, DUP-X and ROADMAP-REPLAY-X are FULL; the first-step witnesses are recorded, not credited."""
    for sid in ("PDC-X", "DUP-X", "ROADMAP-REPLAY-X"):
        assert row(sid)["class"] == "FULL_REQUAL_REQUIRED", sid
    dup = row("DUP-X")
    assert len(dup["replay_or_owner"]["first_step_files"]) == 8
    assert dup["witness_check"]["uncovered_count"] > 0 and dup["witness_check"]["missing_files"] == []
    rr = row("ROADMAP-REPLAY-X")["replay_or_owner"]
    assert len(rr["open_preconditions"]) == 4 and len(rr["first_step_files"]) == 6


def test_repaired_path_sets_contain_the_modules_the_verifier_named():
    dup = row("DUP-X")
    # the resolver left the product tree: it is a rename into tests/system (an R entry), not a plain delete
    assert any(
        p.startswith("R behaviour agents/web_search_qualifier/search_provider_resolver.py ->")
        for p in dup["delta"]["changed_paths"]
    )
    assert "applications/legal_application/host/factory.py" in dup["path_set"]["files"]
    assert "intergrax/runtime/wiring/llm_resolver.py" in dup["path_set"]["files"]
    gates = " ".join(dup["delta"]["gate_files_changed"])
    assert "tests/qualification/ebh_6/_closed_world_discovery.py" in gates
    assert "tests/qualification/trace_x/_trace_x_p4_production_composition_registry.py" in gates
    gov = row("GOV-X")["path_set"]["files"]
    for m in (
        "intergrax/runtime/governance/local_history_continuity.py",
        "intergrax/runtime/governance/root_execution_authority_admission.py",
        "intergrax/runtime/policy/pre_model_policy_evaluation.py",
    ):
        assert m in gov, m
    mcp = row("MCP-SERVER-X")["path_set"]["files"]
    for m in (
        "intergrax/tools/exporters/mcp.py",
        "intergrax/contracts/mcp_server_definition.py",
        "intergrax/tools/mcp_result_bounds.py",
    ):
        assert m in mcp, m
    assert any(p.startswith("applications/") and p.endswith("/mcp/server.py") for p in mcp)
    # F9: workflow changes are part of the GOV-X and ENT-AUDIT-X deltas
    assert any(".github/workflows/" in c for c in row("GOV-X")["delta"]["changed_paths"])
    assert any(".github/workflows/" in c for c in row("ENT-AUDIT-X")["delta"]["changed_paths"])


def test_owner_gates_follow_the_arch_freeze_sources():
    """F7: owner task per surface; a missing task is stated as missing."""
    task = {
        "TOOL-LIFE-X": "AFS-W6-03",
        "DIST-SCALE-X": "AFS-W6-03",
        "TENANT-X": "AFS-W6-06",
        "MCP-SERVER-X": "AFS-W6-06",
        "STATE-X": "AFS-W6-05",
        "TRACE-X": "AFS-W6-05",
        "ENT-AUDIT-X": "AFS-W6-08",
        "DUP-X": "AFS-W6-04",
        "ROADMAP-REPLAY-X": "AFS-W6-04",
        "IIAC": "AFS-W4-02",
        "COMPAT-X": "AFS-W7-07",
    }
    for sid, owner in task.items():
        assert row(sid)["replay_or_owner"]["owner_task"] == owner, sid
    for sid in ("SKILL-X", "PDC-X", "CONFIG-X", "GOV-X", "CTRL-X"):
        roa = row(sid)["replay_or_owner"]
        assert roa["owner_task_missing"] and "owner_task" not in roa, sid
    for sid in ("SKILL-X", "PDC-X"):
        assert "AFS-W6-13" in row(sid)["replay_or_owner"]["owner_task_missing"]
    for sid in ("CONFIG-X", "GOV-X", "CTRL-X"):
        assert "PT-Q12" not in json.dumps(row(sid)["replay_or_owner"])
    assert "PT-Q11" not in row("IIAC")["replay_or_owner"]["owner"]
    assert "PT-Q13" not in row("PDC-X")["replay_or_owner"]["owner"]


def test_weak_bindings_are_disclosed():
    weak = {r["surface"] for r in load()["rows"] if r["binding"]["strength"] == "WEAK"}
    assert {"IIAC", "DIST-SCALE-X", "TRACE-X", "DUP-X"} <= weak


def test_b2_classifies_all_962_window_paths_without_unknown_and_does_not_claim_closure():
    b2 = json.loads((DIR / "B2_PATH_CLASSIFICATION.json").read_text(encoding="utf-8"))
    assert b2["path_count"] == 962 == len(b2["rows"]) == len({r["path"] for r in b2["rows"]})
    assert b2["matches_path_requalification_paths"] is True
    assert set(b2["totals_by_class"]) <= {"NO_PRODUCT_DELTA", "FULL_REQUAL_REQUIRED"}
    assert sum(b2["totals_by_class"].values()) == 962
    assert b2["totals_by_evidence_state"] == {"COVERED": 11, "OPEN": 951}
    assert all(r["class"] in CLASSES and r["basis"] and r["change_kind"] for r in b2["rows"])
    for r in b2["rows"]:
        if r["class"] == "NO_PRODUCT_DELTA":
            assert r["change_kind"] in ("textual", "record_text", "unchanged"), r["path"]
        else:
            assert r["change_kind"] in B.BEHAVIOUR_BEARING, r["path"]
    assert "does not close B2" in b2["state"]


def test_blocker_states_do_not_claim_a_closure():
    bl = load()["blockers"]
    assert bl["B1"]["state"] == "OPEN"
    assert bl["B2"]["state"] == "CLASSIFIED_REPLAY_OPEN"
    assert bl["B6"]["state"] == "NOT_REPAIRABLE_IN_THIS_SCOPE"
    for b in bl.values():
        assert b["state"] != "CLOSED" and b["owner"] and b["not_done"]
    assert "AFS-W5-02" in bl["B6"]["owner"]
    assert bl["B1"]["computed"]["e62ffb538_is_ancestor_of_base"] is True
    assert bl["B2"]["computed"]["path_count"] == 962


@pytest.mark.parametrize("surface", ["GOV-X", "CODEOWNERS_DELTA"])
def test_delta_of_a_single_surface_is_recomputed_exactly(surface):
    committed = row(surface)
    fresh = B.build(only=[surface])["rows"][0]
    assert fresh == committed


def test_check_reproduces_the_whole_file():
    done = subprocess.run(
        [sys.executable, str(DIR / "build_surface_classification.py"), "--check"],
        capture_output=True,
        text=True,
        cwd=ROOT,
        check=False,
    )
    assert done.returncode == 0, done.stderr[-2000:]


def test_negative_missing_surface_is_rejected():
    doc = load()
    doc["rows"] = [r for r in doc["rows"] if r["surface"] != "STATE-X"]
    errs = B.problems(doc)
    assert any("missing=['STATE-X']" in e for e in errs)


def test_negative_unknown_class_is_rejected():
    doc = load()
    doc["rows"][0]["class"] = "UNKNOWN"
    assert any("UNKNOWN" in e for e in B.problems(doc))


def test_negative_missing_evidence_field_is_rejected():
    doc = load()
    del doc["rows"][3]["impact_judgement"]
    assert any("impact_judgement" in e for e in B.problems(doc))


def test_negative_no_product_delta_over_a_behaviour_delta_is_rejected():
    doc = load()
    r = next(r for r in doc["rows"] if r["class"] != "NO_PRODUCT_DELTA")
    r["class"] = "NO_PRODUCT_DELTA"
    assert any("NO_PRODUCT_DELTA with behaviour-bearing delta" in e for e in B.problems(doc))


def test_negative_no_product_delta_over_a_weak_binding_is_rejected():
    doc = load()
    r = next(r for r in doc["rows"] if r["surface"] == "CODEOWNERS_DELTA")
    r["binding"]["strength"] = "WEAK"
    assert any("WEAK qualified-revision binding" in e for e in B.problems(doc))


def test_negative_a_part_without_a_naming_record_is_rejected():
    doc = load()
    doc["rows"][0]["parts"][0]["record_naming_revision"] = None
    assert any("has no record that names its revision" in e for e in B.problems(doc))


def test_negative_a_blocker_claimed_closed_is_rejected():
    doc = load()
    doc["blockers"]["B6"]["state"] = "CLOSED"
    assert any("blocker B6" in e for e in B.problems(doc))


def test_negative_tampered_delta_differs_from_recomputation():
    committed = row("GOV-X")
    tampered = copy.deepcopy(committed)
    tampered["delta"]["changed_paths"] = tampered["delta"]["changed_paths"][1:]
    tampered["delta"]["changed_by_kind"] = {"textual": 5}
    fresh = B.build(only=["GOV-X"])["rows"][0]
    assert fresh != tampered
    assert fresh == committed


def test_seeded_mutation_govx_lowered_with_an_irrelevant_witness_turns_red():
    """F6: the verifier's case, on the committed row (no rebuild)."""
    doc = load()
    r = next(r for r in doc["rows"] if r["surface"] == "GOV-X")
    assert B.problems({"rows": [r]}, partial=True) == []
    r["class"] = "TARGETED_REPLAY"
    r["replay_or_owner"] = {"files": ["tests/qualification/dup_x/__init__.py"], "mechanical_claim": "gov_x2 replay"}
    r["witness_check"] = B.witness_check(
        B.Blobs(),
        set(B.git("ls-tree", "-r", "--name-only", B.BASE).splitlines()),
        set(),
        ["tests/qualification/dup_x/__init__.py"],
        [(p.split(" ", 2)[2].split(" -> ")[-1], p[0], p.split(" ", 2)[1], "") for p in r["delta"]["changed_paths"]],
        set(),
    )
    errs = B.problems({"rows": [r]}, partial=True)
    assert any("GOV-X: TARGETED_REPLAY witness does not reach" in e for e in errs), errs


def test_seeded_mutation_govx_rebuilt_with_the_irrelevant_witness_turns_red():
    """F6: the same mutation through the builder (judgement override), recomputed from git."""
    over = {
        "GOV-X": {
            "class": "TARGETED_REPLAY",
            "replay_or_owner": {
                "files": ["tests/qualification/dup_x/__init__.py"],
                "mechanical_claim": "gov_x2 replay",
            },
        }
    }
    built = B.build(only=["GOV-X"], judge_override=over)
    assert built["rows"][0]["class"] == "TARGETED_REPLAY"
    errs = B.problems(built, partial=True)
    assert any("GOV-X: TARGETED_REPLAY witness does not reach" in e for e in errs), errs


def test_seeded_mutation_roadmap_lowered_with_open_preconditions_turns_red():
    """F6/F3: ROADMAP-REPLAY-X lowered to TARGETED_REPLAY on its six files stays red while its preconditions are open."""
    orig = row("ROADMAP-REPLAY-X")["replay_or_owner"]
    over = {
        "ROADMAP-REPLAY-X": {
            "class": "TARGETED_REPLAY",
            "replay_or_owner": {**orig, "files": orig["first_step_files"], "mechanical_claim": "six closure counters"},
        }
    }
    built = B.build(only=["ROADMAP-REPLAY-X"], judge_override=over)
    errs = B.problems(built, partial=True)
    assert any("ROADMAP-REPLAY-X: TARGETED_REPLAY while preconditions are open" in e for e in errs), errs
    assert any("changed gate files and no gate_change_review" in e for e in errs), errs
