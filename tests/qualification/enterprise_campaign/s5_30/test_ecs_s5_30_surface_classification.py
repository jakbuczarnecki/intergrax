# ruff: noqa: E501
"""ECS-S5-30: Campaign C drift classification of 18 surfaces (R16).

The test loads the committed builder and the committed output. It checks the 18 rows, the class set, the
required evidence fields and that `--check` reproduces the git-derived parts. The seeded tests prove the
checker can fail: missing surface, UNKNOWN class, tampered delta.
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


def test_every_row_has_the_required_evidence_fields():
    doc = load()
    assert B.problems(doc) == []
    for r in doc["rows"]:
        for part in r["parts"]:
            assert part["qualified_revision_type"] == "commit"
            assert part["ancestor_of_base"] is True
            assert len(part["qualified_revision"]) == 40
        assert r["delta"]["base"] == B.BASE
        assert r["impact_judgement"] and r["class_reason"] and r["limits"]
        assert r["qualification_record"] or r["class"] == "FULL_REQUAL_REQUIRED"
        if not r["qualification_record"]:
            assert "missing binding" in r["limits"].lower()


def test_class_matches_its_derived_delta():
    for r in load()["rows"]:
        kinds = set(r["delta"]["changed_by_kind"])
        if r["class"] == "NO_PRODUCT_DELTA":
            assert kinds <= {"textual", "record_text"}, r["surface"]
        if r["class"] == "TARGETED_REPLAY":
            assert r["replay_or_owner"]["files"], r["surface"]
            for f in r["replay_or_owner"]["files"]:
                assert (ROOT / f).is_file(), f
        if r["class"] == "FULL_REQUAL_REQUIRED":
            assert r["replay_or_owner"].get("owner") or r["replay_or_owner"].get("missing_input"), r["surface"]


@pytest.mark.parametrize("surface", ["GOV-X", "CODEOWNERS_DELTA"])
def test_delta_of_a_single_surface_is_recomputed_exactly(surface):
    committed = next(r for r in load()["rows"] if r["surface"] == surface)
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
    row = next(r for r in doc["rows"] if r["class"] != "NO_PRODUCT_DELTA")
    row["class"] = "NO_PRODUCT_DELTA"
    assert any("NO_PRODUCT_DELTA with behaviour-bearing delta" in e for e in B.problems(doc))


def test_negative_tampered_delta_differs_from_recomputation():
    committed = next(r for r in load()["rows"] if r["surface"] == "GOV-X")
    tampered = copy.deepcopy(committed)
    tampered["delta"]["changed_paths"] = tampered["delta"]["changed_paths"][1:]
    tampered["delta"]["changed_by_kind"] = {"textual": 5}
    fresh = B.build(only=["GOV-X"])["rows"][0]
    assert fresh != tampered
    assert fresh == committed
