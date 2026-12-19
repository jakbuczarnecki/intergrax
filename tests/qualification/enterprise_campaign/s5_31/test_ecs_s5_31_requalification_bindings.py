# © Artur Czarnecki. All rights reserved.

"""ECS-S5-31: every non-NO_PRODUCT_DELTA surface has a binding row and every owner reference resolves."""

from __future__ import annotations

import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
_EC = REPO / "docs/project/maintainers/qualification/enterprise_campaign"
BINDINGS = _EC / "ECS-S5-31/REQUALIFICATION_BINDINGS.json"
CLASSIFICATION = _EC / "ECS-S5-30/SURFACE_CLASSIFICATION.json"


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def test_every_non_no_product_delta_surface_has_one_row() -> None:
    expected = {r["surface"] for r in _load(CLASSIFICATION)["rows"] if r["class"] != "NO_PRODUCT_DELTA"}
    rows = _load(BINDINGS)["surfaces"]
    got = [r["surface"] for r in rows]
    assert len(expected) == 17
    assert sorted(got) == sorted(expected)
    for r in rows:
        assert r["class"] == next(c["class"] for c in _load(CLASSIFICATION)["rows"] if c["surface"] == r["surface"])


def test_full_surfaces_name_an_owner_or_an_exact_blocker() -> None:
    for r in _load(BINDINGS)["surfaces"]:
        if r["class"] != "FULL_REQUAL_REQUIRED":
            continue
        if r["binding"] == "BOUND":
            assert r["owner_tasks"], r["surface"]
        else:
            blocker = r["blocker"]
            assert {"missing_input", "owner", "revision", "unblocking_input"} <= set(blocker), r["surface"]
            assert all(str(blocker[k]).strip() for k in blocker), r["surface"]


def test_owner_references_and_quotes_resolve() -> None:
    data = _load(BINDINGS)
    spec = (REPO / data["spec_arch"]).read_text(encoding="utf-8")
    for r in data["surfaces"]:
        for task in r["owner_tasks"]:
            if task.startswith("AFS-"):
                assert task in spec, (r["surface"], task)
        for ev in r.get("evidence", []):
            lines = (REPO / ev["file"]).read_text(encoding="utf-8").splitlines()
            assert ev["quote"] in lines[ev["line"] - 1], (r["surface"], ev["file"], ev["line"])
    ladder = (REPO / data["ladder_state"]["file"]).read_text(encoding="utf-8").splitlines()
    for n in data["ladder_state"]["lines"]:
        assert "NOT SET" in ladder[n - 1]
