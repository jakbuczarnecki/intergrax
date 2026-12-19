# © Artur Czarnecki. All rights reserved.

"""AFS-W5-09: ECAP section 16 revision, FRZ recount (225 / 26) and ECAP section 2.C executable class set."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from scripts.qualification import ecap_section_2c_gate as gate

pytestmark = [pytest.mark.unit]

REPO = Path(__file__).resolve().parents[3]
QUAL = REPO / "docs" / "project" / "maintainers" / "qualification"
ECAP = (QUAL / "ENTERPRISE_CONTINUOUS_ARCHITECTURE_ASSURANCE_PROTOCOL.md").read_text(encoding="utf-8")
CHECKLIST = (QUAL / "PLATFORM_ENTERPRISE_FREEZE_ACCEPTANCE_CHECKLIST.md").read_text(encoding="utf-8")


def _checklist_ids() -> set[str]:
    return set(re.findall(r"^\|\s*(FRZ-[A-Z]+-\d+)\s*\|", CHECKLIST, flags=re.MULTILINE))


def _ecap_ids() -> set[str]:
    return {
        i for line in ECAP.splitlines() if line.startswith("| **FRZ IDs (") for i in re.findall(r"FRZ-[A-Z]+-\d+", line)
    }


def test_frz_recount_is_225_in_26_families() -> None:
    ids = _checklist_ids()
    assert len(ids) == 225
    assert len({i.split("-")[1] for i in ids}) == 26
    assert _ecap_ids() == ids


def test_ecap_section_13_classes_equal_executable_class_set() -> None:
    sec13 = ECAP.split("## ECAP-§13", 1)[1].split("\n## ", 1)[0]
    classes = set(re.findall(r"^\| \*\*([A-Z_/]+)\*\* \|", sec13, flags=re.MULTILINE))
    assert classes == set(gate.SECTION_13_CLASSES)


def test_section_16_has_revision_subsections_and_manifest_paths() -> None:
    sec16 = ECAP.split("## ECAP-§16", 1)[1].split("\n## ", 1)[0]
    for heading in ("§16.1", "§16.2", "§16.3", "§16.4"):
        assert f"ECAP-{heading}" in sec16
    assert "ecap_section_2c_gate.py" in sec16
    assert (REPO / "scripts" / "qualification" / "ecap_section_2c_gate.py").is_file()
    assert (QUAL / "arch_freeze_program" / "known_red_register.v1.json").is_file()
    assert (QUAL / "arch_freeze_program" / "manifests" / "FINAL_INDEX.json").is_file()
    assert "Forbidden:" in sec16
