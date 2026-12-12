# © Artur Czarnecki. All rights reserved.

"""ECS-S5-25 COR: negative tests for the corrected A6-007 and A2-051 oracles."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest
from intergrax.platform.enterprise_audit.impact_map import load_default_impact_map, unmapped_product_paths
from tests.qualification.enterprise_campaign.s5_25 import _corrected_probes as cp

pytestmark = [pytest.mark.qualification]

_ROOT = Path(__file__).resolve().parents[4]


@pytest.mark.parametrize("root", cp.SYNTHETIC_ROOTS)
def test_a6_007_real_manifest_ids_new_package_is_default_denied(root: str) -> None:
    ids = cp.default_manifest_ids()
    assert len(ids) > 0
    rec = cp.a6_007_corrected(root, manifest_ids=ids)
    assert rec["verdict"] == "REFUTED_DEFAULT_DENY"
    assert rec["manifest_id_count"] == len(ids)


def test_a6_007_empty_manifest_id_set_is_rejected() -> None:
    """Negative: the preregistered probe passed an empty id set (vacuous: every path is unmapped)."""
    with pytest.raises(ValueError, match="manifest"):
        cp.a6_007_corrected("intergrax", manifest_ids=frozenset())


def test_a6_007_probe_discriminates_a_mapped_path() -> None:
    """A path that a manifest check covers must not be reported unmapped, else the probe is vacuous."""
    unmapped = unmapped_product_paths(
        frozenset({"intergrax/platform/enterprise_audit/impact_map.py"}),
        prefixes=load_default_impact_map(),
        manifest_check_ids=cp.default_manifest_ids(),
        entrypoint_covered=frozenset(),
    )
    assert unmapped == frozenset()


def test_a2_051_register_named_by_file_only_is_not_register_present() -> None:
    """Negative: a known-red file that never names COMPAT-X-R2-P0-R2 must not give REGISTER_PRESENT."""
    rec = cp.a2_051_corrected({"docs/x/KNOWN_RED_REGISTER.md": "other entries only, 47 mentioned nowhere"})
    assert rec["verdict"] == "RED_BASIS_UNRECORDED_GREEN_AT_REV"
    assert rec["files_naming_r2_p0_r2"] == []


def test_a2_051_register_naming_the_stage_is_register_present() -> None:
    rec = cp.a2_051_corrected({"docs/x/KNOWN_RED_REGISTER.md": f"row {cp.R2_ID}: 47 failures"})
    assert rec["verdict"] == "REGISTER_PRESENT_PENDING_AUD"


def test_a2_051_real_tree_has_no_register_naming_r2_p0_r2() -> None:
    """Current-tree observation behind the QUAL-X disposition (the register itself is owned by ECS-S5-38)."""
    tracked = subprocess.run(
        ["git", "ls-files"], cwd=_ROOT, capture_output=True, text=True, encoding="utf-8", check=True
    ).stdout.splitlines()

    def _read(rel: str) -> str:
        p = _ROOT / rel
        return p.read_text(encoding="utf-8", errors="replace") if p.is_file() and p.suffix in {".md", ".json"} else ""

    texts = cp.known_red_texts(tracked, _read)
    assert texts
    rec = cp.a2_051_corrected(texts)
    assert rec["files_naming_r2_p0_r2"] == []
    assert rec["verdict"] == "RED_BASIS_UNRECORDED_GREEN_AT_REV"
