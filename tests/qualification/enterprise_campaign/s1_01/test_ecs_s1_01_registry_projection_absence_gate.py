"""ECS-S1-01: absence gate positive and negative runs (V-GATE)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[4]
GATE = REPO / "scripts/qualification/enterprise_campaign/s1_01/registry_projection_absence_gate.py"
SYMBOLS = (
    "_STRICT_HOST_RUNTIME_CONTEXT_BUILDER",
    "register_strict_external_work_host_runtime_context_builder",
    "_ensure_strict_external_work_runtime_context_builder_registered",
    "_materialize_registry_projection_from_registry",
)
OWNER_SRC = (
    "class MaterializedRegistryProjection:\n    pass\n\n\n"
    "def build_registry_projection():\n    return MaterializedRegistryProjection()\n"
)


def _run(root: Path) -> tuple[int, dict]:
    proc = subprocess.run([sys.executable, str(GATE), str(root)], capture_output=True, text=True, check=False)
    return proc.returncode, json.loads(proc.stdout)


def _tree(tmp_path: Path) -> Path:
    owner = tmp_path / "intergrax/applications/_shared"
    owner.mkdir(parents=True)
    (owner / "registry_projection.py").write_text(OWNER_SRC, encoding="utf-8")
    (tmp_path / "agents").mkdir()
    (tmp_path / "applications").mkdir()
    return tmp_path


def test_real_product_tree_passes() -> None:
    code, out = _run(REPO)
    assert code == 0, out
    assert out["verdict"] == "PASS"
    assert out["symbol_hits"] == []
    assert len(out["constructor_sites"]) == 1
    assert out["constructor_sites"][0]["function"] == "build_registry_projection"


def test_clean_synthetic_tree_passes(tmp_path: Path) -> None:
    code, out = _run(_tree(tmp_path))
    assert code == 0, out


@pytest.mark.parametrize("symbol", SYMBOLS)
def test_seeded_rejected_symbol_fails(tmp_path: Path, symbol: str) -> None:
    root = _tree(tmp_path)
    (root / "applications/seed.py").write_text(f"{symbol} = None\n", encoding="utf-8")
    code, out = _run(root)
    assert code != 0
    assert out["verdict"] == "FAIL"
    assert out["symbol_hits"][0]["symbol"] == symbol


def test_second_projection_producer_fails(tmp_path: Path) -> None:
    root = _tree(tmp_path)
    (root / "agents/rogue.py").write_text(
        "def other():\n    return MaterializedRegistryProjection()\n", encoding="utf-8"
    )
    code, out = _run(root)
    assert code != 0
    assert "projection constructed outside owner" in out["violations"]


def test_empty_tree_fails_closed(tmp_path: Path) -> None:
    code, out = _run(tmp_path)
    assert code != 0
    assert "no product files scanned" in out["violations"]
