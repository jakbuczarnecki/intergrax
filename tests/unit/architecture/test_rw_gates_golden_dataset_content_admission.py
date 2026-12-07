# © Artur Czarnecki. All rights reserved.

"""NOT_COMPOSED gate for golden dataset content (PDC-D5-R002, T-IGX-189-A).

No production module loads the content behind ``GoldenDatasetAsset.storage_ref``, so there
is no loader to enforce ``verify_content`` in. This gate fails as soon as one appears
without it: a module that reads ``storage_ref``, or a new module that takes up the golden
dataset contracts, must call ``verify_content`` on the loaded bytes before use.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[3]
SCAN_ROOTS = ("intergrax", "agents", "applications", "scripts", "platform_proofs")
CONTRACT_MODULE = "intergrax/runtime/architecture/evaluation_assets.py"
# Modules that handle asset metadata only. They are still checked for ``storage_ref`` reads.
METADATA_ONLY_MODULES = frozenset(
    {
        "intergrax/runtime/architecture/__init__.py",
        "intergrax/runtime/adaptive/governance_pipeline.py",
        "scripts/release/phase_v_governance_report.py",
    }
)
_ASSET_NAMES = frozenset({"GoldenDatasetAsset", "EvaluationAssetBundle"})


def _reads_storage_ref(node: ast.AST) -> bool:
    if isinstance(node, ast.Attribute):
        return node.attr == "storage_ref" and isinstance(node.ctx, ast.Load)
    if isinstance(node, ast.Subscript):
        return isinstance(node.slice, ast.Constant) and node.slice.value == "storage_ref"
    return False


def _names_asset_contract(node: ast.AST) -> bool:
    if isinstance(node, ast.alias):
        return node.name in _ASSET_NAMES
    if isinstance(node, ast.Name):
        return node.id in _ASSET_NAMES
    return isinstance(node, ast.Attribute) and node.attr in _ASSET_NAMES


def _calls_verify_content(node: ast.AST) -> bool:
    return isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "verify_content"


def unverified_dataset_consumers(root: Path) -> list[str]:
    """Return modules under ``root`` that consume golden datasets without ``verify_content``."""
    offenders: list[str] = []
    for scan_root in SCAN_ROOTS:
        for path in sorted((root / scan_root).rglob("*.py")):
            relative = path.relative_to(root).as_posix()
            if relative == CONTRACT_MODULE:
                continue
            source = path.read_text(encoding="utf-8-sig", errors="replace")
            if "storage_ref" not in source and not any(name in source for name in _ASSET_NAMES):
                continue
            nodes = list(ast.walk(ast.parse(source, filename=relative)))
            consumes = any(_reads_storage_ref(node) for node in nodes) or (
                relative not in METADATA_ONLY_MODULES and any(_names_asset_contract(node) for node in nodes)
            )
            if consumes and not any(_calls_verify_content(node) for node in nodes):
                offenders.append(relative)
    return offenders


def _module(root: Path, relative: str, source: str) -> None:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(source, encoding="utf-8")


def test_nt_rw_gates_golden_dataset_content_has_no_unverified_consumer() -> None:
    assert unverified_dataset_consumers(REPO_ROOT) == [], (
        "golden dataset consumer without content admission: call "
        "GoldenDatasetAsset.verify_content(content) on the loaded bytes before use (PDC-D5-R002)"
    )


@pytest.mark.parametrize(
    ("relative", "source"),
    [
        ("intergrax/eval/loader.py", "def load(asset):\n    return open(asset.storage_ref, 'rb').read()\n"),
        ("agents/a/loader.py", "def load(row):\n    return row['storage_ref']\n"),
        ("applications/a/use.py", "from x import GoldenDatasetAsset\n"),
        ("scripts/release/use.py", "def run(m):\n    return m.EvaluationAssetBundle()\n"),
        (
            "intergrax/runtime/adaptive/governance_pipeline.py",
            "def load(asset):\n    return asset.storage_ref\n",
        ),
    ],
)
def test_nt_rw_gates_unverified_golden_dataset_consumer_is_reported(tmp_path: Path, relative: str, source: str) -> None:
    _module(tmp_path, relative, source)

    assert unverified_dataset_consumers(tmp_path) == [relative]


def test_golden_dataset_consumer_that_verifies_content_passes(tmp_path: Path) -> None:
    _module(
        tmp_path,
        "intergrax/eval/loader.py",
        "def load(asset, read):\n"
        "    content = read(asset.storage_ref)\n"
        "    asset.verify_content(content)\n"
        "    return content\n",
    )

    assert unverified_dataset_consumers(tmp_path) == []
