# © Artur Czarnecki. All rights reserved.

"""Golden dataset content admission gate (PDC-D5-R002, T-IGX-189-A, T-IGX-211-A).

Content behind ``GoldenDatasetAsset.storage_ref`` is admitted by ``load_golden_dataset``, which calls
``verify_content`` on the bytes; the Phase V governance report loads every dataset of its bundle through
it. This gate fails when either piece disappears, or when another module reads ``storage_ref`` or takes up
the golden dataset contracts without calling ``verify_content``.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

pytestmark = [pytest.mark.unit, pytest.mark.gate]

REPO_ROOT = Path(__file__).resolve().parents[3]
SCAN_ROOTS = ("intergrax", "agents", "applications", "scripts", "platform_proofs")
CONTRACT_MODULE = "intergrax/runtime/architecture/evaluation_assets.py"
ADMISSION_MODULE = "intergrax/runtime/architecture/golden_dataset_admission.py"
ADMISSION_FUNCTION = "load_golden_dataset"
ADMISSION_COMPOSITION = "scripts/release/phase_v_governance_report.py"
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


def _calls_admission(node: ast.AST) -> bool:
    return isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == ADMISSION_FUNCTION


def _missing_admission(root: Path) -> list[str]:
    missing: list[str] = []
    module = root / ADMISSION_MODULE
    body = ast.parse(module.read_text(encoding="utf-8-sig")).body if module.is_file() else []
    functions = [n for n in body if isinstance(n, ast.FunctionDef) and n.name == ADMISSION_FUNCTION]
    if not any(_calls_verify_content(node) for function in functions for node in ast.walk(function)):
        missing.append(f"verified loader {ADMISSION_FUNCTION}")
    composition = root / ADMISSION_COMPOSITION
    tree = ast.parse(composition.read_text(encoding="utf-8-sig") if composition.is_file() else "")
    if not any(_calls_admission(node) for node in ast.walk(tree)):
        missing.append(f"admission call in {ADMISSION_COMPOSITION}")
    return missing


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


def missing_anchors(root: Path) -> list[str]:
    """Return what the gate relies on that is gone; a non-empty result means it could pass vacuously."""
    missing: list[str] = []
    for scan_root in SCAN_ROOTS:
        if next((root / scan_root).rglob("*.py"), None) is None:
            missing.append(f"scan root {scan_root}")
    contract = root / CONTRACT_MODULE
    if not contract.is_file():
        missing.append(f"module {CONTRACT_MODULE}")
    else:
        tree = ast.parse(contract.read_text(encoding="utf-8-sig"))
        classes = {node.name: node for node in tree.body if isinstance(node, ast.ClassDef)}
        missing.extend(f"class {name}" for name in sorted(_ASSET_NAMES - classes.keys()))
        body = classes["GoldenDatasetAsset"].body if "GoldenDatasetAsset" in classes else []
        fields = {n.target.id for n in body if isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name)}
        if "storage_ref" not in fields:
            missing.append("field GoldenDatasetAsset.storage_ref")
        if "verify_content" not in {n.name for n in body if isinstance(n, ast.FunctionDef)}:
            missing.append("method GoldenDatasetAsset.verify_content")
    for relative in sorted(METADATA_ONLY_MODULES):
        path = root / relative
        if relative.split("/")[0] not in SCAN_ROOTS or not path.is_file():
            missing.append(f"module {relative}")
            continue
        tree = ast.parse(path.read_text(encoding="utf-8-sig"))
        if not any(_names_asset_contract(node) for node in ast.walk(tree)):
            missing.append(f"asset contract use in {relative}")
    return missing + _missing_admission(root)


def _module(root: Path, relative: str, source: str) -> None:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(source, encoding="utf-8")


def test_nt_rw_gates_golden_dataset_content_has_no_unverified_consumer() -> None:
    assert unverified_dataset_consumers(REPO_ROOT) == [], (
        "golden dataset consumer without content admission: call "
        "GoldenDatasetAsset.verify_content(content) on the loaded bytes before use (PDC-D5-R002)"
    )


def test_nt_rw_gates_golden_dataset_gate_anchors_exist() -> None:
    assert missing_anchors(REPO_ROOT) == [], (
        "the golden dataset gate lost its target: update its constants and names with the contract (PDC-D5-R002)"
    )


def _anchored_tree(root: Path) -> None:
    for scan_root in SCAN_ROOTS:
        _module(root, f"{scan_root}/placeholder.py", "")
    _module(
        root,
        CONTRACT_MODULE,
        "class GoldenDatasetAsset:\n"
        "    storage_ref: str\n"
        "    def verify_content(self, content):\n"
        "        pass\n"
        "class EvaluationAssetBundle:\n"
        "    pass\n",
    )
    for relative in METADATA_ONLY_MODULES:
        _module(root, relative, "from x import GoldenDatasetAsset\n")
    _module(root, ADMISSION_MODULE, "def load_golden_dataset(asset, reader):\n    asset.verify_content(b'')\n")
    _module(root, ADMISSION_COMPOSITION, "from x import GoldenDatasetAsset\nload_golden_dataset(a, b)\n")


@pytest.mark.parametrize(
    ("old", "new", "expected"),
    [
        ("class GoldenDatasetAsset", "class GoldenSet", "class GoldenDatasetAsset"),
        ("class EvaluationAssetBundle", "class AssetBundle", "class EvaluationAssetBundle"),
        ("storage_ref", "storage_uri", "field GoldenDatasetAsset.storage_ref"),
        ("verify_content", "check_content", "method GoldenDatasetAsset.verify_content"),
    ],
)
def test_nt_rw_gates_renamed_contract_is_reported(tmp_path: Path, old: str, new: str, expected: str) -> None:
    _anchored_tree(tmp_path)
    assert missing_anchors(tmp_path) == []
    contract = tmp_path / CONTRACT_MODULE
    contract.write_text(contract.read_text(encoding="utf-8").replace(old, new), encoding="utf-8")

    assert expected in missing_anchors(tmp_path)


@pytest.mark.parametrize(
    ("relative", "expected"),
    [
        ("platform_proofs/placeholder.py", "scan root platform_proofs"),
        (CONTRACT_MODULE, f"module {CONTRACT_MODULE}"),
        (
            "scripts/release/phase_v_governance_report.py",
            "module scripts/release/phase_v_governance_report.py",
        ),
    ],
)
def test_nt_rw_gates_moved_gate_target_is_reported(tmp_path: Path, relative: str, expected: str) -> None:
    _anchored_tree(tmp_path)
    (tmp_path / relative).unlink()

    assert expected in missing_anchors(tmp_path)


@pytest.mark.parametrize(
    ("relative", "old", "expected"),
    [
        (ADMISSION_MODULE, "asset.verify_content", f"verified loader {ADMISSION_FUNCTION}"),
        (ADMISSION_COMPOSITION, "load_golden_dataset(a, b)", f"admission call in {ADMISSION_COMPOSITION}"),
    ],
)
def test_nt_rw_gates_removed_admission_is_reported(tmp_path: Path, relative: str, old: str, expected: str) -> None:
    _anchored_tree(tmp_path)
    assert missing_anchors(tmp_path) == []
    path = tmp_path / relative
    path.write_text(path.read_text(encoding="utf-8").replace(old, "None"), encoding="utf-8")

    assert expected in missing_anchors(tmp_path)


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
