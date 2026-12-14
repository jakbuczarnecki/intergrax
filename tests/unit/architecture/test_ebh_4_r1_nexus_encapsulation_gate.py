# © Artur Czarnecki. All rights reserved.

"""EBH-4-R1 — Execution Engine exclusive Nexus ownership gates."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

pytestmark = [pytest.mark.unit, pytest.mark.gate]

_REPO = Path(__file__).resolve().parents[3]
_INTERGRAX = _REPO / "intergrax"
_EE_ZONES = (
    _INTERGRAX / "runtime" / "execution",
    _INTERGRAX / "runtime" / "nexus",
)
_PRODUCTION_ROOTS = (
    _INTERGRAX,
    _REPO / "applications",
    _REPO / "agents",
)
_SKIP_DIR_PARTS = frozenset(
    {"tests", "testing_support", "__pycache__", "build", ".tmp"},
)


def _iter_production_py_files(
    roots: tuple[Path, ...] = _PRODUCTION_ROOTS,
) -> list[Path]:
    files: list[Path] = []
    for root in roots:
        if not root.exists():
            continue
        for path in root.rglob("*.py"):
            # Match only the parts below the scanned root, never the absolute
            # checkout location (a checkout under .tmp/build/tests stays scanned).
            rel_dirs = path.relative_to(root).parts[:-1]
            if any(part in _SKIP_DIR_PARTS for part in rel_dirs):
                continue
            if "docker" in rel_dirs and "runtime-context" in rel_dirs:
                continue
            files.append(path)
    if not files:
        raise AssertionError(f"production scan found no files under {[str(r) for r in roots]}")
    return sorted(files)


def _in_ee_zone(path: Path) -> bool:
    try:
        rel = path.relative_to(_INTERGRAX)
    except ValueError:
        return False
    posix = rel.as_posix()
    return posix.startswith("runtime/execution/") or posix.startswith("runtime/nexus/")


def _imports_nexus_module(tree: ast.AST) -> bool:
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            if node.module == "intergrax.runtime.nexus" or node.module.startswith("intergrax.runtime.nexus."):
                return True
            if node.module == "intergrax.runtime" and any(a.name == "nexus" for a in node.names):
                return True
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "intergrax.runtime.nexus" or alias.name.startswith("intergrax.runtime.nexus."):
                    return True
    return False


def _imports_nexus_loop(tree: ast.AST) -> bool:
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == "intergrax.runtime.nexus.nexus_loop":
            for alias in node.names:
                if alias.name == "NexusLoop":
                    return True
    return False


def _nexus_loop_construction_count(tree: ast.AST) -> int:
    count = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "NexusLoop":
            count += 1
    return count


def test_ebh_4_r1_application_nexus_factory_removed() -> None:
    assert not (_INTERGRAX / "applications" / "_shared" / "nexus_factory.py").exists()


def test_ebh_4_r1_runtime_task_does_not_import_nexus_loop() -> None:
    worker = _INTERGRAX / "runtime" / "task" / "nexus_worker_execution.py"
    tree = ast.parse(worker.read_text(encoding="utf-8-sig"), filename=str(worker))
    assert not _imports_nexus_loop(tree)
    assert _nexus_loop_construction_count(tree) == 0


def test_ebh_4_r1_production_nexus_imports_outside_ee_are_zero() -> None:
    violations: list[str] = []
    for path in _iter_production_py_files():
        if _in_ee_zone(path):
            continue
        try:
            tree = ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
        except OSError:
            continue
        if _imports_nexus_module(tree):
            violations.append(path.relative_to(_REPO).as_posix())
    assert violations == [], f"runtime.nexus imports outside EE: {violations}"


def test_ebh_4_r1_import_gate_detects_fixture_violation(tmp_path: Path) -> None:
    fixture = tmp_path / "fake_production_leak.py"
    fixture.write_text(
        "from intergrax.runtime.nexus.nexus_loop import NexusLoop\n",
        encoding="utf-8",
    )
    tree = ast.parse(fixture.read_text(encoding="utf-8"), filename=str(fixture))
    assert _imports_nexus_module(tree)


def test_ebh_4_r1_scenario_runtime_public_surface_has_no_orchestration_materialization() -> None:
    scenario = _INTERGRAX / "applications" / "_shared" / "scenario_runtime_baseline.py"
    tree = ast.parse(scenario.read_text(encoding="utf-8-sig"), filename=str(scenario))
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == "ScenarioRuntimeComposition":
            for item in node.body:
                if isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name):
                    if item.target.id == "orchestration":
                        pytest.fail(
                            "ScenarioRuntimeComposition must not expose orchestration materialization",
                        )


def test_ebh_4_r1_nexus_loop_construction_outside_ee_is_zero() -> None:
    violations: list[str] = []
    for path in _iter_production_py_files():
        if _in_ee_zone(path):
            continue
        if path.name in {"app.py"} and "debug" in path.parts:
            continue
        if path.name == "workflow.py" and "experiments" in path.parts:
            continue
        if path.name == "organization_worker.py" and "lab" in path.parts:
            continue
        try:
            tree = ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
        except OSError:
            continue
        count = _nexus_loop_construction_count(tree)
        if count:
            rel = path.relative_to(_REPO).as_posix()
            violations.append(f"{rel}: NexusLoop()={count}")
    assert violations == []


def test_ebh_4_r1_neutral_contracts_do_not_import_nexus() -> None:
    violations: list[str] = []
    contracts_root = _INTERGRAX / "contracts"
    for path in contracts_root.rglob("*.py"):
        try:
            tree = ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
        except OSError:
            continue
        if _imports_nexus_module(tree):
            violations.append(path.relative_to(_REPO).as_posix())
    assert violations == [], f"contracts import Nexus: {violations}"


def test_ebh_4_r1_worker_no_reference_allowing_admission() -> None:
    worker = _INTERGRAX / "runtime" / "task" / "nexus_worker_execution.py"
    source = worker.read_text(encoding="utf-8-sig")
    assert "build_reference_allowing_root_execution_authority_admission" not in source


def _seed(root: Path, rel: str, text: str) -> None:
    target = root / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding="utf-8")


def test_ebh_4_r1_scan_not_blinded_by_absolute_checkout_path(tmp_path: Path) -> None:
    for blind in (".tmp", "build", "tests"):
        root = tmp_path / blind / "checkout" / "intergrax"
        _seed(root, "leak.py", "from intergrax.runtime.nexus.nexus_loop import NexusLoop\n")
        files = _iter_production_py_files((root,))
        assert [f.name for f in files] == ["leak.py"]


def test_ebh_4_r1_scan_still_skips_relative_skip_dirs(tmp_path: Path) -> None:
    root = tmp_path / "intergrax"
    _seed(root, "ok.py", "x = 1\n")
    _seed(root, "tests/t.py", "x = 1\n")
    _seed(root, "build/b.py", "x = 1\n")
    _seed(root, "docker/runtime-context/d.py", "x = 1\n")
    assert [f.name for f in _iter_production_py_files((root,))] == ["ok.py"]


def test_ebh_4_r1_scan_fails_when_no_files_found(tmp_path: Path) -> None:
    root = tmp_path / "intergrax"
    _seed(root, "tests/only.py", "x = 1\n")
    with pytest.raises(AssertionError, match="no files"):
        _iter_production_py_files((root,))
    with pytest.raises(AssertionError, match="no files"):
        _iter_production_py_files((tmp_path / "missing",))


@pytest.mark.parametrize(
    "source",
    [
        "from intergrax.runtime import nexus\n",
        "from intergrax.runtime import nexus as nx\n",
        "from intergrax.runtime import other, nexus\n",
    ],
)
def test_ebh_4_r1_detects_from_runtime_import_nexus(source: str) -> None:
    assert _imports_nexus_module(ast.parse(source))


def test_ebh_4_r1_runtime_import_of_other_module_is_not_flagged() -> None:
    assert not _imports_nexus_module(ast.parse("from intergrax.runtime import task\n"))
