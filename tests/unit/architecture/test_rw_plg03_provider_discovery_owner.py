"""FRZ-PLG-03 / AFS-W3-20: installed-plugin discovery has one owner module."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

pytestmark = [pytest.mark.unit, pytest.mark.gate]

_REPO_ROOT = Path(__file__).resolve().parents[3]
_SCAN_ROOTS = ("intergrax", "agents", "applications")
_DISCOVERY_OWNER = "intergrax/core/plugins/discovery.py"
_METADATA_MODULES = frozenset({"importlib.metadata", "importlib_metadata"})


def _is_skipped(parts: tuple[str, ...]) -> bool:
    """Tests and vendored distribution mirrors are not product discovery sites."""
    if "tests" in parts:
        return True
    return len(parts) >= 4 and parts[0] == "applications" and parts[2:4] == ("docker", "runtime-context")


def _dotted(node: ast.expr) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return f"{_dotted(node.value)}.{node.attr}"
    return ""


def _discovers_installed_plugins(tree: ast.AST) -> bool:
    """True when a module reads installed entry points from distribution metadata."""
    module_aliases: set[str] = set()
    imported_names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "pkg_resources":
                    return True
                if alias.name in _METADATA_MODULES:
                    module_aliases.add(alias.asname or alias.name)
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            names = {alias.name for alias in node.names}
            if node.module == "pkg_resources":
                return True
            if node.module in _METADATA_MODULES:
                if names & {"entry_points", "*"}:
                    return True
                imported_names.update(alias.asname or alias.name for alias in node.names)
            elif node.module == "importlib":
                module_aliases.update(alias.asname or alias.name for alias in node.names if alias.name == "metadata")
    for node in ast.walk(tree):
        if not isinstance(node, ast.Attribute) or node.attr != "entry_points":
            continue
        if _dotted(node.value) in module_aliases:
            return True
        if isinstance(node.value, ast.Call) and _dotted(node.value.func).split(".")[0] in imported_names:
            return True
    return False


def _discovery_sites(repo_root: Path) -> list[str]:
    found: list[str] = []
    for root in _SCAN_ROOTS:
        for path in (repo_root / root).rglob("*.py"):
            relative = path.relative_to(repo_root)
            if _is_skipped(relative.parts):
                continue
            text = path.read_text(encoding="utf-8")
            if "metadata" not in text and "pkg_resources" not in text:
                continue
            if _discovers_installed_plugins(ast.parse(text)):
                found.append(relative.as_posix())
    return sorted(found)


def test_only_the_discovery_module_reads_installed_entry_points() -> None:
    assert _discovery_sites(_REPO_ROOT) == [_DISCOVERY_OWNER]


@pytest.mark.parametrize(
    "source",
    [
        "from importlib.metadata import entry_points\n",
        "from importlib_metadata import entry_points as eps\n",
        "import importlib.metadata\nimportlib.metadata.entry_points()\n",
        "import importlib.metadata as md\nmd.entry_points(group='x')\n",
        "from importlib import metadata\nmetadata.entry_points()\n",
        "from importlib.metadata import distribution\ndistribution('x').entry_points\n",
        "import pkg_resources\n",
    ],
)
def test_the_scan_reports_a_seeded_second_discovery_site(tmp_path: Path, source: str) -> None:
    rogue = tmp_path / "intergrax" / "runtime" / "rogue_discovery.py"
    rogue.parent.mkdir(parents=True)
    rogue.write_text(source, encoding="utf-8")
    assert _discovery_sites(tmp_path) == ["intergrax/runtime/rogue_discovery.py"]


def test_the_scan_ignores_unrelated_metadata_use() -> None:
    source = "from importlib.metadata import version\nversion('x')\nconference.entry_points\n"
    assert not _discovers_installed_plugins(ast.parse(source))
