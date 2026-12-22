# © Artur Czarnecki. All rights reserved.

"""BND-03 — Tier-0 must not import agents/applications or name Tier-2/3 modules in CLI code."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
from scripts import check_no_upward_application_imports as upward

pytestmark = [pytest.mark.unit, pytest.mark.gate]

_REPO = Path(__file__).resolve().parents[3]
_TIER0 = _REPO / "intergrax"
_TIER0_CLI = _TIER0 / "cli"
# `intergrax init demo` copies this template into an external project; `echo` is that project's agent.
_SCAFFOLD_TEMPLATE_IMPORT = "intergrax/applications/harness/external_project/app.py: import_module('echo.echo_agent')"


def _tier23_roots(repo: Path) -> set[str]:
    roots = {"agents", "applications"}
    for tier in ("agents", "applications"):
        base = repo / tier
        if not base.is_dir():
            continue
        for child in base.iterdir():
            if child.is_dir() and (child / "__init__.py").is_file():
                roots.add(child.name)
    return roots


def _static_upward_imports(root: Path) -> list[str]:
    violations: list[str] = []
    for path in sorted(root.rglob("*.py")):
        rel = path.relative_to(_REPO).as_posix()
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".", 1)[0]
                if top in {"agents", "applications"}:
                    violations.append(f"{rel} -> {node.module}")
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".", 1)[0]
                    if top in {"agents", "applications"}:
                        violations.append(f"{rel} -> {alias.name}")
    return violations


def _imports_of_tier3_namespace(root: Path, repo: Path) -> list[str]:
    """Imports of ``intergrax.applications`` (Tier-3) from the rest of the ``intergrax`` package."""
    violations: list[str] = []
    tier3 = root / "applications"
    for path in sorted(root.rglob("*.py")):
        if path.is_relative_to(tier3):
            continue
        rel = path.relative_to(repo).as_posix()
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8-sig"))):
            if isinstance(node, ast.ImportFrom) and node.module:
                modules = [f"{node.module}.{alias.name}" for alias in node.names]
            elif isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            else:
                continue
            violations.extend(
                f"{rel} -> {module}"
                for module in modules
                if module == "intergrax.applications" or module.startswith("intergrax.applications.")
            )
    return violations


def _cli_tier23_module_string_violations(repo: Path) -> list[str]:
    tier_roots = _tier23_roots(repo)
    violations: list[str] = []
    if not _TIER0_CLI.is_dir():
        return violations
    for path in sorted(_TIER0_CLI.rglob("*.py")):
        rel = path.relative_to(_REPO).as_posix()
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                value = node.value
                if "." in value:
                    head = value.split(".", 1)[0]
                    if head in tier_roots and not value.startswith("intergrax."):
                        violations.append(f"{rel}: literal {value!r}")
    return violations


def _dynamic_upward_imports(root: Path, repo: Path) -> list[str]:
    tier_roots = _tier23_roots(repo)
    violations: list[str] = []
    for path in sorted(root.rglob("*.py")):
        rel = path.relative_to(repo).as_posix()
        tree = ast.parse(path.read_text(encoding="utf-8-sig"))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call) or not node.args:
                continue
            func = node.func
            if isinstance(func, ast.Attribute):
                name = func.attr
            elif isinstance(func, ast.Name):
                name = func.id
            else:
                continue
            arg = node.args[0]
            if name not in {"import_module", "__import__"} or not isinstance(arg, ast.Constant):
                continue
            if isinstance(arg.value, str) and arg.value.split(".", 1)[0] in tier_roots:
                violations.append(f"{rel}: {name}({arg.value!r})")
    return violations


def test_tier0_has_no_dynamic_upward_imports() -> None:
    assert _dynamic_upward_imports(_TIER0, _REPO) == [_SCAFFOLD_TEMPLATE_IMPORT]


@pytest.mark.parametrize(
    "call",
    ['importlib.import_module("applications.foo")', '__import__("agents.bar")'],
)
def test_negative_control_dynamic_upward_import_outside_cli_detected(tmp_path: Path, call: str) -> None:
    fake = tmp_path / "intergrax" / "runtime" / "fake.py"
    fake.parent.mkdir(parents=True)
    fake.write_text(f"import importlib\n{call}\n", encoding="utf-8")
    assert len(_dynamic_upward_imports(tmp_path / "intergrax", tmp_path)) == 1


def test_tier0_has_no_static_upward_imports() -> None:
    assert _static_upward_imports(_TIER0) == []


def test_tier0_cli_has_no_tier2_tier3_module_strings() -> None:
    assert _cli_tier23_module_string_violations(_REPO) == []


def test_negative_control_static_upward_import_detected(tmp_path: Path) -> None:
    snippet = "from applications.foo import bar\n"
    fake = tmp_path / "intergrax" / "fake.py"
    fake.parent.mkdir(parents=True)
    fake.write_text(snippet, encoding="utf-8")
    violations = _static_upward_imports(tmp_path / "intergrax")
    assert any("applications.foo" in item for item in violations)


def test_intergrax_applications_path_not_flagged(tmp_path: Path) -> None:
    snippet = 'x = "intergrax.applications._shared"\n'
    fake = tmp_path / "intergrax" / "cli" / "x.py"
    fake.parent.mkdir(parents=True)
    fake.write_text(snippet, encoding="utf-8")
    assert _cli_tier23_module_string_violations(tmp_path) == []


def test_lower_tiers_do_not_import_intergrax_applications() -> None:
    assert _imports_of_tier3_namespace(_TIER0, _REPO) == []


@pytest.mark.parametrize(
    "snippet",
    [
        "from intergrax.applications._shared.x import y\n",
        "from intergrax import applications\n",
        "def f() -> None:\n    import intergrax.applications.harness\n",
    ],
)
def test_negative_control_tier3_namespace_import_detected(tmp_path: Path, snippet: str) -> None:
    fake = tmp_path / "intergrax" / "runtime" / "fake.py"
    fake.parent.mkdir(parents=True)
    fake.write_text(snippet, encoding="utf-8")
    assert len(_imports_of_tier3_namespace(tmp_path / "intergrax", tmp_path)) == 1


def test_application_import_check_covers_all_of_intergrax_and_is_clean() -> None:
    assert upward.REPO_ROOT / "intergrax" in upward.SCAN_ROOTS
    assert upward.main() == 0


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("import applications.demo\n", True),
        ("from intergrax.applications import host\n", True),
        ("from intergrax import applications\n", True),
        ("def f() -> None:\n    from applications.demo import host\n", True),
        ('TEMPLATE = """\nfrom applications.demo import host\n"""\n', False),
        ("from intergrax.runtime import nexus\n", False),
    ],
)
def test_application_import_check_reads_real_imports_only(source: str, expected: bool) -> None:
    assert upward.imports_application(source) is expected


@pytest.mark.parametrize(
    ("source", "package", "expected"),
    [
        ("from ..applications import host\n", "intergrax.runtime", True),
        ("from ..applications.demo import host\n", "intergrax.runtime", True),
        ("from .. import applications\n", "intergrax.runtime", True),
        ("from ... import applications\n", "intergrax.runtime.nexus", True),
        ("from ...applications import host\n", "intergrax.runtime.nexus", True),
        ("def f() -> None:\n    from ..applications import host\n", "intergrax.runtime", True),
        ("from . import applications\n", "intergrax", True),
        ("from .applications import host\n", "intergrax", True),
        ("from .applications import host\n", "intergrax.runtime", False),
        ("from .. import runtime\n", "intergrax.runtime", False),
        ("from ..runtime import nexus\n", "intergrax.agents", False),
        ("from ..applications import host\n", "agents.demo", False),
        ("from ....applications import host\n", "intergrax.runtime", False),
    ],
)
def test_application_import_check_resolves_relative_imports(source: str, package: str, expected: bool) -> None:
    assert upward.imports_application(source, package=package) is expected


def test_application_import_check_flags_a_relative_import_in_a_scanned_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = tmp_path / "intergrax" / "runtime" / "fake.py"
    fake.parent.mkdir(parents=True)
    fake.write_text("from ..applications import host\n", encoding="utf-8")
    monkeypatch.setattr(upward, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(upward, "SCAN_ROOTS", (tmp_path / "intergrax",))
    monkeypatch.setattr(upward, "TIER3_NAMESPACE", tmp_path / "intergrax" / "applications")
    assert upward.main() == 1


def _top_level_tier_modules(repo: Path) -> set[str]:
    """Names importable from ``applications/`` or ``agents/`` placed directly on ``sys.path``."""
    names: set[str] = set()
    for tier in ("agents", "applications"):
        for child in (repo / tier).glob("*"):
            if child.is_dir() and (child / "__init__.py").is_file():
                names.add(child.name)
            elif child.suffix == ".py" and child.stem != "__init__":
                names.add(child.stem)
    return names


def _references_to_top_level_tier_modules(root: Path, repo: Path) -> list[str]:
    names = _top_level_tier_modules(repo)
    violations: list[str] = []
    for path in sorted(root.rglob("*.py")):
        rel = path.relative_to(repo).as_posix()
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8-sig"))):
            modules: list[str] = []
            if isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                modules = [node.module]
            elif isinstance(node, ast.Call) and node.args:
                func = node.func
                name = func.attr if isinstance(func, ast.Attribute) else func.id if isinstance(func, ast.Name) else ""
                arg = node.args[0]
                if name in {"import_module", "__import__"} and isinstance(arg, ast.Constant):
                    modules = [arg.value] if isinstance(arg.value, str) else []
            violations.extend(f"{rel} -> {module}" for module in modules if module.split(".", 1)[0] in names)
    return violations


def test_tier0_names_no_top_level_tier2_tier3_module() -> None:
    assert _references_to_top_level_tier_modules(_TIER0, _REPO) == [
        "intergrax/applications/harness/external_project/app.py -> echo.echo_agent"
    ]


@pytest.mark.parametrize("tier", ["applications", "agents"])
@pytest.mark.parametrize(
    "source",
    [
        "import tier_module",
        "from tier_module import thing",
        'importlib.import_module("tier_module")',
        '__import__("tier_module")',
    ],
)
def test_negative_control_top_level_tier_module_detected(tmp_path: Path, tier: str, source: str) -> None:
    (tmp_path / tier).mkdir()
    (tmp_path / tier / "tier_module.py").write_text("", encoding="utf-8")
    fake = tmp_path / "intergrax" / "fake.py"
    fake.parent.mkdir()
    fake.write_text(source + "\n", encoding="utf-8")

    assert _references_to_top_level_tier_modules(tmp_path / "intergrax", tmp_path) == [
        "intergrax/fake.py -> tier_module"
    ]
