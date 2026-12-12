# © Artur Czarnecki. All rights reserved.

"""PT-G01 (S7a) — direct-serving count gate (DP-19, EQOA-A4-040).

Direct ``uvicorn.run`` entrypoints are non-production and counted: the closed list below may shrink,
not grow. Production serving goes through ``run_hosted_application``, so the two production serving
commands must stay off the direct list.
"""

from __future__ import annotations

import ast
from collections import Counter
from pathlib import Path

import pytest

pytestmark = [pytest.mark.unit, pytest.mark.gate]

_REPO_ROOT = Path(__file__).resolve().parents[3]
_SCAN_ROOTS = ("intergrax", "agents", "applications", "scripts")

# Non-production direct entrypoints: path -> number of ``uvicorn.run`` calls.
_DIRECT_SERVING_SITES: dict[str, int] = {
    "applications/attestation_demo/host/main.py": 1,
    "applications/intergrax_assistant_application/host/main.py": 1,
    "applications/lab_application/host/main.py": 1,
    "applications/poc_template_application/host/main.py": 1,
    "intergrax/cli/run.py": 1,
    "intergrax/applications/harness/app.py": 1,
    "intergrax/applications/harness/external_project/app.py": 1,
}
# Production serving command -> (hosted facade it calls, module that hands over to the runner).
_PRODUCTION_SERVING_COMMANDS: dict[str, tuple[str, str]] = {
    "applications/local_workspace_application/host/main.py": (
        "run_local_workspace_hosted_application",
        "applications/local_workspace_application/hosting/foreground.py",
    ),
    "applications/governed_contractor_application/host/package_b_strict_production_serving_command.py": (
        "run_governed_contractor_hosted_strict_production_application",
        "applications/governed_contractor_application/hosting/__init__.py",
    ),
    "applications/legal_application/host/main.py": (
        "run_hosted_asgi_application",
        "intergrax/applications/_shared/hosted_asgi_serving.py",
    ),
    "applications/research_application/host/main.py": (
        "run_hosted_asgi_application",
        "intergrax/applications/_shared/hosted_asgi_serving.py",
    ),
}


def _is_excluded(parts: tuple[str, ...]) -> bool:
    mirror = len(parts) >= 4 and parts[0] == "applications" and parts[2:4] == ("docker", "runtime-context")
    return mirror or "tests" in parts


def _direct_serving_calls(source: str) -> int:
    """Count ``uvicorn.run`` calls, including module aliases and ``from uvicorn import run``."""
    tree = ast.parse(source)
    modules = {"uvicorn"}
    functions: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules |= {alias.asname for alias in node.names if alias.name == "uvicorn" and alias.asname}
        elif isinstance(node, ast.ImportFrom) and node.module == "uvicorn":
            functions |= {alias.asname or alias.name for alias in node.names if alias.name == "run"}
    count = 0
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if isinstance(func, ast.Name) and func.id in functions:
            count += 1
        elif (
            isinstance(func, ast.Attribute)
            and func.attr == "run"
            and isinstance(func.value, ast.Name)
            and func.value.id in modules
        ):
            count += 1
    return count


def _observed_sites(repo_root: Path) -> dict[str, int]:
    observed: Counter[str] = Counter()
    for root in _SCAN_ROOTS:
        for path in (repo_root / root).rglob("*.py"):
            relative = path.relative_to(repo_root)
            if _is_excluded(relative.parts):
                continue
            source = path.read_text(encoding="utf-8-sig", errors="replace")
            if "uvicorn" not in source:
                continue
            observed[relative.as_posix()] = _direct_serving_calls(source)
    return {path: count for path, count in observed.items() if count}


def _count_findings(observed: dict[str, int], allowed: dict[str, int]) -> list[str]:
    findings = [
        f"{path}: {observed.get(path, 0)} direct uvicorn.run call(s), recorded {allowed.get(path, 0)}"
        for path in set(observed) | set(allowed)
        if observed.get(path, 0) != allowed.get(path, 0)
    ]
    return sorted(findings)


def test_direct_serving_sites_match_the_closed_count() -> None:
    assert _count_findings(_observed_sites(_REPO_ROOT), _DIRECT_SERVING_SITES) == []


def _called_names(relative: str) -> set[str]:
    tree = ast.parse((_REPO_ROOT / relative).read_text(encoding="utf-8-sig"))
    return {node.func.id for node in ast.walk(tree) if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)}


def test_production_serving_commands_use_the_hosted_runner() -> None:
    assert not set(_PRODUCTION_SERVING_COMMANDS) & set(_DIRECT_SERVING_SITES)
    for command, (facade, facade_module) in _PRODUCTION_SERVING_COMMANDS.items():
        assert facade in _called_names(command), f"{command}: does not call {facade}"
        assert "run_hosted_application" in _called_names(facade_module), facade_module


@pytest.mark.parametrize(
    "source",
    [
        "import uvicorn\nuvicorn.run(app)\n",
        "import uvicorn as server\nserver.run(app)\n",
        "from uvicorn import run as serve\nserve(app)\n",
    ],
    ids=["attribute", "module-alias", "from-import"],
)
def test_seeded_direct_serving_entrypoint_is_reported(tmp_path: Path, source: str) -> None:
    relative = "applications/zz_new_application/host/main.py"
    (tmp_path / relative).parent.mkdir(parents=True)
    (tmp_path / relative).write_text(source, encoding="utf-8")

    assert _count_findings(_observed_sites(tmp_path), {}) == [f"{relative}: 1 direct uvicorn.run call(s), recorded 0"]


def test_seeded_stale_record_is_reported() -> None:
    assert _count_findings({}, {"applications/gone/host/main.py": 1}) == [
        "applications/gone/host/main.py: 0 direct uvicorn.run call(s), recorded 1",
    ]
