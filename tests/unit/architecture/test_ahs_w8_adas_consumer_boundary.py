# © Artur Czarnecki. All rights reserved.

"""AHS-W8-01: code outside the ADAS package imports only its public contract module."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

pytestmark = [pytest.mark.unit, pytest.mark.gate]

_ROOT = Path(__file__).resolve().parents[3]
_PACKAGE = "intergrax.runtime.adaptive.agent_design_search"
_PUBLIC = f"{_PACKAGE}.public_contract"
_SCANNED = ("intergrax", "agents", "applications", "scripts")
# Repository path -> reason. A composition root that needs internals is listed here, file by file.
_ALLOWED: dict[str, str] = {
    "scripts/qualification/ahe_w4/experience_effect_run.py": (
        "W4-04 LAB comparison composition: composes the experience service, the W2 controller, the "
        "durable stores and the effect meter; the public contract offers no constructors for them"
    ),
    "scripts/qualification/ahe_w7/campaign_production.py": (
        "W7 LAB host composition: builds the W2 controller, its arm strategies and the experience "
        "composition over the Execution-owned root port; the public contract offers none of them"
    ),
    "scripts/qualification/ahe_w7/lab_host.py": (
        "W7 LAB host composition: constructs the durable W2 stores, journals, static gate, cost "
        "bound and accounting adapter of a search; the public contract offers no constructors"
    ),
    "scripts/qualification/ahe_w7/campaign.py": (
        "W7 campaign runner, not a composition root: imports only the constant "
        "W2_ALLOWED_MAX_PARALLEL_NODES for the class-fit configuration grid; the import stays because the "
        "file is a held path and a source repair needs its own approved exception"
    ),
    "scripts/qualification/ahe_w8/scenario_evidence.py": (
        "W8-04 LAB promotion composition and report reader: composes the promotion and experience "
        "services over the run's stores and reads the owner stores back; the import stays because the "
        "file is a held path and a source repair needs its own approved exception"
    ),
    "scripts/qualification/ahe_w8/scenario_report.py": (
        "W8-04 report model, not a composition root: imports only the enum AdasStage to require one entry "
        "per stage; the import stays because the file is a held path and a source repair needs its own "
        "approved exception"
    ),
    "scripts/qualification/ahe_w8/scenario_runner.py": (
        "W8-04 scenario runner, not a composition root of ADAS internals: imports only the helper "
        "approval_reference_id, the exception PromotionError and the enum PromotionStage; the import "
        "stays because the file is a held path and a source repair needs its own approved exception"
    ),
}


def _internal(module: str) -> bool:
    inside = module == _PACKAGE or module.startswith(f"{_PACKAGE}.")
    return inside and module != _PUBLIC and not module.startswith(f"{_PUBLIC}.")


def _violations(source: str, path: str) -> list[str]:
    """Internal ADAS modules imported by ``source``; ``path`` resolves relative imports."""
    package = Path(path).parent.parts
    found: list[str] = []
    for node in ast.walk(ast.parse(source, filename=path)):
        if isinstance(node, ast.Import):
            found.extend(alias.name for alias in node.names if _internal(alias.name))
        elif isinstance(node, ast.ImportFrom):
            base = list(package[: len(package) - node.level + 1]) if node.level else []
            module = ".".join(base + ([node.module] if node.module else []))
            if module == _PACKAGE or f"{_PACKAGE}".startswith(f"{module}."):
                names = [f"{module}.{alias.name}" for alias in node.names]
                found.extend(name for name in names if _internal(name))
            elif _internal(module):
                found.append(module)
        elif isinstance(node, ast.Call) and node.args:
            called = getattr(node.func, "attr", getattr(node.func, "id", None))
            target = node.args[0]
            if called in {"import_module", "__import__"} and isinstance(target, ast.Constant):
                if isinstance(target.value, str) and _internal(target.value):
                    found.append(target.value)
    return found


def test_consumers_import_only_the_public_contract() -> None:
    offenders: dict[str, list[str]] = {}
    for root in _SCANNED:
        for file in sorted((_ROOT / root).rglob("*.py")):
            path = file.relative_to(_ROOT).as_posix()
            if path.startswith(_PACKAGE.replace(".", "/") + "/") or path in _ALLOWED:
                continue
            found = _violations(file.read_text(encoding="utf-8-sig"), path)
            if found:
                offenders[path] = found
    assert not offenders


@pytest.mark.parametrize(
    "source",
    (
        f"import {_PACKAGE}.contracts",
        f"from {_PACKAGE}.multi_criteria import ArmEvidence",
        f"from {_PACKAGE} import AgentDesignObjective",
        "from intergrax.runtime.adaptive import agent_design_search",
        "from .agent_design_search.contracts import AdasChangeScope",
        f"import_module('{_PACKAGE}.w2_store')",
    ),
)
def test_the_check_fails_on_an_internal_import(source: str) -> None:
    assert _violations(source, "intergrax/runtime/adaptive/consumer.py")


@pytest.mark.parametrize(
    "source",
    (
        f"from {_PUBLIC} import AdasSearchRequest",
        f"from {_PACKAGE} import public_contract",
        f"import {_PUBLIC}",
        "from intergrax.runtime.adaptive.utility import compute_utility",
    ),
)
def test_the_check_admits_the_public_contract(source: str) -> None:
    assert not _violations(source, "intergrax/runtime/adaptive/consumer.py")
