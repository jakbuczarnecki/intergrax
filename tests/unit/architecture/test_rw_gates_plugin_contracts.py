"""T-IGX-043-J plugin contract gates (NT-PLG-02-2, NT-PLG-07-1).

NT-PLG-01-1 and NT-PLG-02-1 are covered by existing tests (see the ticket).
"""

from __future__ import annotations

import ast
from collections.abc import Iterator
from pathlib import Path

import pytest
from intergrax.tools.core.contracts import ToolContract
from intergrax.tools.registry import catalog
from intergrax.tools.registry.factory import (
    ToolBundleManifestViolation,
    build_registry_from_profile,
)
from intergrax.tools.registry.profile import ToolProfile
from intergrax.tools.registry.runtime import ToolRegistry
from pydantic import BaseModel

pytestmark = pytest.mark.unit

_REPO = Path(__file__).resolve().parents[3]
_PRODUCT_ROOTS = ("intergrax", "agents", "applications")
_LLM_REGISTRY_OWNER = "intergrax/llm_adapters/"
_LLM_REGISTRATION_TYPES = ("LLMAdapterFactory", "LLMAdapterRegistrationSpec")
_LLM_REGISTRY_STATE = (
    "_factories",
    "_external_operation_seam_factories",
    "_external_operation_capabilities",
)


def _llm_registration_bypasses(path: str, source: str) -> Iterator[str]:
    """Provider registration surfaces that do not go through ``LLMAdapterRegistry``."""
    if path.startswith(_LLM_REGISTRY_OWNER):
        return
    for node in ast.walk(ast.parse(source)):
        if (
            isinstance(node, ast.Attribute)
            and node.attr in _LLM_REGISTRY_STATE
            and isinstance(node.value, ast.Name)
            and node.value.id == "LLMAdapterRegistry"
        ):
            yield f"{path}:{node.lineno} touches LLMAdapterRegistry.{node.attr}"
        if isinstance(node, ast.FunctionDef) and node.name.startswith("register"):
            args = (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs)
            annotations = " ".join(ast.unparse(a.annotation) for a in args if a.annotation)
            if any(name in annotations for name in _LLM_REGISTRATION_TYPES):
                body = ast.unparse(node)
                if "LLMAdapterRegistry." not in body:
                    yield f"{path}:{node.lineno} parallel provider registration {node.name}"
        if (
            isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and node.value.startswith(("intergrax.llm_provider", "intergrax.llm_adapter_plugin"))
        ):
            yield f"{path}:{node.lineno} provider plugin group {node.value!r}"


def test_nt_plg_02_2_no_provider_registration_path_outside_llm_adapter_registry() -> None:
    findings: list[str] = []
    for root in _PRODUCT_ROOTS:
        for file in sorted((_REPO / root).rglob("*.py")):
            rel = file.relative_to(_REPO).as_posix()
            source = file.read_text(encoding="utf-8-sig")
            if "LLMAdapter" in source or "intergrax.llm_" in source:
                findings.extend(_llm_registration_bypasses(rel, source))
    assert findings == []


@pytest.mark.parametrize(
    "seeded",
    [
        "def register_provider(name: str, factory: LLMAdapterFactory):\n    _MINE[name] = factory\n",
        "LLMAdapterRegistry._factories['x'] = object\n",
        "GROUP = 'intergrax.llm_providers'\n",
    ],
)
def test_nt_plg_02_2_gate_detects_seeded_bypass(seeded: str) -> None:
    assert list(_llm_registration_bypasses("applications/seeded.py", seeded))


class _Payload(BaseModel):
    value: str = ""


def _contract(tool_id: str) -> ToolContract:
    return ToolContract(
        tool_id=tool_id,
        name=tool_id,
        description=tool_id,
        input_schema=_Payload,
        output_schema=_Payload,
        error_mapping={},
        side_effects=False,
    )


def _bundle(bundle_id: str, declared: tuple[str, ...], registers: tuple[str, ...]):
    def _register(registry: ToolRegistry, _ctx: object) -> None:
        for tool_id in registers:
            registry.unregister(tool_id)
            registry.register(_contract(tool_id), object())  # type: ignore[arg-type]

    return catalog.ToolBundleEntry(bundle_id=bundle_id, tool_ids=declared, register=_register)


def _build(monkeypatch: pytest.MonkeyPatch, *entries: catalog.ToolBundleEntry) -> ToolRegistry:
    monkeypatch.setattr(catalog, "_CATALOG", {entry.bundle_id: entry for entry in entries})
    target = ToolRegistry()
    build_registry_from_profile(
        ToolProfile(enabled_bundles=[entry.bundle_id for entry in entries]),
        registry=target,
    )
    return target


def test_nt_plg_07_1_declared_capability_is_registered(monkeypatch: pytest.MonkeyPatch) -> None:
    target = _build(monkeypatch, _bundle("a_ok", ("ok.tool",), ("ok.tool",)))
    assert target.tool_ids() == ["ok.tool"]


def test_nt_plg_07_1_capability_beyond_manifest_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(ToolBundleManifestViolation, match="extra.tool"):
        _build(monkeypatch, _bundle("a_bad", ("ok.tool",), ("ok.tool", "extra.tool")))


def test_nt_plg_07_1_replacing_another_bundles_tool_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(ToolBundleManifestViolation, match="owned.tool"):
        _build(
            monkeypatch,
            _bundle("a_owner", ("owned.tool",), ("owned.tool",)),
            _bundle("b_thief", ("mine.tool",), ("mine.tool", "owned.tool")),
        )
