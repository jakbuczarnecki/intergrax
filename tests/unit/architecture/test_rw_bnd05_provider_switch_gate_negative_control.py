# © Artur Czarnecki. All rights reserved.

"""Seeded negative control for the NT-BND-05-2 provider-import gate (EQOA-A4-020).

The gate in ``test_rw_bnd05_provider_switch_gate.py`` only ever ran against the real tree. This file
re-points its scanner at a throw-away tree that holds a seeded violation and proves the gate logic
reports it (and does not report a module on the closed list or a docker runtime-context mirror).
Scope is the same as the gate: static, absolute imports of the provider packages. It does not prove
anything about enum or string provider switching inside closed-list modules.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

import pytest

pytestmark = [pytest.mark.unit, pytest.mark.gate]

_GATE_PATH = Path(__file__).resolve().with_name("test_rw_bnd05_provider_switch_gate.py")


def _load_gate() -> ModuleType:
    spec = importlib.util.spec_from_file_location("_rw_bnd05_gate_under_control", _GATE_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write(root: Path, relative: str, text: str) -> None:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _scan(gate: ModuleType, root: Path, monkeypatch: pytest.MonkeyPatch) -> set[str]:
    monkeypatch.setattr(gate, "_REPO_ROOT", root)
    monkeypatch.setattr(gate, "_SCAN_ROOTS", ("intergrax/runtime", "applications"))
    return gate._provider_importing_modules()


def test_seeded_provider_import_outside_closed_list_is_reported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:  # noqa: E501
    gate = _load_gate()
    _write(tmp_path, "intergrax/runtime/seeded/rogue_a.py", "from intergrax.integrations.providers.x import Y\n")
    _write(tmp_path, "intergrax/runtime/seeded/rogue_b.py", "import intergrax.integrations._shared.z\n")
    found = _scan(gate, tmp_path, monkeypatch)
    allowed = {path for path, _kind in gate.CLOSED_PROVIDER_ROOTS}
    outside = sorted(found - allowed)
    assert outside == ["intergrax/runtime/seeded/rogue_a.py", "intergrax/runtime/seeded/rogue_b.py"]
    # the gate's own assertion would fail on this tree
    with pytest.raises(AssertionError):
        assert outside == [], "provider package imports outside the closed list of composition roots"


def test_seeded_closed_list_module_and_clean_modules_are_not_outside(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:  # noqa: E501
    gate = _load_gate()
    listed = next(path for path, _kind in gate.CLOSED_PROVIDER_ROOTS if path.startswith("intergrax/runtime/"))
    _write(tmp_path, listed, "from intergrax.integrations.providers.x import Y\n")
    _write(tmp_path, "intergrax/runtime/clean.py", "import json\nfrom intergrax.runtime import other\n")
    _write(
        tmp_path,
        "applications/demo/docker/runtime-context/mirror.py",
        "from intergrax.integrations.providers.x import Y\n",
    )
    _write(tmp_path, "intergrax/runtime/tests/helper.py", "from intergrax.integrations.providers.x import Y\n")
    found = _scan(gate, tmp_path, monkeypatch)
    allowed = {path for path, _kind in gate.CLOSED_PROVIDER_ROOTS}
    assert found == {listed}
    assert found - allowed == set()


def test_documented_blind_spots_stay_invisible_to_the_gate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Pin the scope limit so a later claim of wider coverage must change this test deliberately."""
    gate = _load_gate()
    _write(
        tmp_path,
        "intergrax/runtime/blind/relative.py",
        "from .. import integrations\nfrom ..integrations.providers import q\n",
    )  # noqa: E501
    _write(
        tmp_path,
        "intergrax/runtime/blind/dynamic.py",
        "import importlib\nm = importlib.import_module('intergrax.integrations.providers.x')\n",
    )
    _write(
        tmp_path,
        "intergrax/runtime/blind/switch.py",
        "def pick(kind):\n    return 'a' if kind == 'postgres' else 'b'\n",
    )
    assert _scan(gate, tmp_path, monkeypatch) == set()
