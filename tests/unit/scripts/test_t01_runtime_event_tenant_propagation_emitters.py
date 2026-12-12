# © Artur Czarnecki. All rights reserved.

"""NT-T01-A4-006 - the tenant propagation gate analyses each RuntimeEvent call."""

from __future__ import annotations

from pathlib import Path

import pytest
from scripts.maintenance.check_runtime_event_tenant_propagation import (
    EMITTER_FILES,
    REPO_ROOT,
    _check_file,
    main,
)

pytestmark = [pytest.mark.unit]

_SCRATCH = REPO_ROOT / ".tmp" / "session" / "t-igx-078-d"
_MISSING = "RuntimeEvent missing tenant_id="


def _seed(name: str, source: str) -> Path:
    _SCRATCH.mkdir(parents=True, exist_ok=True)
    target = _SCRATCH / name
    target.write_text(source, encoding="utf-8")
    return target


def test_nt_t01_a4_006_seeded_emitter_without_tenant_is_reported() -> None:
    assert [path for path in EMITTER_FILES if not path.is_file()] == []
    target = _seed(
        "seeded_emitter.py",
        "def emit(tenant: str) -> None:\n"
        "    RuntimeEvent(event_type=1)\n"
        "    RuntimeEvent(event_type=2, tenant_id=tenant)\n",
    )
    relative = target.relative_to(REPO_ROOT).as_posix()
    violations = _check_file(target)
    assert violations == [f"{relative}:2: {_MISSING}"], "seeded RuntimeEvent without tenant was not reported (A4-006)"


@pytest.mark.parametrize("value", ["tenant", "resolve(ctx)", '"tenant-a"'])
def test_valid_tenant_binding_is_accepted(value: str) -> None:
    target = _seed("valid_binding.py", f"RuntimeEvent(event_type=1, tenant_id={value})\n")
    assert _check_file(target) == []


@pytest.mark.parametrize(
    "source",
    [
        "RuntimeEvent(event_type=1)\n",
        "RuntimeEvent(event_type=1, tenant_id=None)\n",
        'RuntimeEvent(event_type=1, tenant_id="")\n',
        'RuntimeEvent(event_type=1, tenant_id="   ")\n',
        "RuntimeEvent(\n    event_type=1,  # tenant_id=tenant\n)\n",
        'RuntimeEvent(event_type=1, payload="tenant_id=tenant")\n',
        "events.RuntimeEvent(event_type=1)\n",
    ],
    ids=["missing", "none", "empty", "blank", "comment", "string", "attribute"],
)
def test_invalid_tenant_binding_is_reported(source: str) -> None:
    violations = _check_file(_seed("invalid_binding.py", source))
    assert len(violations) == 1
    assert violations[0].endswith(f":1: {_MISSING}")


def test_missing_emitter_file_is_reported() -> None:
    violations = _check_file(_SCRATCH / "absent_emitter.py")
    assert len(violations) == 1
    assert violations[0].startswith("missing emitter file: ")


def test_invalid_python_syntax_is_reported() -> None:
    violations = _check_file(_seed("broken_emitter.py", "def emit(:\n"))
    assert len(violations) == 1
    assert violations[0].endswith("invalid Python syntax")


def test_live_emitters_pass_the_gate() -> None:
    assert main() == 0
