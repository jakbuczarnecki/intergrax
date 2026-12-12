# © Artur Czarnecki. All rights reserved.

"""The tenant propagation gate discovers emitters over the product tree and fails through main()."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
from scripts.maintenance.check_runtime_event_tenant_propagation import (
    EMITTER_FILES,
    PRODUCT_ROOTS,
    REPO_ROOT,
    discover_emitter_files,
    forwarding_factories,
    main,
)

pytestmark = [pytest.mark.unit]

_SCRATCH = REPO_ROOT / ".tmp" / "session" / "afs-w2-09-remap" / "emitters"


@pytest.fixture
def scratch_root() -> Path:
    root = _SCRATCH
    if root.exists():
        for stale in root.rglob("*.py"):
            stale.unlink()
    (root / "pkg").mkdir(parents=True, exist_ok=True)
    return root


def test_main_with_seeded_violation_exits_one_and_prints_file_and_line(
    scratch_root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    seeded = scratch_root / "pkg" / "seeded_emitter.py"
    seeded.write_text(
        "def emit(tenant: str) -> None:\n"
        "    RuntimeEvent(event_type=2, tenant_id=tenant)\n"
        "    RuntimeEvent(event_type=1)\n",
        encoding="utf-8",
    )

    assert main(roots=(scratch_root,)) == 1

    out = capsys.readouterr().out
    relative = seeded.relative_to(REPO_ROOT).as_posix()
    assert f"{relative}:3: RuntimeEvent missing tenant_id=" in out


def test_main_with_only_bound_emitters_exits_zero(scratch_root: Path) -> None:
    (scratch_root / "pkg" / "bound.py").write_text("RuntimeEvent(event_type=1, tenant_id=tenant)\n", encoding="utf-8")
    assert main(roots=(scratch_root,)) == 0


def test_new_emitter_file_is_picked_up_by_discovery(scratch_root: Path) -> None:
    assert discover_emitter_files((scratch_root,)) == ()
    new_file = scratch_root / "pkg" / "late_added_emitter.py"
    new_file.write_text("RuntimeEvent(event_type=1)\n", encoding="utf-8")
    assert discover_emitter_files((scratch_root,)) == (new_file,)
    assert main(roots=(scratch_root,)) == 1


def test_files_without_a_runtime_event_call_and_test_files_are_not_emitters(scratch_root: Path) -> None:
    (scratch_root / "pkg" / "mentions_only.py").write_text("# RuntimeEvent( is only a comment\n", encoding="utf-8")
    (scratch_root / "pkg" / "test_something.py").write_text("RuntimeEvent(event_type=1)\n", encoding="utf-8")
    (scratch_root / "tests").mkdir(exist_ok=True)
    (scratch_root / "tests" / "helper.py").write_text("RuntimeEvent(event_type=1)\n", encoding="utf-8")
    assert discover_emitter_files((scratch_root,)) == ()


def test_discovery_covers_product_emitters_beyond_the_former_fixed_four() -> None:
    relative = {path.relative_to(REPO_ROOT).as_posix() for path in discover_emitter_files(PRODUCT_ROOTS)}
    assert "intergrax/runtime/kernel/step_kernel.py" in relative
    assert "intergrax/runtime/nexus/uaep/uaep_executor.py" in relative
    assert len(relative) > 4
    assert set(EMITTER_FILES) == {REPO_ROOT / item for item in relative}


_FORMER_FIXED_EMITTERS = (
    "intergrax/runtime/nexus/uaep/uaep_executor.py",
    "intergrax/runtime/middleware/trace_middleware.py",
    "intergrax/contracts/runtime_execution_context.py",
    "intergrax/runtime/events/context_skill_recording.py",
)

_FACTORY = (
    "def build_signal(*, kind: str, tenant_id: str | None = None) -> object:\n"
    "    return RuntimeEvent(event_type=kind, tenant_id=tenant_id)\n"
)


def test_former_fixed_emitter_files_stay_discovered() -> None:
    relative = {path.relative_to(REPO_ROOT).as_posix() for path in discover_emitter_files(PRODUCT_ROOTS)}
    assert set(_FORMER_FIXED_EMITTERS) <= relative


def test_factory_forwarding_optional_tenant_is_detected_transitively() -> None:
    tree = ast.parse(
        _FACTORY
        + "def wrap(*, tenant_id: str | None = None) -> object:\n"
        + "    return build_signal(kind='k', tenant_id=tenant_id)\n"
        + "def required(*, tenant_id: str) -> object:\n"
        + "    return RuntimeEvent(event_type=1, tenant_id=tenant_id)\n"
    )
    assert forwarding_factories([tree]) == {"build_signal", "wrap"}


def test_main_reports_factory_caller_that_loses_the_tenant(
    scratch_root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (scratch_root / "pkg" / "factory.py").write_text(_FACTORY, encoding="utf-8")
    caller = scratch_root / "pkg" / "caller.py"
    caller.write_text(
        "from pkg.factory import build_signal\n\n"
        "def good(t: str) -> object:\n    return build_signal(kind='a', tenant_id=t)\n\n"
        "def bad() -> object:\n    return build_signal(kind='b')\n",
        encoding="utf-8",
    )

    assert main(roots=(scratch_root,)) == 1

    out = capsys.readouterr().out
    relative = caller.relative_to(REPO_ROOT).as_posix()
    assert f"{relative}:7: call to build_signal() does not pass tenant_id=" in out
    assert f"{relative}:4" not in out


def test_factory_caller_with_explicit_tenant_keyword_passes(scratch_root: Path) -> None:
    (scratch_root / "pkg" / "factory.py").write_text(_FACTORY, encoding="utf-8")
    (scratch_root / "pkg" / "caller.py").write_text(
        "def ok() -> object:\n    return build_signal(kind='a', tenant_id=None)\n", encoding="utf-8"
    )
    assert main(roots=(scratch_root,)) == 0


def test_aliased_runtime_event_import_is_still_checked(scratch_root: Path, capsys: pytest.CaptureFixture[str]) -> None:
    aliased = scratch_root / "pkg" / "aliased.py"
    aliased.write_text(
        "from somewhere import RuntimeEvent as Evt\n\ndef emit() -> object:\n    return Evt(event_type=1)\n",
        encoding="utf-8",
    )
    assert discover_emitter_files((scratch_root,)) == (aliased,)
    assert main(roots=(scratch_root,)) == 1
    assert f"{aliased.relative_to(REPO_ROOT).as_posix()}:4: RuntimeEvent missing tenant_id=" in capsys.readouterr().out


def test_unreadable_product_file_fails_the_gate_closed(scratch_root: Path, capsys: pytest.CaptureFixture[str]) -> None:
    broken = scratch_root / "pkg" / "unreadable.py"
    broken.write_bytes(b"# \xff\xfe not utf-8\nRuntimeEvent(tenant_id=1)\n")
    assert broken in discover_emitter_files((scratch_root,))
    assert main(roots=(scratch_root,)) == 1
    assert f"{broken.relative_to(REPO_ROOT).as_posix()}: unreadable product file" in capsys.readouterr().out
