# © Artur Czarnecki. All rights reserved.

"""The tenant propagation gate discovers emitters over the product tree and fails through main()."""

from __future__ import annotations

from pathlib import Path

import pytest
from scripts.maintenance.check_runtime_event_tenant_propagation import (
    EMITTER_FILES,
    PRODUCT_ROOTS,
    REPO_ROOT,
    discover_emitter_files,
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
