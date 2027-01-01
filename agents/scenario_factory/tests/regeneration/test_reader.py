# © Artur Czarnecki. All rights reserved.

"""SFP-S15-03: a generating run reads no part of the hand-built version, and an attempt is recorded."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

from agents.scenario_factory import regeneration as r

from .support import SCENARIO, World

if sys.platform == "win32":
    import _winapi

pytestmark = pytest.mark.unit


@pytest.fixture
def world(tmp_path: Path) -> World:
    world = World(tmp_path)
    world.freeze()
    world.start()
    return world


def _refusals(world: World) -> dict[str, tuple[str, int]]:
    run = world.comparisons.record(world.scope, SCENARIO).runs[0]
    return {item.path: (item.reason, item.attempts) for item in run.refused_reads}


def test_other_files_are_read_and_nothing_is_recorded(world: World) -> None:
    assert world.reader().read_bytes("templates/base.md") == b"templates/base.md"
    assert world.reader().read_bytes("applications/other/a.py") == b"applications/other/a.py"
    assert _refusals(world) == {}


@pytest.mark.parametrize(
    "path",
    [
        "applications/legal_application/app.py",
        "Applications/LEGAL_APPLICATION/app.py",
        "applications\\legal_application\\app.py",
        "applications/legal_application./app.py",
        "applications/other/../legal_application/app.py",
        "tests/legal_application/test_app.py",
        "copies/x/applications/legal_application/app.py",
        ".git/objects/ab",
        "applications/legal_application",
    ],
)
def test_a_read_of_the_hand_built_version_is_refused_and_recorded(world: World, path: str) -> None:
    with pytest.raises(r.RegenerationRefused) as caught:
        world.reader().read_bytes(path)

    assert caught.value.code in {
        r.RegenerationRefusalCode.HAND_BUILT_ACCESS,
        r.RegenerationRefusalCode.OUTSIDE_TREE,
    }
    assert [attempts for _, attempts in _refusals(world).values()] == [1]


@pytest.mark.parametrize("path", ["../secret.txt", "/etc/passwd", "C:/Windows/win.ini", "a:b", ""])
def test_a_path_out_of_the_tree_is_refused_and_recorded(world: World, path: str) -> None:
    with pytest.raises(r.RegenerationRefused, match=r.RegenerationRefusalCode.OUTSIDE_TREE.value):
        world.reader().read_bytes(path)

    assert [reason for reason, _ in _refusals(world).values()] == ["OUTSIDE_TREE"]


def test_repeated_attempts_are_counted_and_survive_the_end_of_the_run(world: World) -> None:
    reader = world.reader()
    for _ in range(2):
        with pytest.raises(r.RegenerationRefused):
            reader.read_bytes("applications/legal_application/app.py")
    record = world.finish()

    assert _refusals(world) == {"applications/legal_application/app.py": ("HAND_BUILT", 2)}
    assert record.runs[0].refused_reads
    with pytest.raises(r.RegenerationRefused, match=r.RegenerationRefusalCode.RUN_STATE.value):
        reader.read_bytes("templates/base.md")


def _link(source: Path, target: Path) -> None:
    """A junction needs no privilege on Windows; elsewhere a symbolic link."""
    if sys.platform == "win32":
        _winapi.CreateJunction(str(source), str(target))
    else:
        os.symlink(source, target, target_is_directory=True)


def test_a_link_into_the_hand_built_version_is_refused(world: World) -> None:
    _link(world.tree / "applications/legal_application", world.tree / "shortcut")

    with pytest.raises(r.RegenerationRefused, match=r.RegenerationRefusalCode.HAND_BUILT_ACCESS.value):
        world.reader().read_bytes("shortcut/app.py")


def test_a_reader_needs_a_started_run_and_an_existing_file(world: World) -> None:
    with pytest.raises(r.RegenerationRefused, match=r.RegenerationRefusalCode.UNKNOWN_RUN.value):
        world.reader("run-9")
    with pytest.raises(r.RegenerationRefused, match=r.RegenerationRefusalCode.NOT_FOUND.value):
        world.reader().read_bytes("templates/none.md")
