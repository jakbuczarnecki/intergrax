# © Artur Czarnecki. All rights reserved.

"""One sandbox run of a package at a time, and what is said of a run that stopped."""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path

import pytest
from intergrax.integrations._shared.in_memory_document_store import InMemoryDocumentStore
from intergrax.queueing.providers.document_store.document_store_task_queue import DocumentStoreTaskQueue
from intergrax.runtime.long_running.store import SQLiteTaskCheckpointStore

from agents.scenario_factory.execution import RunInProgress
from agents.scenario_factory.jobs import SandboxRunClaims
from agents.scenario_factory.jobs import sandbox_run as module
from agents.scenario_factory.persistence import ScenarioCheckpointStore, SfxScope

pytestmark = pytest.mark.unit

SCOPE = SfxScope(tenant_id="tenant-lab", workspace_id="ws-1")
PACKAGE = "sha256:" + "a" * 64
OTHER_PACKAGE = "sha256:" + "b" * 64

Doors = Callable[..., SandboxRunClaims]


@pytest.fixture
def doors(tmp_path: Path) -> Doors:
    """Every call is another door or process: it shares the stores and nothing else."""
    documents = InMemoryDocumentStore()

    def door(lease_seconds: int = 180) -> SandboxRunClaims:
        checkpoints = SQLiteTaskCheckpointStore(db_path=tmp_path / "ckpt.sqlite")
        return SandboxRunClaims(
            ScenarioCheckpointStore(checkpoints), DocumentStoreTaskQueue(documents), lease_seconds=lease_seconds
        )

    return door


def _run(claims: SandboxRunClaims, run_id: str, *, scope: SfxScope = SCOPE, package: str = PACKAGE):
    return claims.exclusive(scope, scenario_id="scn-1", package_tree_digest=package, run_id=run_id)


def _unfinished(claims: SandboxRunClaims, scope: SfxScope = SCOPE):
    return claims.unfinished(scope, scenario_id="scn-1", package_tree_digest=PACKAGE)


class _ProcessDied(BaseException):
    """Stands for a kill: no handler of ``Exception`` sees it."""


def _die_during(claims: SandboxRunClaims, run_id: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """A killed process settles nothing and renews nothing."""
    monkeypatch.setattr(module.SandboxRunClaims, "_settle", lambda *_, **__: None)
    monkeypatch.setattr(module.LeaseKeeper, "_renew", lambda _: None)
    with pytest.raises(_ProcessDied), _run(claims, run_id):
        raise _ProcessDied
    monkeypatch.undo()


def test_a_second_start_is_refused_at_every_door_while_one_runs(doors: Doors) -> None:
    assert _unfinished(doors()) is None
    with _run(doors(), "run-1"):
        seen = _unfinished(doors())
        assert seen is not None
        assert (seen.run_id, seen.state) == ("run-1", "IN_PROGRESS")
        for run_id in ("run-2", "run-1"):
            with pytest.raises(RunInProgress) as refused, _run(doors(), run_id):
                pytest.fail("a second run of the package started")
            assert refused.value.code == "sfx.execution.run_in_progress"
            assert (refused.value.run_id, refused.value.started_at) == ("run-1", seen.started_at)
        # The refused start changed nothing about the run that goes on.
        assert _unfinished(doors()) == seen


def test_a_finished_run_lets_the_next_one_start(doors: Doors) -> None:
    with _run(doors(), "run-1"):
        pass
    assert _unfinished(doors()) is None
    with _run(doors(), "run-2"):
        seen = _unfinished(doors())
        assert seen is not None
        assert seen.run_id == "run-2"


def test_other_packages_and_other_tenants_are_not_held_up(doors: Doors) -> None:
    foreign = SfxScope(tenant_id="tenant-other", workspace_id="ws-1")
    neighbour = SfxScope(tenant_id="tenant-lab", workspace_id="ws-2")
    with _run(doors(), "run-1"):
        assert _unfinished(doors(), foreign) is None
        assert _unfinished(doors(), neighbour) is None
        with _run(doors(), "run-1", package=OTHER_PACKAGE), _run(doors(), "run-1", scope=foreign):
            pass
        with _run(doors(), "run-1", scope=neighbour):
            pass


def test_a_failed_run_is_said_to_have_stopped_and_blocks_nothing(doors: Doors) -> None:
    with pytest.raises(RuntimeError), _run(doors(), "run-1"):
        raise RuntimeError("the sandbox broke")
    seen = _unfinished(doors())
    assert seen is not None
    assert (seen.run_id, seen.state) == ("run-1", "STOPPED")
    with _run(doors(), "run-2"):
        pass
    assert _unfinished(doors()) is None


def test_a_run_whose_process_died_blocks_only_until_its_lease_ends(
    doors: Doors, monkeypatch: pytest.MonkeyPatch
) -> None:
    _die_during(doors(1), "run-1", monkeypatch)
    seen = _unfinished(doors())
    assert seen is not None
    assert seen.state == "IN_PROGRESS"
    with pytest.raises(RunInProgress), _run(doors(), "run-2"):
        pytest.fail("the lease of the first run had not ended")
    time.sleep(1.1)
    stopped = _unfinished(doors())
    assert stopped is not None
    assert (stopped.run_id, stopped.state) == ("run-1", "STOPPED")
    with _run(doors(), "run-2"):
        pass


def test_two_starts_at_the_same_moment_give_one_run(doors: Doors, monkeypatch: pytest.MonkeyPatch) -> None:
    late = doors()
    claim = module.SandboxRunClaims._claim
    winner = _run(doors(), "run-1")

    def overtaken(self: SandboxRunClaims, scope: SfxScope, scenario_id: str, run_id: str):
        # The other start gets through after this one has seen that nothing runs.
        if self is late:
            winner.__enter__()
        return claim(self, scope, scenario_id, run_id)

    monkeypatch.setattr(module.SandboxRunClaims, "_claim", overtaken)
    with pytest.raises(RunInProgress) as refused, _run(late, "run-2"):
        pytest.fail("two runs of the package started")
    assert refused.value.run_id == "run-1"
    seen = _unfinished(doors())
    assert seen is not None
    assert (seen.run_id, seen.state) == ("run-1", "IN_PROGRESS")
    winner.__exit__(None, None, None)
    assert _unfinished(doors()) is None
