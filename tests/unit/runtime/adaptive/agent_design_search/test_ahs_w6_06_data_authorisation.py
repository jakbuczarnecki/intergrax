# © Artur Czarnecki. All rights reserved.

"""AHS-W6-06 (M-5): only the authorising service holds, compacts or purges ADAS data.

Every destructive store operation requires a value that only ``AdasDataOperationAuthorizer`` issues;
both backends refuse anything else and change nothing (budgets and trials have a SQLite store only).

The static scan is the second line: no production module that can obtain an ADAS store may call these
operations or issue the value, except ``AdasDataLifecycleService``. It matches names (attribute access
and literal ``getattr``); it does not see a store handed to a module that never imports the package.
"""

from __future__ import annotations

import ast
import dataclasses
import sqlite3
from collections.abc import Callable, Mapping
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest
from intergrax.runtime.adaptive.agent_design_search.archive import InMemoryAgentDesignArchive
from intergrax.runtime.adaptive.agent_design_search.data_authorization import (
    AdasDataAction,
    AdasDataAuthorization,
    _revoke_data_authorization,
)
from intergrax.runtime.adaptive.agent_design_search.data_lifecycle import AdasDataLifecycleRefused
from intergrax.runtime.adaptive.agent_design_search.experience_usage import InMemoryExperienceUsageJournal
from intergrax.runtime.adaptive.agent_design_search.selection_report import (
    InMemorySelectionReportStore,
    SQLiteSelectionReportStore,
)
from intergrax.runtime.adaptive.agent_design_search.stage_records import InMemoryAdasStageRecordStore
from intergrax.runtime.adaptive.agent_design_search.w2_store import InMemoryW2Store
from tests.unit.runtime.adaptive.agent_design_search.test_ahs_w3_04_selection_robustness import _report
from tests.unit.runtime.adaptive.agent_design_search.test_ahs_w6_06_data_lifecycle import (
    _ADMIN,
    _GONE,
    _KEPT,
    _NOW,
    _POLICY,
    _Broken,
    _Host,
    issued,
)

pytestmark = pytest.mark.unit

_ROOT = Path(__file__).resolve().parents[5]
_PACKAGE = "intergrax.runtime.adaptive.agent_design_search"
_PACKAGE_DIR = _PACKAGE.replace(".", "/") + "/"
_SERVICE = _PACKAGE_DIR + "data_lifecycle.py"
_GUARDED = frozenset({"place_legal_hold", "release_legal_hold", "compact", "purge_scope"})


def _production_sources() -> dict[str, str]:
    return {
        path.relative_to(_ROOT).as_posix(): path.read_text(encoding="utf-8-sig")
        for top in ("intergrax", "agents", "applications", "scripts")
        for path in (_ROOT / top).rglob("*.py")
    }


def _unauthorised_uses(sources: Mapping[str, str]) -> list[str]:
    found: list[str] = []
    for path, source in sorted(sources.items()):
        if path == _SERVICE or not (path.startswith(_PACKAGE_DIR) or "agent_design_search" in source):
            continue
        for node in ast.walk(ast.parse(source)):
            name = None
            if isinstance(node, ast.Attribute):
                name = node.attr
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "getattr":
                literal = node.args[1] if len(node.args) > 1 else None
                name = literal.value if isinstance(literal, ast.Constant) else None
            if name in _GUARDED and isinstance(node, ast.expr):
                found.append(f"{path}:{node.lineno}:{name}")
    return found


def test_only_the_authorising_service_reaches_the_destructive_operations() -> None:
    sources = _production_sources()

    assert _SERVICE in sources
    assert _unauthorised_uses(sources) == []


@pytest.mark.parametrize(
    "seeded",
    [
        "archive.purge_scope('t', 'w')",
        "self.stores.archive.compact(policy)",
        "host.archive.release_legal_hold('c', tenant_id='t', workspace_id='w')",
        "hold = archive.place_legal_hold",
        "getattr(archive, 'purge_scope')('t', 'w')",
    ],
)
@pytest.mark.parametrize(
    "path",
    [_PACKAGE_DIR + "seeded.py", "applications/seeded/host.py"],
)
def test_a_seeded_violation_is_detected(path: str, seeded: str) -> None:
    source = f"from {_PACKAGE} import archive\n{seeded}\n"

    assert len(_unauthorised_uses({path: source})) == 1


_SCOPE = {"tenant_id": "tenant-a", "workspace_id": "ws-a"}
_ISSUING = frozenset({_PACKAGE_DIR + "data_lifecycle.py", _PACKAGE_DIR + "data_authorization.py"})


def test_only_the_authorizer_module_issues_the_value() -> None:
    users = {path for path, source in _production_sources().items() if "_issue_data_authorization" in source}

    assert users == _ISSUING


class _World:
    """Every store of one host with rows in two runs, in one backend."""

    def __init__(self, root: Path, backend: str) -> None:
        self.root = root
        self.host = _Host(root)
        self.reports: InMemorySelectionReportStore | SQLiteSelectionReportStore
        if backend == "memory":
            self.host.archive = InMemoryAgentDesignArchive()  # type: ignore[assignment]
            self.host.stages = InMemoryAdasStageRecordStore()  # type: ignore[assignment]
            self.host.w2 = InMemoryW2Store()  # type: ignore[assignment]
            self.host.usage = InMemoryExperienceUsageJournal()  # type: ignore[assignment]
            self.reports = InMemorySelectionReportStore()
        else:
            self.reports = SQLiteSelectionReportStore(root / "reports.db")
        self.host.seed("run-1", "c-1")
        self.host.seed("run-2", "c-2")
        self.reports.put(_report()[1])

    def state(self) -> list[object]:
        """Everything the stores hold, to prove a refusal changed nothing."""
        found: list[object] = []
        for path in sorted(self.root.glob("*.db")):
            connection = sqlite3.connect(path)
            found.append((path.name, tuple(connection.iterdump())))
            connection.close()
        for store in (self.host.archive, self.host.stages, self.host.w2, self.host.usage, self.reports):
            found.append({name: repr(value) for name, value in vars(store).items() if name in _CONTENT})
        return found


_CONTENT = frozenset(
    {
        "_history",
        "_snapshots",
        "_bundles",
        "_deployments",
        "_holds",
        "_removed",
        "_removed_runs",
        "_rows",
        "_records",
        "_reports",
        "_run_reports",
    }
)


@pytest.fixture(params=["memory", "sqlite"])
def world(request: pytest.FixtureRequest, tmp_path: Path) -> _World:
    return _World(tmp_path, request.param)


@dataclasses.dataclass(frozen=True)
class _Operation:
    name: str
    action: AdasDataAction
    other_action: AdasDataAction
    call: Callable[..., object]
    candidate_id: str | None = None


def _run_store(name: str, store: Callable[[_World], Any]) -> _Operation:
    return _Operation(
        name,
        AdasDataAction.PURGE,
        AdasDataAction.RELEASE_LEGAL_HOLD,
        lambda world, scope, **value: store(world).purge_scope(scope["tenant_id"], scope["workspace_id"], **value),
    )


_RUN_STORES = (
    _run_store("stage_records", lambda world: world.host.stages),
    _run_store("search_budgets", lambda world: world.host.budget),
    _run_store("w2_records", lambda world: world.host.w2),
    _run_store("trial_journal", lambda world: world.host.trials),
    _run_store("usage_journal", lambda world: world.host.usage),
    _run_store("selection_reports", lambda world: world.reports),
)

_OPERATIONS = (
    _Operation(
        "place_legal_hold",
        AdasDataAction.PLACE_LEGAL_HOLD,
        AdasDataAction.RELEASE_LEGAL_HOLD,
        lambda world, scope, **value: world.host.archive.place_legal_hold("c-1", **scope, **value),
        "c-1",
    ),
    _Operation(
        "release_legal_hold",
        AdasDataAction.RELEASE_LEGAL_HOLD,
        AdasDataAction.PLACE_LEGAL_HOLD,
        lambda world, scope, **value: world.host.archive.release_legal_hold("c-2", **scope, **value),
        "c-2",
    ),
    _Operation(
        "archive_compact",
        AdasDataAction.COMPACT,
        AdasDataAction.PURGE,
        lambda world, scope, **value: world.host.archive.compact(policy=_POLICY, now=_NOW, **scope, **value),
    ),
    _Operation(
        "archive_purge",
        AdasDataAction.PURGE,
        AdasDataAction.COMPACT,
        lambda world, scope, **value: world.host.archive.purge_scope(**scope, **value),
    ),
    *_RUN_STORES,
)


def _value(kind: str, operation: _Operation) -> object:
    action, candidate = operation.action, operation.candidate_id
    if kind == "absent":
        return None
    if kind == "hand_built":
        return AdasDataAuthorization(
            actor="admin", action=action, operation_id="test-op", candidate_id=candidate, **_SCOPE
        )
    if kind == "copy_of_an_issued_one":
        return dataclasses.replace(issued(action, candidate_id=candidate))
    if kind == "other_action":
        return issued(operation.other_action, candidate_id=candidate)
    if kind == "other_tenant":
        return issued(action, "tenant-b", "ws-a", candidate)
    if kind == "other_workspace":
        return issued(action, "tenant-a", "ws-b", candidate)
    revoked = issued(action, candidate_id=candidate)
    _revoke_data_authorization(revoked)
    return revoked


def _prepare_release(world: _World, operation: _Operation) -> None:
    if operation.name == "release_legal_hold":
        value = issued(AdasDataAction.PLACE_LEGAL_HOLD, candidate_id="c-2")
        assert world.host.archive.place_legal_hold("c-2", authorization=value, **_SCOPE)


_KINDS = (
    "absent",
    "hand_built",
    "copy_of_an_issued_one",
    "other_action",
    "other_tenant",
    "other_workspace",
    "revoked",
)


@pytest.mark.parametrize("kind", _KINDS)
@pytest.mark.parametrize("operation", _OPERATIONS, ids=lambda item: item.name)
def test_a_store_refuses_without_the_matching_issued_value(world: _World, operation: _Operation, kind: str) -> None:
    _prepare_release(world, operation)
    before = world.state()

    with pytest.raises(AdasDataLifecycleRefused):
        operation.call(world, _SCOPE, authorization=_value(kind, operation))

    assert world.state() == before


@pytest.mark.parametrize("operation", _OPERATIONS, ids=lambda item: item.name)
def test_a_store_has_no_default_that_allows(world: _World, operation: _Operation) -> None:
    before = world.state()

    with pytest.raises(TypeError):
        operation.call(world, _SCOPE)

    assert world.state() == before


@pytest.mark.parametrize("operation", _OPERATIONS[:2], ids=lambda item: item.name)
def test_a_hold_value_covers_one_candidate(world: _World, operation: _Operation) -> None:
    _prepare_release(world, operation)
    before = world.state()

    with pytest.raises(AdasDataLifecycleRefused):
        operation.call(world, _SCOPE, authorization=issued(operation.action, candidate_id="c-other"))

    assert world.state() == before


@pytest.mark.parametrize("operation", _RUN_STORES, ids=lambda item: item.name)
def test_a_compaction_value_does_not_purge_a_whole_scope(world: _World, operation: _Operation) -> None:
    before = world.state()

    with pytest.raises(AdasDataLifecycleRefused):
        operation.call(world, _SCOPE, authorization=issued(AdasDataAction.COMPACT))

    assert world.state() == before


def _request(operation_id: str) -> dict[str, Any]:
    return {"principal": _ADMIN, "operation_id": operation_id, **_SCOPE}


@pytest.mark.parametrize("operation", ["compact", "purge"])
def test_the_service_is_accepted_and_a_repeat_after_a_crash_finishes(world: _World, operation: str) -> None:
    # Past the retention period, so that compaction has something to remove.
    assert _NOW - world.host.placed["c-1"]["created_at"] > timedelta(days=30)
    service = world.host.service(selection_reports=world.reports)
    assert service.place_legal_hold("c-1", **_request("hold-1")).changed
    assert service.release_legal_hold("c-1", **_request("release-1")).changed
    crashed = world.host.service(w2=_Broken(), selection_reports=world.reports)

    first = getattr(crashed, operation)(active_search_run_ids=frozenset(), **_request("op-1"))
    assert first.failed_stores == ("w2_records",)
    assert world.host.rows("run-1") != _KEPT

    second = getattr(service, operation)(active_search_run_ids=frozenset(), **_request("op-1"))
    assert second.failed_stores == ()
    assert world.host.rows("run-1") == _GONE
    assert world.host.trial_ids() == set()
    assert world.reports.get("tenant-a", "ws-a", "run-1") is None


def test_the_value_dies_with_the_operation(world: _World) -> None:
    kept: list[AdasDataAuthorization] = []
    archive = world.host.archive

    class _Keeping:
        def purge_scope(self, *, authorization: AdasDataAuthorization, **kwargs: Any) -> object:
            kept.append(authorization)
            return archive.purge_scope(authorization=authorization, **kwargs)

    report = world.host.service(archive=_Keeping()).purge(active_search_run_ids=frozenset(), **_request("op-1"))
    assert report.failed_stores == ()

    with pytest.raises(AdasDataLifecycleRefused):
        archive.purge_scope(authorization=kept[0], **_SCOPE)
