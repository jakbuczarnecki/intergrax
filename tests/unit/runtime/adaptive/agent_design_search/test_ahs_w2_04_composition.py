# © Artur Czarnecki. All rights reserved.

"""AHS-W2-04: composition conflict rules, merge_strategy witness and multi-parent lineage.

Every clause runs against the in-memory and the SQLite W2 store.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest
from intergrax.contracts.orchestration_enums import MergeStrategy
from intergrax.runtime.adaptive.agent_design_search.archive import (
    AgentDesignArchiveError,
    AgentDesignArchiveScopeError,
)
from intergrax.runtime.adaptive.agent_design_search.composition import (
    CompositionRejected,
    W2CompositeCandidate,
    W2EvaluatedParent,
    verify_composite_integrity,
)
from intergrax.runtime.adaptive.agent_design_search.w2_store import InMemoryW2Store, SQLiteW2Store

from .test_w2_search import _compose, _Lab, _lab, _parents, _Port, _run

_SCOPE = {"tenant_id": "tenant-a", "workspace_id": "ws-a"}
_Make = Callable[[Path], InMemoryW2Store]


def _memory(_path: Path) -> InMemoryW2Store:
    return InMemoryW2Store()


def _sqlite(path: Path) -> InMemoryW2Store:
    return SQLiteW2Store(path / "w2.db")


@pytest.fixture(params=[_memory, _sqlite], ids=["memory", "sqlite"])
def make_store(request: pytest.FixtureRequest) -> _Make:
    factory: _Make = request.param
    return factory


def _composite_of(lab: _Lab) -> W2CompositeCandidate:
    result = _run(lab)
    composite_id = next(item.candidate_id for item in result.candidates if item.composite)
    stored = lab.store.get_composite(composite_id, **_SCOPE)
    assert stored is not None
    return stored


def test_each_conflict_class_is_refused_with_a_structured_reason(tmp_path: Path, make_store: _Make) -> None:
    lab = _lab(tmp_path, _Port(), store=make_store(tmp_path))
    first, second = _parents(lab)
    same_field = W2EvaluatedParent(
        first.draft.model_copy(update={"candidate_id": "cand-twin"}),
        first.evaluation.model_copy(update={"candidate_id": "cand-twin"}),
        0.25,
    )
    foreign_tenant = W2EvaluatedParent(
        second.draft.model_copy(update={"tenant_id": "tenant-b"}), second.evaluation, 0.25
    )
    foreign_objective = W2EvaluatedParent(
        second.draft.model_copy(update={"objective_id": "obj-other"}), second.evaluation, 0.25
    )
    unevaluated = W2EvaluatedParent(second.draft, first.evaluation, 0.25)
    unscored = W2EvaluatedParent(second.draft, second.evaluation, None)
    regressed = W2EvaluatedParent(second.draft, second.evaluation, -0.1)
    cases = (
        ([first, same_field], "same_field_conflict"),
        ([first, unevaluated], "unevaluated_parent"),
        ([first, unscored], "unsupported_parent"),
        ([first, regressed], "unsupported_parent"),
        ([first, foreign_tenant], "foreign_tenant"),
        ([first, foreign_objective], "binding_mismatch"),
        ([first], "parent_count"),
    )
    for parents, rule in cases:
        with pytest.raises(CompositionRejected) as rejected:
            _compose(lab, parents)
        assert rejected.value.rule_id == rule
        assert rejected.value.reason
        assert "tenant-b" not in str(rejected.value)
        assert "obj-other" not in str(rejected.value)


def test_digest_is_order_independent_and_differs_from_every_parent(tmp_path: Path, make_store: _Make) -> None:
    lab = _lab(tmp_path, _Port(), store=make_store(tmp_path))
    first, second = _parents(lab)

    forward = _compose(lab, [first, second])
    backward = _compose(lab, [second, first])

    assert forward == backward
    assert forward.lineage_digest == backward.lineage_digest
    digests = {
        first.draft.candidate_configuration_digest,
        second.draft.candidate_configuration_digest,
        lab.objective.baseline.baseline_configuration_digest,
    }
    assert forward.candidate_configuration_digest not in digests
    assert forward.composite_id not in {first.draft.candidate_id, second.draft.candidate_id}
    assert forward.merge_strategy is MergeStrategy.CONCAT
    assert forward.max_parallel_nodes is not None
    assert {item.admitted_field for item in forward.deltas} == {"merge_strategy", "max_parallel_nodes"}
    verify_composite_integrity(forward)


def test_merge_strategy_witness_must_follow_the_deltas(tmp_path: Path, make_store: _Make) -> None:
    lab = _lab(tmp_path, _Port(), store=make_store(tmp_path))
    composite = _composite_of(lab)
    scope = _SCOPE
    tampered = (
        composite.model_copy(update={"merge_strategy": MergeStrategy.LAST_WINS}),
        composite.model_copy(update={"max_parallel_nodes": 99}),
        composite.model_copy(update={"candidate_configuration_digest": "0" * 64}),
        composite.model_copy(update={"lineage_digest": "1" * 64}),
        composite.model_copy(update={"deltas": (composite.deltas[0], composite.deltas[0])}),
        composite.model_copy(update={"parent_candidate_ids": tuple(reversed(composite.parent_candidate_ids))}),
    )
    for item in tampered:
        with pytest.raises(AgentDesignArchiveError):
            lab.store.append_composite(item, archive=lab.archive, **scope)
    # The honest composite is idempotent; the store keeps one record.
    lab.store.append_composite(composite, archive=lab.archive, **scope)
    assert lab.store.get_composite(composite.composite_id, **scope) == composite


def test_lineage_survives_a_restart(tmp_path: Path, make_store: _Make) -> None:
    lab = _lab(tmp_path, _Port(), store=make_store(tmp_path))
    composite = _composite_of(lab)
    assert len(set(composite.parent_candidate_ids)) == 2

    if isinstance(lab.store, SQLiteW2Store):
        lab.store.close()
        reopened = make_store(tmp_path)
        assert isinstance(reopened, SQLiteW2Store)
        assert reopened.get_composite(composite.composite_id, **_SCOPE) == composite
        reopened.close()
    else:
        assert lab.store.get_composite(composite.composite_id, **_SCOPE) == composite


def test_cross_tenant_parent_is_refused_without_exposing_contents(tmp_path: Path, make_store: _Make) -> None:
    lab = _lab(tmp_path, _Port(), store=make_store(tmp_path))
    composite = _composite_of(lab)
    secrets = [composite.lineage_digest, composite.candidate_configuration_digest, *composite.parent_candidate_ids]
    foreign = {"tenant_id": "tenant-b", "workspace_id": "ws-a"}

    # Reads under another tenant or workspace see nothing.
    assert lab.store.get_composite(composite.composite_id, **foreign) is None
    assert lab.store.get_composite(composite.composite_id, tenant_id="tenant-a", workspace_id="ws-b") is None

    # A composite re-scoped to another tenant cannot adopt tenant-a parents.
    moved = composite.model_copy(update={"tenant_id": "tenant-b"})
    with pytest.raises(AgentDesignArchiveError) as refused:
        lab.store.append_composite(moved, archive=lab.archive, **foreign)
    for secret in secrets:
        assert secret not in str(refused.value)
    assert lab.store.get_composite(composite.composite_id, **foreign) is None

    # Writing a tenant-a composite under a tenant-b scope is a scope error.
    with pytest.raises(AgentDesignArchiveScopeError) as scoped:
        lab.store.append_composite(composite, archive=lab.archive, **foreign)
    for secret in secrets:
        assert secret not in str(scoped.value)
