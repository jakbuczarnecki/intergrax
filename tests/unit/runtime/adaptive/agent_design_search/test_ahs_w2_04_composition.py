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


def _fresh(tmp_path: Path, make_store: _Make) -> InMemoryW2Store:
    """An empty store, so only the checks under test can refuse an append."""
    path = tmp_path / "fresh"
    path.mkdir()
    return make_store(path)


def test_merge_strategy_witness_must_follow_the_deltas(tmp_path: Path, make_store: _Make) -> None:
    lab = _lab(tmp_path, _Port(), store=make_store(tmp_path))
    composite = _composite_of(lab)
    fresh = _fresh(tmp_path, make_store)
    bad_value = composite.deltas[0].model_copy(update={"replacement_value": "not-a-merge-or-int"})
    tampered = (
        ("merge_strategy_mismatch", composite.model_copy(update={"merge_strategy": MergeStrategy.LAST_WINS})),
        ("parallel_nodes_mismatch", composite.model_copy(update={"max_parallel_nodes": 99})),
        ("digest_mismatch", composite.model_copy(update={"candidate_configuration_digest": "0" * 64})),
        ("digest_mismatch", composite.model_copy(update={"lineage_digest": "1" * 64})),
        ("same_field_conflict", composite.model_copy(update={"deltas": (composite.deltas[0], composite.deltas[0])})),
        (
            "parent_count",
            composite.model_copy(update={"parent_candidate_ids": tuple(reversed(composite.parent_candidate_ids))}),
        ),
        ("composite_static_gate", composite.model_copy(update={"deltas": (bad_value, composite.deltas[1])})),
    )
    for rule, item in tampered:
        with pytest.raises(AgentDesignArchiveError) as refused:
            fresh.append_composite(item, archive=lab.archive, **_SCOPE)
        cause = refused.value.__cause__
        assert isinstance(cause, CompositionRejected)
        assert cause.rule_id == rule
        assert "not-a-merge-or-int" not in str(refused.value)
        assert "not-a-merge-or-int" not in str(cause)
    assert fresh.get_composite(composite.composite_id, **_SCOPE) is None
    # The honest composite is accepted by the fresh store and is idempotent.
    fresh.append_composite(composite, archive=lab.archive, **_SCOPE)
    fresh.append_composite(composite, archive=lab.archive, **_SCOPE)
    assert fresh.get_composite(composite.composite_id, **_SCOPE) == composite


def test_store_refuses_parents_of_another_run_objective_or_baseline(tmp_path: Path, make_store: _Make) -> None:
    lab = _lab(tmp_path, _Port(), store=make_store(tmp_path))
    composite = _composite_of(lab)
    other_baseline = composite.baseline.model_copy(update={"baseline_version_id": "baseline-other"})
    variants = (
        composite.model_copy(update={"search_run_id": "run-other"}),
        composite.model_copy(update={"objective_id": "obj-other"}),
        composite.model_copy(update={"baseline": other_baseline}),
    )
    fresh = _fresh(tmp_path, make_store)
    for item in variants:
        verify_composite_integrity(item)  # digest-valid, so only the store parent checks can refuse it
        with pytest.raises(AgentDesignArchiveError, match="parent is not an evaluated candidate"):
            fresh.append_composite(item, archive=lab.archive, **_SCOPE)
    assert fresh.get_composite(composite.composite_id, **_SCOPE) is None


def test_workspace_run_and_incomplete_evaluation_are_refused_at_compose(tmp_path: Path, make_store: _Make) -> None:
    lab = _lab(tmp_path, _Port(), store=make_store(tmp_path))
    first, second = _parents(lab)
    cases = (
        (second.draft.model_copy(update={"workspace_id": "ws-b"}), second.evaluation, "foreign_workspace"),
        (second.draft.model_copy(update={"search_run_id": "run-other"}), second.evaluation, "binding_mismatch"),
        (second.draft, second.evaluation.model_copy(update={"evidence_complete": False}), "unevaluated_parent"),
    )
    for draft, evaluation, rule in cases:
        with pytest.raises(CompositionRejected) as rejected:
            _compose(lab, [first, W2EvaluatedParent(draft, evaluation, 0.25)])
        assert rejected.value.rule_id == rule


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
