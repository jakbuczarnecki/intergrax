# © Artur Czarnecki. All rights reserved.

"""KR-07: the HARDEN-2A observing wrapper must accept the ProblemPersistence write signature."""

from __future__ import annotations

import importlib.util
import inspect
from pathlib import Path

import pytest
from intergrax.contracts.diagnostics.problem_persistence import ProblemPersistence

pytestmark = pytest.mark.gate

_WORKER = (
    Path(__file__).parents[3]
    / "integration"
    / "applications"
    / "architecture"
    / "harden_2a_concurrency_proof_worker.py"
)


def _load_worker():
    spec = importlib.util.spec_from_file_location("_harden_2a_worker_kr07", _WORKER)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_observing_wrapper_write_signatures_match_protocol() -> None:
    wrapper = _load_worker().ObservingProblemPersistence
    pairs = {
        "create": (ProblemPersistence.create, wrapper.create),
        "update": (ProblemPersistence.update, wrapper.update),
    }
    for name, (protocol_method, wrapper_method) in pairs.items():
        expected = inspect.signature(protocol_method)
        actual = inspect.signature(wrapper_method)
        assert list(actual.parameters) == list(expected.parameters), name


def test_observing_wrapper_forwards_indexed_subject_refs() -> None:
    from intergrax.runtime.diagnostics.persistence_conformance import (
        sample_problem,
        sample_subject_refs,
    )
    from testing_support.runtime.diagnostics.problem_persistence_test_support import (
        document_store_problem_persistence_for_tests,
    )

    wrapper = _load_worker().ObservingProblemPersistence(document_store_problem_persistence_for_tests())
    record = sample_problem()
    refs = sample_subject_refs(record)
    created = wrapper.create(record, indexed_subject_refs=refs)
    assert created.problem_id == record.problem_id
    assert wrapper.find_by_subject_ref(tenant_id=record.tenant_id, subject_ref=refs[0]) is not None
