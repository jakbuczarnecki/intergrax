# © Artur Czarnecki. All rights reserved.

"""ECS-S2-01-F2: the AHS-XP-03 Memory stores are classified into their own persisted families."""

from __future__ import annotations

import pytest
from intergrax.memory.stores.sqlite_experience_consent_registry import SCHEMA_EXPERIENCE_CONSENT_STORE_VERSION
from intergrax.memory.stores.sqlite_trusted_experience_store import SCHEMA_TRUSTED_EXPERIENCE_V1
from tests.qualification.compat_x import _compat_x_persisted_classifier as classifier
from tests.qualification.compat_x._compat_x_persisted_discovery import (
    build_persisted_mechanical_discovery_report,
    persisted_closed_world_parity_holds,
)
from tests.qualification.compat_x._compat_x_persisted_inventory import PERSISTED_SCHEMA_FAMILIES
from tests.qualification.compat_x._compat_x_persisted_types import (
    PersistedCandidateDisposition,
    PersistedVersionDisposition,
)

pytestmark = [pytest.mark.unit, pytest.mark.gate, pytest.mark.qualification]

_TRUSTED = "intergrax/memory/stores/sqlite_trusted_experience_store.py"
_CONSENT = "intergrax/memory/stores/sqlite_experience_consent_registry.py"
_EXPECTED = {_TRUSTED: "memory.trusted_experience", _CONSENT: "memory.experience_consent"}


def _candidates(module: str):  # type: ignore[no-untyped-def]
    report = build_persisted_mechanical_discovery_report()
    return tuple(c for c in report.raw_candidates if c.module_path.replace("\\", "/") == module)


@pytest.mark.parametrize("module", sorted(_EXPECTED))
def test_every_candidate_of_each_store_is_a_member_of_its_own_family(module: str) -> None:
    candidates = _candidates(module)
    assert candidates
    for candidate in candidates:
        result = classifier.classify_durable_candidate(candidate)
        assert result.disposition == PersistedCandidateDisposition.PERSISTED_FAMILY_MEMBER, candidate.candidate_id
        assert result.family_id == _EXPECTED[module], candidate.candidate_id


def test_the_two_stores_have_distinct_inventory_families() -> None:
    by_id = {f.family_id: f for f in PERSISTED_SCHEMA_FAMILIES}
    trusted = by_id["memory.trusted_experience"]
    consent = by_id["memory.experience_consent"]
    assert trusted.writer_paths == trusted.reader_paths == (_TRUSTED,)
    assert consent.writer_paths == consent.reader_paths == (_CONSENT,)
    assert trusted.version_disposition == PersistedVersionDisposition.EXPLICIT_PAYLOAD_VERSION
    assert trusted.current_version == SCHEMA_TRUSTED_EXPERIENCE_V1
    assert consent.version_disposition == PersistedVersionDisposition.STORE_CONTAINER_VERSION
    assert SCHEMA_EXPERIENCE_CONSENT_STORE_VERSION == 1
    assert persisted_closed_world_parity_holds()


@pytest.mark.parametrize("module", sorted(_EXPECTED))
def test_removing_the_registration_leaves_candidates_unclassified(module: str, monkeypatch: pytest.MonkeyPatch) -> None:
    family = _EXPECTED[module]
    for registry in (
        classifier._MODULE_FAMILY_ANCHOR,
        classifier._SQLITE_SCHEMA_TABLE_FAMILY,
        classifier._MODEL_SYMBOL_FAMILY,
    ):
        for key in [k for k, v in registry.items() if v == family]:
            monkeypatch.delitem(registry, key)
    unclassified = [
        c for c in _candidates(module) if classifier.classify_is_unclassified(classifier.classify_durable_candidate(c))
    ]
    assert unclassified
