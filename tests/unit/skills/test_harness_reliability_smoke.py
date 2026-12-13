# © Artur Czarnecki. All rights reserved.

"""Tests for harness.reliability_smoke P6 tool expansion."""

from __future__ import annotations

import pytest
from intergrax.skills.providers.harness.manifests import HARNESS_RELIABILITY_SMOKE
from intergrax.skills.registry.bootstrap import register_default_skills, reset_default_skills_for_tests

pytestmark = [pytest.mark.unit, pytest.mark.gate]


@pytest.fixture(autouse=True)
def _reset() -> None:
    reset_default_skills_for_tests()
    register_default_skills()
    yield
    reset_default_skills_for_tests()


def test_harness_reliability_smoke_includes_p6_tools() -> None:
    assert "security.scan" in HARNESS_RELIABILITY_SMOKE.tool_ids
    assert "workflow.trigger" in HARNESS_RELIABILITY_SMOKE.tool_ids
    assert "observability.query_traces" in HARNESS_RELIABILITY_SMOKE.tool_ids


def test_register_default_skills_reregisters_after_the_catalog_was_cleared() -> None:
    from intergrax.skills.registry.catalog import catalog_snapshot, clear_skill_catalog

    before = set(catalog_snapshot())
    assert before
    clear_skill_catalog()
    assert catalog_snapshot() == {}

    register_default_skills()

    assert set(catalog_snapshot()) == before


def test_register_default_skills_is_idempotent_and_thread_safe() -> None:
    import threading

    from intergrax.skills.registry.catalog import catalog_snapshot, clear_skill_catalog

    before = set(catalog_snapshot())
    clear_skill_catalog()
    errors: list[BaseException] = []

    def _run() -> None:
        try:
            register_default_skills()
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=_run) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)
    assert errors == []
    assert set(catalog_snapshot()) == before
    register_default_skills()
    assert set(catalog_snapshot()) == before
