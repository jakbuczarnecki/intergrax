# © Artur Czarnecki. All rights reserved.

"""Regression: catalog-clearing tests must not leave the default skill bootstrap latched (ECS-S5-42-P19)."""

from __future__ import annotations

from collections.abc import Iterator

import pytest
from intergrax.skills.registry.bootstrap import register_default_skills, reset_default_skills_for_tests
from intergrax.skills.registry.catalog import list_catalog_skill_ids
from tests.unit.capability_catalog.adapters import test_skill_adapter
from tests.unit.marketplace import test_me_rb3_domain_vertical_alignment
from tests.unit.skills import test_skill_x_independent_review_defects

pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def _restore_default_skills() -> Iterator[None]:
    reset_default_skills_for_tests()
    yield
    reset_default_skills_for_tests()


def test_catalog_clearing_test_does_not_latch_empty_default_bootstrap() -> None:
    register_default_skills()
    assert "harness.tool_smoke" in list_catalog_skill_ids()

    test_skill_x_independent_review_defects.test_d2_enabled_does_not_hide_enabled_bundles()

    register_default_skills()
    assert "harness.tool_smoke" in list_catalog_skill_ids()


def test_catalog_isolation_fixtures_do_not_latch_empty_default_bootstrap() -> None:
    register_default_skills()
    for fixture in (
        test_skill_adapter._isolated_catalog,
        test_me_rb3_domain_vertical_alignment._isolated_domain_catalogs,
    ):
        gen = fixture.__wrapped__()
        next(gen)
        with pytest.raises(StopIteration):
            next(gen)
        register_default_skills()
        assert "harness.tool_smoke" in list_catalog_skill_ids()
