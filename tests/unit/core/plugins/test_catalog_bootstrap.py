# © Artur Czarnecki. All rights reserved.

from __future__ import annotations

import threading
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor

import pytest
from intergrax.core import catalog_bootstrap
from intergrax.core.catalog_bootstrap import (
    bootstrap_catalogs,
    reset_tier0_catalog_bootstrap_for_tests,
)
from intergrax.core.catalog_snapshot import snapshot_catalogs
from intergrax.integrations.examples.custom_memory_kv import MANIFEST, CustomMemoryKvPlugin
from intergrax.integrations.registry import bootstrap as integration_bootstrap
from intergrax.integrations.registry.bootstrap import reset_default_integrations_state
from intergrax.integrations.registry.catalog import clear_catalog
from intergrax.skills.registry.bootstrap import reset_default_skills_for_tests
from intergrax.skills.registry.catalog import clear_skill_catalog
from intergrax.tools.registry.bootstrap import reset_default_tools_bootstrap
from intergrax.tools.registry.catalog import clear_tool_catalog

pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def _reset_catalogs() -> Iterator[None]:
    clear_catalog()
    clear_tool_catalog()
    clear_skill_catalog()
    reset_default_integrations_state()
    reset_default_tools_bootstrap()
    reset_default_skills_for_tests()
    reset_tier0_catalog_bootstrap_for_tests()
    yield
    clear_catalog()
    clear_tool_catalog()
    clear_skill_catalog()
    reset_default_integrations_state()
    reset_default_tools_bootstrap()
    reset_default_skills_for_tests()
    reset_tier0_catalog_bootstrap_for_tests()


def test_bootstrap_catalogs_registers_shipped_bundles() -> None:
    bootstrap_catalogs(register_shipped=True)
    snap = snapshot_catalogs()
    assert "rag" in snap.tool_bundle_ids
    assert "harness" in snap.skill_bundle_ids
    assert snap.integration_slugs


def test_bootstrap_catalogs_idempotent_shipped() -> None:
    bootstrap_catalogs(register_shipped=True)
    first = snapshot_catalogs()
    bootstrap_catalogs(register_shipped=True)
    second = snapshot_catalogs()
    assert first == second


def test_bootstrap_re_registers_shipped_after_catalog_cleared() -> None:
    bootstrap_catalogs(register_shipped=True)
    clear_catalog()
    bootstrap_catalogs(register_shipped=True)
    snap = snapshot_catalogs()
    assert snap.integration_slugs


def test_bootstrap_re_registers_skills_after_skill_catalog_cleared() -> None:
    bootstrap_catalogs(register_shipped=True)
    clear_skill_catalog()
    bootstrap_catalogs(register_shipped=True)
    snap = snapshot_catalogs()
    assert "harness" in snap.skill_bundle_ids


def test_bootstrap_registers_explicit_integration_plugin() -> None:
    result = bootstrap_catalogs(
        register_shipped=False,
        integration_plugins=(CustomMemoryKvPlugin,),
    )
    assert result.integration_plugins == 1
    snap = snapshot_catalogs()
    assert MANIFEST.slug in snap.integration_slugs


_THREADS = 8


def test_concurrent_first_bootstraps_equal_a_single_one(monkeypatch: pytest.MonkeyPatch) -> None:
    bootstrap_catalogs(register_shipped=True)
    single = snapshot_catalogs()
    clear_catalog()
    clear_tool_catalog()
    clear_skill_catalog()
    reset_default_integrations_state()
    reset_default_tools_bootstrap()
    reset_default_skills_for_tests()
    reset_tier0_catalog_bootstrap_for_tests()

    half_registered = threading.Event()
    others_returned = threading.Event()
    register_core = integration_bootstrap.register_core_integrations

    def _register_core_slowly(*, override: bool = False) -> None:
        register_core(override=override)
        if not half_registered.is_set():
            # The window: the catalog is filled, the process is not yet marked as bootstrapped.
            half_registered.set()
            others_returned.wait(timeout=1.0)

    monkeypatch.setattr(integration_bootstrap, "register_core_integrations", _register_core_slowly)
    barrier = threading.Barrier(_THREADS)

    def _follower() -> None:
        barrier.wait(timeout=10.0)
        bootstrap_catalogs(register_shipped=True)

    with ThreadPoolExecutor(max_workers=_THREADS + 1) as pool:
        first = pool.submit(bootstrap_catalogs, register_shipped=True)
        assert half_registered.wait(timeout=60.0)
        followers = [pool.submit(_follower) for _ in range(_THREADS)]
        errors = [follower.exception(timeout=60.0) for follower in followers]
        others_returned.set()
        errors.append(first.exception(timeout=60.0))

    assert errors == [None] * (_THREADS + 1)
    assert snapshot_catalogs() == single


def test_concurrent_explicit_plugin_registration_skips_the_second(monkeypatch: pytest.MonkeyPatch) -> None:
    both_checked = threading.Barrier(2)
    register = catalog_bootstrap.register_integration_plugin

    def _register_after_both_checks(plugin_type: type, *, override: bool = False) -> None:
        try:
            both_checked.wait(timeout=1.0)
        except threading.BrokenBarrierError:
            pass  # expected when the calls take turns: only one of them registers
        register(plugin_type, override=override)

    monkeypatch.setattr(catalog_bootstrap, "register_integration_plugin", _register_after_both_checks)

    def _bootstrap() -> int:
        return bootstrap_catalogs(
            register_shipped=False,
            integration_plugins=(CustomMemoryKvPlugin,),
            on_conflict="skip",
        ).integration_plugins

    with ThreadPoolExecutor(max_workers=2) as pool:
        counts = sorted(future.result(timeout=60.0) for future in [pool.submit(_bootstrap) for _ in range(2)])

    assert counts == [0, 1]
