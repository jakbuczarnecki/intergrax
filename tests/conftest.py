# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.
# Use, modification, or distribution without written permission is prohibited.

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def _unrestricted_integration_registration():
    """Tests register synthetic slugs; FRZ-PLG-07 policy tests override this fixture to run enforced."""
    from intergrax.integrations.registry.catalog import _unrestricted_registration_for_tests

    with _unrestricted_registration_for_tests():
        yield


def _integration_catalog_inconsistent() -> bool:
    """Entries behind an unset flag: the next default bootstrap raises "already registered"."""
    from intergrax.integrations.registry import bootstrap, catalog

    return not bootstrap._BOOTSTRAPPED and bool(catalog.list_slugs())


def _restore_integration_catalog() -> None:
    """Clear the catalog and its bootstrap flag together if they disagree."""
    from intergrax.integrations.registry import bootstrap, catalog

    if _integration_catalog_inconsistent():
        catalog.clear_catalog()
        bootstrap.reset_default_integrations_state()


@pytest.fixture(scope="module", autouse=True)
def _consistent_integration_catalog_per_module():
    """Nothing inconsistent crosses a module boundary, whatever the test order."""
    _restore_integration_catalog()
    yield
    _restore_integration_catalog()


@pytest.fixture(autouse=True)
def _consistent_integration_catalog():
    """Nor does a test leave it to the next one (catalog hot reload, registration after a reset).

    State already inconsistent at setup belongs to a module fixture and is left to the module boundary.
    """
    inherited = _integration_catalog_inconsistent()
    yield
    if not inherited:
        _restore_integration_catalog()


def pytest_sessionstart(session: pytest.Session) -> None:
    """Resolve Task nested forward refs after RuntimeCheckpoint is fully defined."""
    from intergrax.runtime.long_running.runtime_checkpoint import RuntimeCheckpoint
    from intergrax.runtime.task.task import Task

    Task.model_rebuild(_types_namespace={"RuntimeCheckpoint": RuntimeCheckpoint})


if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

_REPO_ROOT = ROOT
_FIXTURE_PKG = _REPO_ROOT / "tests" / "fixtures" / "plugin_packages" / "intergrax_catalog_fixture"
_SECURITY_DEFENSE_FIXTURE_PKG = (
    _REPO_ROOT / "tests" / "fixtures" / "plugin_packages" / "intergrax_security_defense_fixture"
)
_ACME_REFERENCE_VK_PLUGIN_PKG = (
    _REPO_ROOT / "examples" / "platform_plugins" / "intergrax_reference_vendor_knowledge_plugin"
)
_REFERENCE_ENTERPRISE_PLUGIN_PKG = (
    _REPO_ROOT / "examples" / "platform_plugins" / "intergrax_reference_enterprise_plugin"
)


def _install_editable_package(package_dir: Path, module_name: str) -> None:
    import importlib
    import shutil

    python = sys.executable
    uv = shutil.which("uv")
    if uv is not None:
        subprocess.check_call(
            [uv, "pip", "install", str(package_dir), "--python", python],
            cwd=str(_REPO_ROOT),
        )
    else:
        subprocess.check_call(
            [python, "-m", "pip", "install", str(package_dir), "-q"],
            cwd=str(_REPO_ROOT),
        )
    importlib.import_module(module_name)


def _install_catalog_fixture_package() -> None:
    _install_editable_package(_FIXTURE_PKG, "intergrax_catalog_fixture")


def _install_security_defense_fixture_package() -> None:
    _install_editable_package(_SECURITY_DEFENSE_FIXTURE_PKG, "intergrax_security_defense_fixture")


def _install_acme_reference_vk_plugin_package() -> None:
    _install_editable_package(_ACME_REFERENCE_VK_PLUGIN_PKG, "acme_reference_vk_plugin")


def _install_reference_enterprise_plugin_package() -> None:
    _install_editable_package(_REFERENCE_ENTERPRISE_PLUGIN_PKG, "intergrax_reference_enterprise_plugin")


@pytest.fixture(scope="session")
def catalog_fixture_installed() -> None:
    """Install catalog entry-point fixture package for pytest (Phase P-Ext.0.5)."""
    _install_catalog_fixture_package()


@pytest.fixture(scope="session")
def security_defense_fixture_installed() -> None:
    """Install security defense EP fixture package for pytest (Phase SEC-EVOL-2)."""
    _install_security_defense_fixture_package()


@pytest.fixture(scope="session")
def acme_reference_vk_plugin_installed() -> None:
    """Install VK-EXT-3 reference external provider entry-point package."""
    _install_acme_reference_vk_plugin_package()


@pytest.fixture(scope="session")
def reference_enterprise_plugin_installed() -> None:
    """Install DOCS-6 multi-capability reference package."""
    _install_reference_enterprise_plugin_package()


@pytest.fixture(scope="session", autouse=True)
def _ensure_agent_fleet_inventory() -> None:
    """Regenerate fleet inventory so gate readiness checks see current migration roster."""
    subprocess.check_call(
        [sys.executable, str(_REPO_ROOT / "scripts" / "maintenance" / "audit_agent_fleet_legacy.py")],
        cwd=str(_REPO_ROOT),
    )


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """When `-m gate` is used without `no_ci`, drop infra-heavy `no_ci` tests from selection."""
    markexpr = str(config.getoption("-m") or "")
    if "no_ci" in markexpr or "gate" not in markexpr:
        return
    deselected: list[pytest.Item] = []
    remaining: list[pytest.Item] = []
    for item in items:
        if item.get_closest_marker("no_ci"):
            deselected.append(item)
        else:
            remaining.append(item)
    if deselected:
        config.hook.pytest_deselected(items=deselected)
        items[:] = remaining


@pytest.fixture
def session_manager_in_memory():
    from testing_support.builder import build_in_memory_session_manager

    return build_in_memory_session_manager()


def pytest_runtest_logreport(report: pytest.TestReport) -> None:
    from tests.qualification.trace_x._trace_x_p5_r2_closed_world_pass1_session import (
        pytest_runtest_logreport as _p5_r2_cw_pass1_logreport,
    )
    from tests.qualification.trace_x._trace_x_p6_pass1_session import (
        pytest_runtest_logreport as _p6_pass1_logreport,
    )

    _p5_r2_cw_pass1_logreport(report)
    _p6_pass1_logreport(report)


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    from tests.qualification.trace_x._trace_x_p5_r2_closed_world_pass1_session import (
        pytest_sessionfinish as _p5_r2_cw_pass1_sessionfinish,
    )
    from tests.qualification.trace_x._trace_x_p6_pass1_session import (
        pytest_sessionfinish as _p6_pass1_sessionfinish,
    )

    _p5_r2_cw_pass1_sessionfinish(session, exitstatus)
    _p6_pass1_sessionfinish(session, exitstatus)
