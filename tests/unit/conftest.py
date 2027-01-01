# © Artur Czarnecki. All rights reserved.

"""CI smoke scope — lightweight representative unit tests for merge/PR feedback."""

from __future__ import annotations

from collections.abc import Generator

import pytest

# Whole directories: typed contracts only (pure pydantic / schema).
CI_SMOKE_DIR_PREFIXES: tuple[str, ...] = (
    "tests/unit/contracts/",
    "tests/contract/core/plugins/",
)

# High-signal single modules across harness layers (deterministic, no catalog bootstrap).
CI_SMOKE_FILES: frozenset[str] = frozenset(
    {
        "tests/unit/agents/authoring/test_step_outcome.py",
        "tests/unit/agents/authoring/test_decisions.py",
        "tests/unit/agents/authoring/test_step_loop.py",
        "tests/unit/agents/authoring/test_shared_context_view.py",
        "tests/unit/runtime/nexus/tools/test_capability_payload_tool_plan.py",
        "tests/unit/runtime/nexus/tools/test_tool_gateway.py",
        "tests/unit/runtime/nexus/context/test_context_budget.py",
        "tests/unit/runtime/nexus/context/test_context_engine.py",
        "tests/unit/runtime/nexus/test_orchestration_capabilities.py",
        "tests/unit/runtime/migration/test_decision_critic_parity.py",
        "tests/unit/prompts/test_prompt_registry_resolver.py",
        "tests/unit/tools/registry/test_wiring.py",
        "tests/unit/llm_adapters/test_adapter_response_contract.py",
        "tests/unit/applications/test_manifest.py",
        "tests/unit/applications/test_manifest_conformance.py",
        "tests/unit/applications/test_prompt_wiring.py",
        "tests/unit/applications/test_capability_graph_wiring.py",
        "tests/unit/applications/test_registry_wiring.py",
        "tests/unit/applications/test_package_wiring.py",
        "tests/unit/applications/test_afs_w3_18_principal_tenant_behaviour.py",
        "tests/unit/applications/test_scaffold_acceptance.py",
        "tests/unit/applications/test_application_dependency_model.py",
        "tests/unit/core/plugins/test_catalog_bootstrap.py",
        "tests/unit/knowledge/contracts/test_document_conformance.py",
        "tests/unit/scripts/proof/test_all_initialized_scenario_architecture.py",
        "tests/unit/governance/test_no_em_dash_ratchet.py",
    }
)

# Modules inside the smoke directories that spawn subprocesses (cold-import proofs); they stay in
# the full gate run but are not part of the fast PR smoke selection (purity audit: subprocess_script).
CI_SMOKE_EXCLUDED_FILES: frozenset[str] = frozenset(
    {
        "tests/unit/contracts/capability_catalog/test_capability_catalog_architecture_gates.py",
        "tests/unit/contracts/test_contracts_import_boundary.py",
        "tests/unit/contracts/test_runtime_event_contract_boundary.py",
    }
)


def _rel_test_path(nodeid: str) -> str:
    return nodeid.replace("\\", "/").split("::", 1)[0]


def _in_ci_smoke_scope(nodeid: str) -> bool:
    rel = _rel_test_path(nodeid)
    if rel in CI_SMOKE_EXCLUDED_FILES:
        return False
    if rel in CI_SMOKE_FILES:
        return True
    return any(rel.startswith(prefix) for prefix in CI_SMOKE_DIR_PREFIXES)


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    for item in items:
        if item.get_closest_marker("no_ci"):
            continue
        if _in_ci_smoke_scope(item.nodeid):
            item.add_marker(pytest.mark.ci_smoke)


@pytest.fixture(scope="session")
def _otel_in_memory_span_exporter() -> object:
    otel_trace = pytest.importorskip("opentelemetry.trace")
    exporter_module = pytest.importorskip("opentelemetry.sdk.trace.export.in_memory_span_exporter")
    provider_module = pytest.importorskip("opentelemetry.sdk.trace")
    processor_module = pytest.importorskip("opentelemetry.sdk.trace.export")

    exporter = exporter_module.InMemorySpanExporter()
    provider = provider_module.TracerProvider()
    provider.add_span_processor(processor_module.SimpleSpanProcessor(exporter))
    otel_trace.set_tracer_provider(provider)
    return exporter


@pytest.fixture
def span_exporter(_otel_in_memory_span_exporter: object) -> Generator[object, None, None]:
    exporter = _otel_in_memory_span_exporter
    exporter.clear()
    yield exporter
    exporter.clear()


P4_INTEGRITY_PASSED_TEST_IDS: set[str] = set()

_P4_INTEGRITY_MATRIX_MODULE = "tests/unit/applications/integrations/test_trace_x_p5_r2_p4_r2_r1_integrity_matrix.py"


def _p4_integrity_test_function_name(nodeid: str) -> str:
    tail = nodeid.split("::")[-1]
    return tail.split("[", 1)[0]


def pytest_runtest_logreport(report: pytest.TestReport) -> None:
    if report.when != "call" or not report.passed:
        return
    P4_INTEGRITY_PASSED_TEST_IDS.add(_p4_integrity_test_function_name(report.nodeid))


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    if session.config.option.collectonly:
        # Nothing ran, so there is no pass evidence to check (the collection gate runs --collect-only).
        return
    collected_modules = {item.nodeid.replace("\\", "/").split("::", 1)[0] for item in session.items}
    if _P4_INTEGRITY_MATRIX_MODULE not in collected_modules:
        return
    from tests.unit.applications.integrations._p4_integrity_matrix_catalog import (
        P4_INTEGRITY_QUALIFICATION_MATRIX,
    )

    required = {row.test_id for row in P4_INTEGRITY_QUALIFICATION_MATRIX}
    missing = sorted(required - P4_INTEGRITY_PASSED_TEST_IDS)
    if missing:
        session.exitstatus = 1
        reporter = session.config.pluginmanager.get_plugin("terminalreporter")
        if reporter is not None:
            reporter.write_line(
                "P4 integrity matrix missing passed evidence tests: " + ", ".join(missing),
                red=True,
            )
