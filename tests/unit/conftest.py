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
        "tests/unit/runtime/architecture/test_diag_foundation_5_destructive_proof.py",
    }
)


def _rel_test_path(nodeid: str) -> str:
    return nodeid.replace("\\", "/").split("::", 1)[0]


def _in_ci_smoke_scope(nodeid: str) -> bool:
    rel = _rel_test_path(nodeid)
    if rel in CI_SMOKE_FILES:
        return True
    return any(rel.startswith(prefix) for prefix in CI_SMOKE_DIR_PREFIXES)


@pytest.hookimpl(trylast=True)
def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    _diag_split_items(config, items)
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


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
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


# --- DIAG ONLY (AFS-W2-08), never merge: failure listing and deterministic half split -----------
import hashlib as _diag_hashlib  # noqa: E402

_DIAG_PARTS = 2
_DIAG_PART = 0
_DIAG_WORKER = False


def _diag_file_part(nodeid: str) -> int:
    rel = _rel_test_path(nodeid)
    return int(_diag_hashlib.sha256(rel.encode("utf-8")).hexdigest(), 16) % _DIAG_PARTS


def _diag_is_controller(config: pytest.Config) -> bool:
    return not hasattr(config, "workerinput")


def _diag_line(text: str) -> None:
    import sys

    if _DIAG_WORKER:
        return

    sys.stderr.write(text + "\n")
    sys.stderr.flush()


def _diag_msg(report: object) -> tuple[str, str]:
    longrepr = getattr(report, "longrepr", None)
    if longrepr is None:
        return "Unknown", ""
    crash = getattr(longrepr, "reprcrash", None)
    if crash is not None:
        text = str(getattr(crash, "message", ""))
    elif isinstance(longrepr, tuple):
        text = str(longrepr[-1])
    else:
        text = str(longrepr)
    text = " ".join(text.split())
    head, sep, rest = text.partition(":")
    if sep and head.replace(".", "").replace("_", "").isalnum():
        return head, rest.strip()[:300]
    return "Unknown", text[:300]


def _diag_split_items(config: pytest.Config, items: list[pytest.Item]) -> None:
    keep: list[pytest.Item] = []
    drop: list[pytest.Item] = []
    for item in items:
        (keep if _diag_file_part(item.nodeid) == _DIAG_PART else drop).append(item)
    if drop:
        config.hook.pytest_deselected(items=drop)
        items[:] = keep
    files_kept = {_rel_test_path(i.nodeid) for i in keep}
    files_drop = {_rel_test_path(i.nodeid) for i in drop}
    info = {
        "files_kept": len(files_kept),
        "files_dropped": len(files_drop),
        "items_kept": len(keep),
        "items_dropped": len(drop),
    }
    if hasattr(config, "workeroutput"):
        config.workeroutput["diag_split"] = info
    else:
        _diag_line(f"DIAG-SPLIT part={_DIAG_PART}/{_DIAG_PARTS} {info}")


@pytest.hookimpl(optionalhook=True)
def pytest_testnodedown(node: object, error: object) -> None:
    out = getattr(node, "workeroutput", None) or {}
    info = out.get("diag_split")
    if info is not None:
        gw = getattr(getattr(node, "gateway", None), "id", "?")
        _diag_line(f"DIAG-SPLIT part={_DIAG_PART}/{_DIAG_PARTS} node={gw} {info}")


def pytest_configure(config: pytest.Config) -> None:
    global _DIAG_WORKER
    _DIAG_WORKER = hasattr(config, "workerinput")


def pytest_runtest_logreport(report: pytest.TestReport) -> None:
    if report.when == "call" and report.passed:
        P4_INTEGRITY_PASSED_TEST_IDS.add(_p4_integrity_test_function_name(report.nodeid))
    if report.failed:
        exc, msg = _diag_msg(report)
        _diag_line(f"DIAG-FAIL {report.nodeid} | {report.when} | {exc}: {msg}")


def pytest_collectreport(report: pytest.CollectReport) -> None:
    if report.failed:
        exc, msg = _diag_msg(report)
        _diag_line(f"DIAG-FAIL {report.nodeid} | collect | {exc}: {msg}")
