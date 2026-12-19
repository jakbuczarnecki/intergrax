# © Artur Czarnecki. All rights reserved.

"""AFS-W3-23-P3 -- direct-serving classification (A4-040, EDER-F-0149) and retention scope (W-10).

Every direct ``uvicorn.run`` site over ``intergrax/`` and ``applications/`` is a development or
example entrypoint listed here with its class; any other site fails. A development entrypoint that
can be started in a strict profile refuses instead of serving. Artifact retention is composed in
exactly the strict-production hosts that run a sweep consumer, and composes nothing by default.
"""

from __future__ import annotations

import ast
import importlib
import sys
from pathlib import Path

import pytest
from intergrax.applications._shared.development_serving_guard import (
    DevelopmentServingRefusedError,
    refuse_strict_development_serving,
)
from intergrax.applications.contracts.execution_mode import ExecutionMode

pytestmark = [pytest.mark.unit, pytest.mark.gate]

_REPO_ROOT = Path(__file__).resolve().parents[3]
_SCAN_ROOTS = ("intergrax", "applications")

# Direct ``uvicorn.run`` call sites: path -> entrypoint class. None is strict-production capable.
DEVELOPMENT_OR_EXAMPLE_SITES: dict[str, str] = {
    "applications/attestation_demo/host/main.py": "example host (fixed lab manifest)",
    "applications/intergrax_assistant_application/host/main.py": "development host (lab profile)",
    "applications/lab_application/host/main.py": "development host (refuses strict profile)",
    "applications/poc_template_application/host/main.py": "example host (fixed lab manifest)",
    "intergrax/applications/harness/app.py": "development helper (refuses strict mode)",
    "intergrax/applications/harness/external_project/app.py": "example project (fixed balanced mode)",
    "intergrax/cli/run.py": "development CLI (strict hosts export a refusing placeholder)",
}


def _is_excluded(parts: tuple[str, ...]) -> bool:
    mirror = len(parts) >= 4 and parts[0] == "applications" and parts[2:4] == ("docker", "runtime-context")
    return mirror or "tests" in parts


def _direct_serving_calls(source: str) -> int:
    tree = ast.parse(source)
    modules = {"uvicorn"}
    functions: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules |= {alias.asname for alias in node.names if alias.name == "uvicorn" and alias.asname}
        elif isinstance(node, ast.ImportFrom) and node.module == "uvicorn":
            functions |= {alias.asname or alias.name for alias in node.names if alias.name == "run"}
    count = 0
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if isinstance(func, ast.Name) and func.id in functions:
            count += 1
        elif (
            isinstance(func, ast.Attribute)
            and func.attr == "run"
            and isinstance(func.value, ast.Name)
            and func.value.id in modules
        ):
            count += 1
    return count


def _observed_sites(repo_root: Path) -> set[str]:
    observed: set[str] = set()
    for root in _SCAN_ROOTS:
        for path in (repo_root / root).rglob("*.py"):
            relative = path.relative_to(repo_root)
            if _is_excluded(relative.parts):
                continue
            source = path.read_text(encoding="utf-8-sig", errors="replace")
            if "uvicorn" in source and _direct_serving_calls(source):
                observed.add(relative.as_posix())
    return observed


def _unlisted_sites(observed: set[str], listed: dict[str, str]) -> list[str]:
    return sorted(observed - set(listed))


def test_every_direct_uvicorn_run_site_is_a_listed_development_or_example_entrypoint() -> None:
    assert _unlisted_sites(_observed_sites(_REPO_ROOT), DEVELOPMENT_OR_EXAMPLE_SITES) == []


def test_listed_sites_still_call_uvicorn_run() -> None:
    assert set(DEVELOPMENT_OR_EXAMPLE_SITES) == _observed_sites(_REPO_ROOT)


@pytest.mark.parametrize(
    "source",
    [
        "import uvicorn\nuvicorn.run(app)\n",
        "import uvicorn as server\nserver.run(app)\n",
        "from uvicorn import run as serve\nserve(app)\n",
    ],
    ids=["attribute", "module-alias", "from-import"],
)
def test_seeded_unlisted_direct_serving_site_is_reported(tmp_path: Path, source: str) -> None:
    relative = "applications/zz_new_application/host/main.py"
    (tmp_path / relative).parent.mkdir(parents=True)
    (tmp_path / relative).write_text(source, encoding="utf-8")

    assert _unlisted_sites(_observed_sites(tmp_path), DEVELOPMENT_OR_EXAMPLE_SITES) == [relative]


def test_guard_refuses_strict_and_allows_other_modes() -> None:
    with pytest.raises(DevelopmentServingRefusedError):
        refuse_strict_development_serving(entrypoint="x.host.main", execution_mode=ExecutionMode.STRICT)
    for mode in (ExecutionMode.BALANCED, ExecutionMode.EXPLORATORY):
        refuse_strict_development_serving(entrypoint="x.host.main", execution_mode=mode)


def test_harness_application_serve_refuses_strict_mode_before_serving(monkeypatch: pytest.MonkeyPatch) -> None:
    import uvicorn
    from intergrax.applications.harness.app import HarnessApplication

    def _must_not_serve(*args: object, **kwargs: object) -> None:
        raise AssertionError("uvicorn.run must not be reached for a strict mode")

    monkeypatch.setattr(uvicorn, "run", _must_not_serve)
    with pytest.raises(DevelopmentServingRefusedError):
        HarnessApplication("demo").mode("strict").serve()


def test_lab_host_refuses_a_strict_profile_at_import(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LAB_BACKEND_ENV", "prod")
    monkeypatch.setenv("LAB_SECRETS_BACKEND", "doppler")
    monkeypatch.setenv("INTERGRAX_HARNESS_API_KEY", "test-key")
    monkeypatch.delitem(sys.modules, "lab_application.host.main", raising=False)
    with pytest.raises(DevelopmentServingRefusedError):
        importlib.import_module("lab_application.host.main")
    assert "lab_application.host.main" not in sys.modules


# --- W-10 retention scope (D-03 option c) ---------------------------------------------------------

_RETENTION_COMPOSING_HOSTS = frozenset({"legal_application", "local_workspace_application"})
_STRICT_PRODUCTION_HOSTS_WITHOUT_SWEEP_CONSUMER = frozenset(
    {"research_application", "governed_contractor_application", "dispute_sim_application"},
)


def _host_sources(application: str) -> list[tuple[Path, ast.Module]]:
    root = _REPO_ROOT / "applications" / application
    return [
        (path, ast.parse(path.read_text(encoding="utf-8-sig")))
        for path in sorted(root.rglob("*.py"))
        if "tests" not in path.relative_to(root).parts
    ]


def _calls(tree: ast.Module, name: str) -> list[ast.Call]:
    return [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and (
            (isinstance(node.func, ast.Name) and node.func.id == name)
            or (isinstance(node.func, ast.Attribute) and node.func.attr == name)
        )
    ]


def test_only_legal_and_local_workspace_compose_artifact_retention() -> None:
    composing = {
        application.name
        for application in (_REPO_ROOT / "applications").iterdir()
        if application.is_dir()
        and any(_calls(tree, "open_artifact_store_at") for _, tree in _host_sources(application.name))
    }
    assert composing == _RETENTION_COMPOSING_HOSTS


def test_other_strict_production_hosts_have_no_retention_sweep_consumer() -> None:
    # The sweep runs only in the durable queue worker (queue_worker_wiring.py:166-246, via
    # ``artifact_sweep_tenant_ids``). Research and the governed contractor never wire a queue
    # worker (``include_queue_worker`` is declared and unused); Dispute Sim wires one without the
    # ``document_store`` the strict durable path needs (host/factory.py:127-141), so a strict
    # worker raises EAGER_WORKER_FORBIDDEN_IN_PRODUCTION (queue_worker_wiring.py:294-298).
    for application in ("research_application", "governed_contractor_application"):
        assert not [c for _, tree in _host_sources(application) for c in _calls(tree, "wire_optional_queue_execution")]
    dispute_calls = [
        call
        for _, tree in _host_sources("dispute_sim_application")
        for call in _calls(tree, "wire_optional_queue_execution")
    ]
    assert len(dispute_calls) == 1
    assert {keyword.arg for keyword in dispute_calls[0].keywords}.isdisjoint(
        {"document_store", "artifact_store", "artifact_audit", "artifact_sweep_tenant_ids"},
    )
    assert _STRICT_PRODUCTION_HOSTS_WITHOUT_SWEEP_CONSUMER.isdisjoint(_RETENTION_COMPOSING_HOSTS)


def test_retention_composes_nothing_and_deletes_nothing_by_default() -> None:
    from intergrax.contracts.persistence_topology import PersistenceTopology

    from legal_application.host.retention_wiring import resolve_legal_retention_wiring
    from legal_application.host.settings import LegalBackendSettings
    from local_workspace_application.host.artifact_retention import ArtifactRetentionSweepSchedule

    settings = LegalBackendSettings()
    assert settings.artifact_retention_tenant_ids == ()
    assert not settings.artifact_store_sqlite_path
    assert (
        resolve_legal_retention_wiring(
            settings,
            production_mode=False,
            required_topology=PersistenceTopology.DURABLE_SINGLE_HOST,
            document_store=None,
        )
        is None
    )
    with pytest.raises(ValueError, match="tenant"):
        ArtifactRetentionSweepSchedule(lambda: pytest.fail("no queue"), tenant_ids=())


# --- W-10 fail-closed gate: a composed artifact store needs composed retention (AFS-W3-23-P6) -----

_ARTIFACT_STORE_COMPOSERS = frozenset(
    {"open_artifact_store_at", "open_sqlite_artifact_store", "SQLiteArtifactStore", "InMemoryArtifactStore"},
)
_RETENTION_COMPOSERS = frozenset({"compose_worker_artifact_services", "require_worker_retention_composition"})


def _called_names(tree: ast.Module) -> set[str]:
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Name):
                names.add(func.id)
            elif isinstance(func, ast.Attribute):
                names.add(func.attr)
    return names


def _composes_retention(trees: list[ast.Module]) -> bool:
    for tree in trees:
        if _called_names(tree) & _RETENTION_COMPOSERS:
            return True
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and any(k.arg == "artifact_sweep_tenant_ids" for k in node.keywords):
                return True
    return False


def _is_strict_production_host(application_root: Path) -> bool:
    main = application_root / "host" / "main.py"
    if not main.is_file():
        return False
    tree = ast.parse(main.read_text(encoding="utf-8-sig"))
    return "StrictProductionAsgiPlaceholder" in _called_names(tree)


def _hosts_with_store_without_retention(repo_root: Path) -> list[str]:
    offenders: list[str] = []
    for application in sorted((repo_root / "applications").iterdir()):
        if not application.is_dir() or not _is_strict_production_host(application):
            continue
        trees = [
            ast.parse(path.read_text(encoding="utf-8-sig"))
            for path in sorted(application.rglob("*.py"))
            if "tests" not in path.relative_to(application).parts
        ]
        composes_store = any(_called_names(tree) & _ARTIFACT_STORE_COMPOSERS for tree in trees)
        if composes_store and not _composes_retention(trees):
            offenders.append(application.name)
    return offenders


def test_no_strict_production_host_composes_an_artifact_store_without_retention() -> None:
    assert _hosts_with_store_without_retention(_REPO_ROOT) == []


def test_gate_covers_the_two_composing_hosts_as_the_passing_case() -> None:
    for application in sorted(_RETENTION_COMPOSING_HOSTS):
        root = _REPO_ROOT / "applications" / application
        assert _is_strict_production_host(root)
        trees = [tree for _, tree in _host_sources(application)]
        assert any(_called_names(tree) & _ARTIFACT_STORE_COMPOSERS for tree in trees)
        assert _composes_retention(trees)


def _write_host(root: Path, files: dict[str, str]) -> None:
    host = root / "applications" / "zz_host"
    (host / "host").mkdir(parents=True)
    (host / "host" / "main.py").write_text("app = StrictProductionAsgiPlaceholder(application_package='zz')\n")
    for name, source in files.items():
        (host / name).write_text(source, encoding="utf-8")


@pytest.mark.parametrize(
    "source",
    [
        "store = open_artifact_store_at(path)\n",
        "store = mod.SQLiteArtifactStore(path)\n",
        "store = InMemoryArtifactStore()\n",
    ],
    ids=["open-at", "attribute", "in-memory"],
)
def test_seeded_host_with_store_and_no_retention_fails_the_gate(tmp_path: Path, source: str) -> None:
    _write_host(tmp_path, {"host/wiring.py": source})
    assert _hosts_with_store_without_retention(tmp_path) == ["zz_host"]


def test_seeded_host_with_store_and_retention_passes_and_non_strict_host_is_ignored(tmp_path: Path) -> None:
    source = "store = open_artifact_store_at(p)\ncompose_worker_artifact_services(r, artifact_store=store)\n"
    _write_host(tmp_path, {"host/wiring.py": source})
    assert _hosts_with_store_without_retention(tmp_path) == []
    other = tmp_path / "applications" / "zz_lab" / "host"
    other.mkdir(parents=True)
    (other / "main.py").write_text("app = None\n")
    (other / "wiring.py").write_text("store = open_artifact_store_at(p)\n")
    assert _hosts_with_store_without_retention(tmp_path) == []


# --- include_queue_worker is refused where no queue worker is wired --------------------------------


_X = {"host": "X", "setting_env": "X_INCLUDE_QUEUE_WORKER"}


def test_refusal_helper_is_strict_only_and_names_the_setting() -> None:
    from intergrax.applications._shared.unwired_queue_worker_refusal import (
        UnwiredQueueWorkerConfigurationError,
        refuse_unwired_queue_worker,
    )

    refuse_unwired_queue_worker(**_X, include_queue_worker=False, production_mode=True)
    refuse_unwired_queue_worker(**_X, include_queue_worker=True, production_mode=False)
    with pytest.raises(UnwiredQueueWorkerConfigurationError, match="X_INCLUDE_QUEUE_WORKER.*no queue worker is wired"):
        refuse_unwired_queue_worker(**_X, include_queue_worker=True, production_mode=True)


def test_research_strict_host_refuses_include_queue_worker() -> None:
    from dataclasses import replace

    from intergrax.applications._shared.unwired_queue_worker_refusal import UnwiredQueueWorkerConfigurationError

    from research_application.host.factory import create_research_backend_app
    from research_application.host.settings import ResearchBackendSettings

    settings = replace(ResearchBackendSettings.from_env(), include_queue_worker=True)
    with pytest.raises(UnwiredQueueWorkerConfigurationError, match="RESEARCH_INCLUDE_QUEUE_WORKER"):
        create_research_backend_app(registry_projection=None, settings=settings)  # type: ignore[arg-type]


def test_governed_contractor_strict_host_refuses_include_queue_worker() -> None:
    from dataclasses import replace

    from intergrax.applications._shared.unwired_queue_worker_refusal import UnwiredQueueWorkerConfigurationError

    from governed_contractor_application.host.factory import create_governed_contractor_backend_app
    from governed_contractor_application.host.settings import GovernedContractorBackendSettings

    settings = replace(GovernedContractorBackendSettings.from_env(), include_queue_worker=True)
    with pytest.raises(UnwiredQueueWorkerConfigurationError, match="GOVERNED_CONTRACTOR_INCLUDE_QUEUE_WORKER"):
        create_governed_contractor_backend_app(registry_projection=None, settings=settings)  # type: ignore[arg-type]
