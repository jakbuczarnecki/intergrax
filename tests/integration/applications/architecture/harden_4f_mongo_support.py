# © Artur Czarnecki. All rights reserved.

"""HARDEN-4F — shared Mongo docker lifecycle + Mongo-backed product host helpers."""

from __future__ import annotations

import os
import shutil
import subprocess
import threading
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Protocol

import pytest
from applications.governed_contractor_application.tests.host.strict_serving_test_environment import (
    close_strict_serving_session,
    install_strict_serving_test_environment,
    strict_serving_settings,
)
from applications.governed_contractor_application.tests.host.test_gr6_wire_production_decision_governance import (
    _test_policy_bundle,
)
from fastapi import FastAPI
from fastapi.testclient import TestClient
from intergrax.applications._shared.diagnostic_read_wiring import (
    build_diagnostic_read_service,
    resolve_host_diagnostic_read_dependencies,
)
from intergrax.applications._shared.harness_host_runtime import HarnessHostRuntime
from intergrax.applications._shared.integration_wiring import bootstrap_application_integration_catalog
from intergrax.integrations._shared.conformance import assert_conditional_document_store
from intergrax.integrations._shared.partition_atomic_conformance import (
    assert_partition_atomic_document_store,
)
from intergrax.integrations.contracts.base import IntegrationConfigurationError
from intergrax.integrations.contracts.document_store import ConditionalDocumentStore
from intergrax.integrations.contracts.partition_atomic_document_store import (
    PartitionAtomicDocumentStore,
)
from intergrax.integrations.providers.document_store.mongodb.bundle import create_mongodb_document_store
from intergrax.runtime.diagnostics.document_store_problem_persistence import (
    DocumentStoreProblemPersistence,
)
from intergrax.runtime.diagnostics.problem_lifecycle import Problem, ProblemId
from intergrax.runtime.events.runtime_event import RuntimeEvent, RuntimeEventType
from pymongo.errors import PyMongoError
from testing_support.runtime.diagnostics.problem_persistence_test_support import (
    document_store_occurrence_persistence_for_tests,
    document_store_problem_persistence_for_tests,
    query_all_occurrences_for_problem,
)
from tests.integration.runtime.diag_final_otel_support import attach_retry_violation_injector
from tests.qualification.prod_q._prod_q_strict_http_caller_auth import strict_http_auth_headers
from tests.qualification.prod_q._prod_q_strict_http_invocation_identity_support import (
    run_request_json,
)
from tests.unit.applications.governed_contractor.test_prod_q_r1_r7_d4_strict_production_gca_launcher import (
    _GCA_ENV,
    _gca_environment,
    _host_runtime_for_startup,
    _open_with_activation,
)

from governed_contractor_application.host.strict_production_serving import (
    create_governed_contractor_strict_production_asgi_app,
)

_REPO_ROOT = Path(__file__).resolve().parents[4]
_COMPOSE_FILE = _REPO_ROOT / "infra" / "docker" / "mongodb" / "docker-compose.yml"
_COMPOSE_PROJECT = "harden-4f-mongo-proof"
_DEFAULT_BOOTSTRAP_URI = "mongodb://localhost:27017"
_DEFAULT_URI = "mongodb://localhost:27017/?replicaSet=rs0"
_DEFAULT_DATABASE = "intergrax_harden_4f"
_COLLECTION_PREFIX = "harden_4f_"
_DOCUMENT_PARTITION_PREFIX = "intergrax.diagnostic_problem.v1"
_PROBE_PARTITION = "harden-4f-probe"
_PROBE_ROW_KEY = "reachability"
_REACHABILITY_TIMEOUT_SECONDS = 30.0
_REACHABILITY_POLL_SECONDS = 0.5
_MONGO_SELECTION_TIMEOUT_MS = 2000
_ROUTE_PREFIX = "/v1/governed_contractor"
# STRICT serving binds execution to one authoritative tenant: the activated environment.
HARDEN_4F_TENANT = _GCA_ENV

_stopped_container_id: str | None = None


class ProductHostExecutionComposition(Protocol):
    """Minimal PRODUCT host surface for HTTP execution + runtime event truth checks."""

    client: TestClient
    runtime: HarnessHostRuntime


@dataclass(frozen=True, slots=True)
class Harden4FMongoHostComposition:
    """PRODUCT host with Mongo-backed DocumentStore for Problem persistence."""

    app: FastAPI
    client: TestClient
    runtime: HarnessHostRuntime
    document_store: ConditionalDocumentStore
    collection_name: str


def docker_cli_available() -> bool:
    return shutil.which("docker") is not None


def docker_daemon_available() -> bool:
    if not docker_cli_available():
        return False
    completed = subprocess.run(
        ["docker", "info"],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    return completed.returncode == 0


def require_docker_for_harden_4f_proof() -> None:
    if docker_daemon_available():
        return
    pytest.skip("docker daemon unavailable for HARDEN-4F Mongo external proof")


def _with_bounded_mongo_timeout(uri: str) -> str:
    if "serverSelectionTimeoutMS=" in uri:
        return uri
    separator = "&" if "?" in uri else "?"
    return f"{uri}{separator}serverSelectionTimeoutMS={_MONGO_SELECTION_TIMEOUT_MS}"


def resolve_mongodb_uri(*, require_replica_set: bool = True) -> str:
    raw = os.environ.get("INTERGRAX_MONGODB_URI", "").strip()
    if not raw:
        raw = _DEFAULT_URI if require_replica_set else _DEFAULT_BOOTSTRAP_URI
    return _with_bounded_mongo_timeout(raw)


def resolve_mongodb_bootstrap_uri() -> str:
    return resolve_mongodb_uri(require_replica_set=False)


def proof_env(*, collection_name: str | None = None) -> dict[str, str]:
    env = os.environ.copy()
    env["INTERGRAX_MONGODB_URI"] = resolve_mongodb_uri()
    env["INTERGRAX_MONGODB_BOOTSTRAP_URI"] = resolve_mongodb_bootstrap_uri()
    env["INTERGRAX_MONGODB_DATABASE"] = _DEFAULT_DATABASE
    env["INTERGRAX_MONGODB_COLLECTION"] = collection_name or (f"{_COLLECTION_PREFIX}{uuid.uuid4().hex}")
    pythonpath = [
        str(_REPO_ROOT),
        str(_REPO_ROOT / "agents"),
        str(_REPO_ROOT / "applications"),
    ]
    if existing := env.get("PYTHONPATH", "").strip():
        pythonpath.append(existing)
    env["PYTHONPATH"] = os.pathsep.join(pythonpath)
    return env


def _run_compose(*args: str, timeout: float | None = 120) -> subprocess.CompletedProcess[str]:
    command = [
        "docker",
        "compose",
        "-p",
        _COMPOSE_PROJECT,
        "-f",
        str(_COMPOSE_FILE),
        *args,
    ]
    return subprocess.run(
        command,
        capture_output=True,
        text=True,
        check=False,
        timeout=timeout,
    )


def _resolve_mongo_container_id() -> str | None:
    global _stopped_container_id
    if _stopped_container_id:
        return _stopped_container_id
    compose_ps = _run_compose("ps", "-q", "mongodb", timeout=30)
    if compose_ps.returncode == 0 and compose_ps.stdout.strip():
        return compose_ps.stdout.strip().splitlines()[0]
    listed = subprocess.run(
        ["docker", "ps", "-a", "--filter", "publish=27017", "-q"],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    if listed.returncode == 0 and listed.stdout.strip():
        return listed.stdout.strip().splitlines()[0]
    by_name = subprocess.run(
        ["docker", "ps", "-a", "-q", "-f", "name=intergrax-mongodb"],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    if by_name.returncode == 0 and by_name.stdout.strip():
        return by_name.stdout.strip().splitlines()[0]
    return None


def _mongo_replica_set_unavailable_message() -> str | None:
    container_id = _resolve_mongo_container_id()
    if container_id is None:
        return "mongo container unavailable"
    completed = subprocess.run(
        [
            "docker",
            "exec",
            container_id,
            "mongosh",
            "--quiet",
            "--eval",
            "try { rs.status().ok } catch (e) { e.message }",
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    if completed.returncode != 0:
        return completed.stderr.strip() or "mongo shell unavailable"
    message = completed.stdout.strip()
    if message == "1" or message == "true":
        return None
    return message or "mongo replica set unavailable"


def _recreate_mongo_with_replica_set() -> None:
    container_id = _resolve_mongo_container_id()
    if container_id is not None:
        subprocess.run(
            ["docker", "rm", "-f", container_id],
            capture_output=True,
            text=True,
            check=False,
            timeout=60,
        )
    up = _run_compose("up", "-d", "--force-recreate", timeout=180)
    if up.returncode != 0:
        raise RuntimeError(
            f"failed to recreate HARDEN-4F Mongo replica-set stack:\nstdout={up.stdout}\nstderr={up.stderr}",
        )


def ensure_mongo_replica_set_initialized() -> None:
    unavailable = _mongo_replica_set_unavailable_message()
    if unavailable is not None and "not running with --replSet" in unavailable:
        _recreate_mongo_with_replica_set()
    container_id = _resolve_mongo_container_id()
    if container_id is None:
        return
    completed = subprocess.run(
        [
            "docker",
            "exec",
            container_id,
            "mongosh",
            "--quiet",
            "--eval",
            "try { rs.status().ok } catch (e) { rs.initiate({_id:'rs0', members:[{_id:0, host:'localhost:27017'}]}) }",
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    if completed.returncode != 0:
        raise RuntimeError(
            "failed to initialize Mongo replica set for HARDEN-4F:\n"
            f"stdout={completed.stdout}\nstderr={completed.stderr}",
        )
    deadline = time.monotonic() + _REACHABILITY_TIMEOUT_SECONDS
    while time.monotonic() < deadline:
        status = subprocess.run(
            [
                "docker",
                "exec",
                container_id,
                "mongosh",
                "--quiet",
                "--eval",
                "rs.status().members[0].stateStr",
            ],
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )
        if status.returncode == 0 and "PRIMARY" in status.stdout:
            return
        time.sleep(_REACHABILITY_POLL_SECONDS)
    raise AssertionError("Mongo replica set did not elect PRIMARY within timeout")


def ensure_mongo_running() -> None:
    global _stopped_container_id
    if probe_mongo_document_store():
        ensure_mongo_replica_set_initialized()
        _stopped_container_id = None
        return
    if _probe_mongo_container_reachable():
        ensure_mongo_replica_set_initialized()
        wait_until_mongo_reachable()
        _stopped_container_id = None
        return
    if _stopped_container_id is not None:
        start_mongo_container()
        return
    up = _run_compose("up", "-d", timeout=180)
    if up.returncode != 0:
        if "already in use" in (up.stderr or ""):
            container_id = _resolve_mongo_container_id()
            if container_id is not None:
                subprocess.run(
                    ["docker", "start", container_id],
                    capture_output=True,
                    text=True,
                    check=False,
                    timeout=60,
                )
            else:
                raise RuntimeError(
                    f"failed to start HARDEN-4F Mongo stack:\nstdout={up.stdout}\nstderr={up.stderr}",
                )
        else:
            raise RuntimeError(
                f"failed to start HARDEN-4F Mongo stack:\nstdout={up.stdout}\nstderr={up.stderr}",
            )
    wait_until_mongo_reachable()
    ensure_mongo_replica_set_initialized()
    wait_until_mongo_reachable()


def stop_mongo_container() -> None:
    global _stopped_container_id
    container_id = _resolve_mongo_container_id()
    if container_id is None:
        raise RuntimeError("HARDEN-4F could not resolve Mongo container id for stop")
    completed = subprocess.run(
        ["docker", "stop", container_id],
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    if completed.returncode != 0:
        raise RuntimeError(
            f"failed to stop Mongo container for HARDEN-4F:\nstdout={completed.stdout}\nstderr={completed.stderr}",
        )
    _stopped_container_id = container_id


def start_mongo_container() -> None:
    global _stopped_container_id
    container_id = _resolve_mongo_container_id()
    if container_id is None:
        raise RuntimeError("HARDEN-4F could not resolve Mongo container id for start")
    completed = subprocess.run(
        ["docker", "start", container_id],
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    if completed.returncode != 0:
        raise RuntimeError(
            f"failed to start Mongo container for HARDEN-4F:\nstdout={completed.stdout}\nstderr={completed.stderr}",
        )
    wait_until_mongo_reachable()
    ensure_mongo_replica_set_initialized()
    wait_until_mongo_reachable()
    _stopped_container_id = None


def _open_platform_document_store() -> ConditionalDocumentStore:
    bootstrap_application_integration_catalog()
    store = create_mongodb_document_store().as_document_store()
    return assert_conditional_document_store(store)


def _probe_mongo_container_reachable() -> bool:
    try:
        from pymongo import MongoClient
    except ImportError:
        return False
    try:
        client = MongoClient(resolve_mongodb_bootstrap_uri())
        client.admin.command("ping")
        client.close()
        return True
    except (ConnectionError, TimeoutError, OSError, PyMongoError):
        return False


def probe_mongo_document_store() -> bool:
    try:
        store = _open_platform_document_store()
    except (IntegrationConfigurationError, ConnectionError, TimeoutError, OSError):
        return False
    try:
        store.get(_PROBE_PARTITION, _PROBE_ROW_KEY)
        return True
    except (ConnectionError, TimeoutError, OSError, PyMongoError):
        return False
    finally:
        store.close()


def wait_until_mongo_reachable(*, timeout_seconds: float = _REACHABILITY_TIMEOUT_SECONDS) -> None:
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        if probe_mongo_document_store():
            return
        time.sleep(_REACHABILITY_POLL_SECONDS)
    raise AssertionError(f"MongoDB did not become reachable within {timeout_seconds}s")


def wait_until_mongo_unreachable(*, timeout_seconds: float = _REACHABILITY_TIMEOUT_SECONDS) -> None:
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        if not probe_mongo_document_store():
            return
        time.sleep(_REACHABILITY_POLL_SECONDS)
    raise AssertionError(f"MongoDB did not become unreachable within {timeout_seconds}s")


def create_proof_document_store() -> PartitionAtomicDocumentStore:
    bootstrap_application_integration_catalog()
    store = create_mongodb_document_store().as_document_store()
    return assert_partition_atomic_document_store(store)


@dataclass(frozen=True, slots=True)
class LocalOtlpReceiver:
    """Loopback OTLP/HTTP log receiver: the real transport exports to it over the wire."""

    endpoint: str
    bodies: list[bytes]


@contextmanager
def local_otlp_http_receiver() -> Iterator[LocalOtlpReceiver]:
    bodies: list[bytes] = []

    class _Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            bodies.append(self.rfile.read(int(self.headers.get("Content-Length", "0"))))
            self.send_response(200)
            self.send_header("Content-Length", "0")
            self.end_headers()

        def log_message(self, format: str, *args: object) -> None:
            return None

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield LocalOtlpReceiver(
            endpoint=f"http://127.0.0.1:{server.server_address[1]}/v1/logs",
            bodies=bodies,
        )
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=10)


@contextmanager
def harden_4f_mongo_product_host(
    *,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    document_store: PartitionAtomicDocumentStore,
    otlp_endpoint: str,
    inject_violation: bool = True,
) -> Iterator[Harden4FMongoHostComposition]:
    """Sanctioned STRICT GCA serving session whose platform DocumentStore is MongoDB.

    External work and collaborative work providers are the strict qualification fakes.
    """
    install_strict_serving_test_environment(monkeypatch, tmp_path, otlp_endpoint=otlp_endpoint)
    session = _open_with_activation(
        tmp_path,
        environment=_gca_environment(),
        platform_document_store=document_store,
    )
    try:
        settings = strict_serving_settings(
            tmp_path,
            execution_tenant_id=HARDEN_4F_TENANT,
            runtime_policy_bundle=_test_policy_bundle(),
        )
        app = create_governed_contractor_strict_production_asgi_app(
            session,
            settings=settings,
            host_runtime=_host_runtime_for_startup(settings, execution_tenant_id=HARDEN_4F_TENANT),
        )
        runtime = app.state.harness_runtime
        try:
            if inject_violation:
                attach_retry_violation_injector(runtime, tenant_id=HARDEN_4F_TENANT)
            with TestClient(app) as client:
                yield Harden4FMongoHostComposition(
                    app=app,
                    client=client,
                    runtime=runtime,
                    document_store=document_store,
                    collection_name=os.environ.get("INTERGRAX_MONGODB_COLLECTION", ""),
                )
        finally:
            runtime.close()
    finally:
        close_strict_serving_session(session)


def build_read_service(composition: Harden4FMongoHostComposition):
    deps = resolve_host_diagnostic_read_dependencies(composition.runtime)
    return build_diagnostic_read_service(deps)


def execute_mongo_host_run(
    composition: ProductHostExecutionComposition,
    *,
    tenant_id: str,
    message: str,
) -> dict[str, object]:
    response = composition.client.post(
        f"{_ROUTE_PREFIX}/run",
        json=run_request_json(tenant_id, message=message, idempotency_key=uuid.uuid4().hex),
        headers=strict_http_auth_headers(),
    )
    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload.get("state") == "completed", payload
    assert payload.get("run_id")
    return payload


def assert_mongo_host_runtime_event_truth(
    composition: ProductHostExecutionComposition,
    *,
    tenant_id: str,
    run_id: str,
    task_id: str,
) -> RuntimeEvent:
    store = composition.runtime.observability.runtime_event_store
    assert store is not None
    events = store.list_for_run(run_id, tenant_id=tenant_id)
    terminal = [event for event in events if event.event_type is RuntimeEventType.TASK_COMPLETED]
    assert terminal, "expected terminal TASK_COMPLETED RuntimeEvent"
    assert terminal[0].tenant_id == tenant_id
    assert terminal[0].task_id == task_id
    assert terminal[0].run_id == run_id
    return terminal[0]


@contextmanager
def mongo_outage_phase() -> Iterator[None]:
    """Stop Mongo for outage assertions; always restart Mongo before exiting."""
    stop_mongo_container()
    try:
        yield
    finally:
        start_mongo_container()


def read_problem_via_fresh_store_persistence(
    *,
    tenant_id: str,
    problem_id: str | ProblemId,
) -> Problem | None:
    """Provider-truth read through a new DocumentStore composition (not host cache)."""
    store = create_proof_document_store()
    try:
        persistence = document_store_problem_persistence_for_tests(store)
        return persistence.get(tenant_id=tenant_id, problem_id=problem_id)
    finally:
        store.close()


def _document_partition(tenant_id: str) -> str:
    return f"{_DOCUMENT_PARTITION_PREFIX}:{tenant_id}"


def purge_tenant_documents(store: ConditionalDocumentStore, tenant_id: str) -> None:
    partition_key = _document_partition(tenant_id)
    cursor: str | None = None
    while True:
        page = store.query(partition_key, limit=5000, cursor=cursor)
        for document in page.documents:
            store.delete(document.partition_key, document.row_key)
        if page.next_cursor is None:
            break
        cursor = page.next_cursor


def cleanup_proof_tenant(*, tenant_id: str) -> None:
    store = create_proof_document_store()
    try:
        purge_tenant_documents(store, tenant_id)
    finally:
        store.close()


def occurrence_run_ids(problem: Problem) -> set[str]:
    """Run ids of every occurrence, read from provider-truth occurrence history."""
    run_ids: set[str] = set()
    store = create_proof_document_store()
    try:
        occurrences = query_all_occurrences_for_problem(
            document_store_occurrence_persistence_for_tests(store),
            tenant_id=problem.tenant_id,
            problem_id=problem.problem_id,
        )
    finally:
        store.close()
    for occurrence in occurrences:
        execution = occurrence.subject_ref.execution()
        if execution is not None:
            run_ids.add(str(execution.run_id))
    return run_ids


def assert_host_uses_document_store_problem_persistence(
    composition: Harden4FMongoHostComposition,
) -> DocumentStoreProblemPersistence:
    deps = resolve_host_diagnostic_read_dependencies(composition.runtime)
    persistence = deps.problem_persistence
    if not isinstance(persistence, DocumentStoreProblemPersistence):
        raise AssertionError(
            "expected DocumentStoreProblemPersistence on host diagnostic read dependencies",
        )
    return persistence
