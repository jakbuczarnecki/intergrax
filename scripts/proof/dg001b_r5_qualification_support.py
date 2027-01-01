# © Artur Czarnecki. All rights reserved.
# ruff: noqa: E402

"""Shared helpers for DG-001B R5 real bootstrap-failure qualification."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_BOOTSTRAP_ROOT = Path(__file__).resolve().parents[2]
_APPLICATIONS_BOOTSTRAP_ROOT = _REPO_BOOTSTRAP_ROOT / "applications"
for _bootstrap_entry in (str(_APPLICATIONS_BOOTSTRAP_ROOT), str(_REPO_BOOTSTRAP_ROOT)):
    if _bootstrap_entry not in sys.path:
        sys.path.insert(0, _bootstrap_entry)

import base64
import http.client
import json
import re
import subprocess
import sys
import time
import urllib.parse
import urllib.request
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path

from intergrax.applications._shared.diagnostic_read_wiring import (
    build_diagnostic_read_service,
    resolve_host_diagnostic_read_dependencies,
)
from intergrax.applications._shared.harness_host_runtime import build_harness_host_runtime
from intergrax.core.security.secret_safety import SecretSafeValidationPolicy, is_secret_like_key
from intergrax.hosting import BOOTSTRAP_UNHANDLED_EXCEPTION_REASON_CODE
from intergrax.runtime.diagnostics.diagnostic_read_models import (
    DiagnosticProblemDetail,
    DiagnosticProblemOccurrenceView,
)
from intergrax.runtime.diagnostics.diagnostic_read_service import DiagnosticReadService
from intergrax.runtime.diagnostics.diagnostic_subject import DiagnosticSubjectKind
from intergrax.runtime.diagnostics.problem_grouping import DeterministicSignalFindingSignature
from intergrax.runtime.diagnostics.problem_lifecycle import ProblemOccurrence
from intergrax.runtime.diagnostics.problem_occurrence_id import problem_occurrence_id_for
from intergrax.runtime.nexus.artifacts.spill import SCRUBBED_PLACEHOLDER, scrub_credential_literals
from scripts.proof.dg001b_r5_qualification_contracts import (
    InjectedWorkerConstructionFailure,
    qualification_secret_sentinel,
)
from scripts.proof.intergrax_proof_reachability import (
    http_reachable,
    redis_reachable,
    tcp_reachable,
    without_credentials,
)

from local_workspace_application.host.background_worker_main import (
    activate_local_workspace_reference_production_authority,
)
from local_workspace_application.host.environment_profile import (
    build_local_workspace_environment_profile,
)
from local_workspace_application.host.settings import LocalWorkspaceBackendSettings
from local_workspace_application.manifest import LOCAL_WORKSPACE_APPLICATION_MANIFEST
from local_workspace_application.workspaces.document_store_factory import (
    resolve_lkw_runtime_document_store,
)

_REPO_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_MONGODB_HOST_PORT = "27018"
_DEFAULT_ELASTICSEARCH_URL = "http://127.0.0.1:9200"
_DEFAULT_ELASTICSEARCH_INDEX = "intergrax-lkw-observability"
_DEFAULT_REDIS_URL = "redis://127.0.0.1:6379/0"
_DEFAULT_QDRANT_URL = "http://127.0.0.1:6333"
_MONGO_REPLICA_SET_COMPOSE = _REPO_ROOT / "infra" / "docker" / "mongodb" / "docker-compose.yml"
_MONGO_REPLICA_SET_PROJECT = "dg001b-r5-mongo-replica"
_MONGO_REPLICA_SET_URI = "mongodb://127.0.0.1:27017/?replicaSet=rs0&directConnection=true"
_SECRET_SENTINEL = qualification_secret_sentinel()
_WORKER_CHILD_SCRIPT = _REPO_ROOT / "scripts" / "proof" / "dg001b_r5_worker_child.py"
_SECRET_ENVIRONMENT_KEYS = SecretSafeValidationPolicy(
    forbidden_key_fragments=frozenset(
        {"secret", "password", "passwd", "api_key", "apikey", "_key", "token", "credential", "connection_string"}
    ),
)
_URL_IN_TEXT = re.compile(r"[A-Za-z][A-Za-z0-9+.-]*://[^\s\"'<>]+")


class QualificationGate(StrEnum):
    E0_ENVIRONMENT = "E0"
    E1_WORKER_PROCESS = "E1"
    E2_BOOTSTRAP_IDENTITY = "E2"
    E3_B6_FAILURE = "E3"
    E4_FAILURE_EVENT = "E4"
    E5_OBSERVABILITY_EXPORT = "E5"
    E6_DIAGNOSTIC_PROJECTION = "E6"
    E7_DURABLE_PERSISTENCE = "E7"
    E8_OPERATOR_READ = "E8"
    E9_FAILURE_SAFETY = "E9"


@dataclass(frozen=True, slots=True)
class PrerequisiteStatus:
    mongodb_reachable: bool
    elasticsearch_reachable: bool
    redis_reachable: bool
    qdrant_reachable: bool
    mongodb_uri_class: str
    mongodb_database: str
    mongodb_collection_authority: str
    observability_backend: str
    observability_index: str

    @property
    def environment_ready(self) -> bool:
        return (
            self.mongodb_reachable and self.elasticsearch_reachable and self.redis_reachable and self.qdrant_reachable
        )


@dataclass(frozen=True, slots=True)
class WorkerProcessEvidence:
    pid: int | None
    exit_code: int
    stdout: str
    stderr: str
    started_at: datetime
    finished_at: datetime


@dataclass(frozen=True, slots=True)
class ObservabilityExportEvidence:
    event_id: str
    application_id: str
    instance_id: str
    lifecycle_state: str
    event_type: str
    occurred_at: str
    qualification_marker: str
    backend_id: str
    index: str


@dataclass(frozen=True, slots=True)
class DiagnosticReadEvidence:
    application_id: str
    instance_id: str
    tenant_id: str
    problem_id: str
    occurrence_id: str
    subject_kind: DiagnosticSubjectKind
    phase: str
    reason_code: str
    exception_type: str
    task_id: str
    run_id: str
    attempt_id: str
    execution_id: str


@dataclass(frozen=True, slots=True)
class QualificationAttemptResult:
    attempt_id: str
    marker: str
    prerequisites: PrerequisiteStatus
    worker: WorkerProcessEvidence | None
    observability: ObservabilityExportEvidence | None
    diagnostic_read: DiagnosticReadEvidence | None
    gate_results: dict[QualificationGate, bool]
    blocked_reason: str | None = None


def repository_root() -> Path:
    return _REPO_ROOT


def ensure_mongodb_replica_set_for_qualification() -> str:
    """Ensure a local Mongo replica-set stack exists for durable Problem persistence."""
    if _mongo_replica_set_ready():
        return _MONGO_REPLICA_SET_URI
    if not _MONGO_REPLICA_SET_COMPOSE.is_file():
        raise RuntimeError("mongo_replica_set_compose_missing")
    up = subprocess.run(
        [
            "docker",
            "compose",
            "-p",
            _MONGO_REPLICA_SET_PROJECT,
            "-f",
            str(_MONGO_REPLICA_SET_COMPOSE),
            "up",
            "-d",
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=180,
    )
    if up.returncode != 0:
        raise RuntimeError("mongo_replica_set_stack_start_failed")
    container_id = _resolve_replica_set_container_id()
    if container_id is None:
        raise RuntimeError("mongo_replica_set_container_missing")
    init = subprocess.run(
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
    if init.returncode != 0:
        raise RuntimeError("mongo_replica_set_init_failed")
    deadline = time.monotonic() + 30.0
    while time.monotonic() < deadline:
        if _mongo_replica_set_ready():
            return _MONGO_REPLICA_SET_URI
        time.sleep(0.5)
    raise RuntimeError("mongo_replica_set_not_ready")


def _resolve_replica_set_container_id() -> str | None:
    completed = subprocess.run(
        ["docker", "ps", "-q", "-f", "name=intergrax-mongodb"],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    if completed.returncode == 0 and completed.stdout.strip():
        return completed.stdout.strip().splitlines()[0]
    return None


def _mongo_replica_set_ready() -> bool:
    if not tcp_reachable("127.0.0.1", 27017):
        return False
    container_id = _resolve_replica_set_container_id()
    if container_id is None:
        return False
    completed = subprocess.run(
        [
            "docker",
            "exec",
            container_id,
            "mongosh",
            "--quiet",
            "--eval",
            "try { rs.status().ok } catch (e) { 0 }",
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    if completed.returncode != 0:
        return False
    return completed.stdout.strip() in {"1", "true"}


def qualification_mongodb_database() -> str:
    return "intergrax_dg001b_r5"


def qualification_mongodb_collection() -> str:
    return f"dg001b_r5_{uuid.uuid4().hex[:12]}"


def default_mongodb_uri() -> str:
    username = "intergrax"
    password = "intergrax-local-dev-only"
    database = "intergrax_proofs"
    host_port = _DEFAULT_MONGODB_HOST_PORT
    return f"mongodb://{username}:{password}@127.0.0.1:{host_port}/{database}?authSource=admin"


def qualification_qdrant_url(environment: Mapping[str, str]) -> str:
    """Return the Qdrant endpoint the hosted child uses, so that preflight probes the same one."""
    return environment.get("INTERGRAX_QDRANT_URL", "").strip() or _DEFAULT_QDRANT_URL


def evaluate_prerequisites(
    *,
    mongodb_uri: str,
    mongodb_database: str,
    mongodb_collection: str,
    elasticsearch_url: str,
    redis_url: str,
    qdrant_url: str,
) -> PrerequisiteStatus:
    mongo_host = "127.0.0.1"
    mongo_port = 27018
    if "127.0.0.1:27017" in mongodb_uri or "localhost:27017" in mongodb_uri:
        mongo_port = 27017

    return PrerequisiteStatus(
        mongodb_reachable=tcp_reachable(mongo_host, mongo_port),
        elasticsearch_reachable=http_reachable(f"{elasticsearch_url.rstrip('/')}/"),
        redis_reachable=redis_reachable(redis_url),
        qdrant_reachable=http_reachable(f"{qdrant_url.rstrip('/')}/"),
        mongodb_uri_class="mongodb+srv_or_standard_local",
        mongodb_database=mongodb_database,
        mongodb_collection_authority=mongodb_collection,
        observability_backend="elasticsearch",
        observability_index=_DEFAULT_ELASTICSEARCH_INDEX,
    )


def build_qualification_environment(
    *,
    marker: str,
    attempt_data_home: Path,
    base_environment: Mapping[str, str] | None = None,
) -> dict[str, str]:
    merged: dict[str, str] = {}
    if base_environment is not None:
        merged.update(base_environment)

    mongo_uri = merged.get("INTERGRAX_MONGODB_URI", "").strip() or default_mongodb_uri()
    mongo_database = merged.get("INTERGRAX_MONGODB_DATABASE", "").strip() or "intergrax_proofs"
    mongo_collection = merged.get("LKW_MANAGED_WORKSPACE_COLLECTION", "").strip() or "lkw_managed_workspaces"
    redis_url = merged.get("INTERGRAX_REDIS_URL", "").strip() or _DEFAULT_REDIS_URL
    elasticsearch_url = (
        merged.get("LOCAL_WORKSPACE_OBSERVABILITY_ELASTICSEARCH_URL", "").strip() or _DEFAULT_ELASTICSEARCH_URL
    )
    elasticsearch_index = (
        merged.get("LOCAL_WORKSPACE_OBSERVABILITY_ELASTICSEARCH_INDEX", "").strip() or _DEFAULT_ELASTICSEARCH_INDEX
    )

    qualification_env = dict(merged)
    qualification_env.update(
        {
            "INTERGRAX_HARNESS_API_KEY": merged.get(
                "INTERGRAX_HARNESS_API_KEY",
                "dg001b-r5-qualification-harness-key",
            ),
            "INTERGRAX_DIAGNOSTIC_PROBLEM_LIST_CURSOR_SECRET": merged.get(
                "INTERGRAX_DIAGNOSTIC_PROBLEM_LIST_CURSOR_SECRET",
                "dg001b-r5-qualification-cursor-secret-32b-min",
            ),
            "LOCAL_WORKSPACE_ENABLE_MESSAGE_BUS": "true",
            "LOCAL_WORKSPACE_ENABLE_KAFKA_MESSAGE_BUS": "true",
            "LOCAL_WORKSPACE_ENABLE_REDIS": "true",
            "INTERGRAX_REDIS_URL": redis_url,
            "INTERGRAX_MONGODB_URI": mongo_uri,
            "INTERGRAX_MONGODB_DATABASE": mongo_database,
            "INTERGRAX_MONGODB_COLLECTION": mongo_collection,
            "LOCAL_WORKSPACE_DOCUMENT_STORE_BACKEND": "mongodb",
            "LKW_MANAGED_WORKSPACE_COLLECTION": mongo_collection,
            "DATA_HOME": attempt_data_home.as_posix(),
            "LOCAL_WORKSPACE_OBSERVABILITY_EXPORT_ENABLED": "true",
            "LOCAL_WORKSPACE_OBSERVABILITY_EXPORT_BACKEND": "elasticsearch",
            "LOCAL_WORKSPACE_OBSERVABILITY_ELASTICSEARCH_URL": elasticsearch_url,
            "LOCAL_WORKSPACE_OBSERVABILITY_ELASTICSEARCH_INDEX": elasticsearch_index,
            "LOCAL_WORKSPACE_OBSERVABILITY_ENVIRONMENT": marker,
            "LOCAL_WORKSPACE_OBSERVABILITY_SERVICE_NAME": "intergrax-lkw",
            # The strict host refuses a vector store that is not STABLE, so the in-memory one cannot be used.
            "LOCAL_WORKSPACE_VECTOR_STORE": "qdrant",
            "INTERGRAX_QDRANT_URL": qualification_qdrant_url(merged),
            "INTERGRAX_KAFKA_BOOTSTRAP_SERVERS": merged.get(
                "INTERGRAX_KAFKA_BOOTSTRAP_SERVERS",
                "127.0.0.1:9094",
            ),
            "INTERGRAX_KAFKA_TOPIC": merged.get("INTERGRAX_KAFKA_TOPIC", "intergrax.tasks"),
            "INTERGRAX_KAFKA_EVENTS_TOPIC": merged.get(
                "INTERGRAX_KAFKA_EVENTS_TOPIC",
                "intergrax.task-events",
            ),
            "INTERGRAX_KAFKA_STATUS_TOPIC": merged.get(
                "INTERGRAX_KAFKA_STATUS_TOPIC",
                "intergrax.task-status",
            ),
            "INTERGRAX_KAFKA_RESULTS_TOPIC": merged.get(
                "INTERGRAX_KAFKA_RESULTS_TOPIC",
                "intergrax.task-results",
            ),
            "INTERGRAX_KAFKA_CONSUMER_GROUP": merged.get(
                "INTERGRAX_KAFKA_CONSUMER_GROUP",
                "dg001b-r5-qualification",
            ),
        }
    )
    existing_pythonpath = merged.get("PYTHONPATH", "").strip()
    computed_pythonpath = _application_pythonpath()
    if existing_pythonpath:
        qualification_env["PYTHONPATH"] = os_pathsep_join(
            [computed_pythonpath, existing_pythonpath],
        )
    else:
        qualification_env["PYTHONPATH"] = computed_pythonpath
    return qualification_env


def _application_pythonpath() -> str:
    applications_root = _REPO_ROOT / "applications"
    existing_pythonpath = os_environ_get("PYTHONPATH") or ""
    separator = ";" if sys.platform.startswith("win") else ":"
    entries = [str(applications_root)]
    for entry in existing_pythonpath.split(separator):
        stripped = entry.strip()
        if stripped and stripped not in entries:
            entries.append(stripped)
    return separator.join(entries)


def os_path_entries() -> list[str]:
    return [entry for entry in sys.path if entry]


def os_pathsep_join(entries: Sequence[str]) -> str:
    return ";".join(entries) if sys.platform.startswith("win") else ":".join(entries)


def _url_without_credentials(match: re.Match[str]) -> str:
    try:
        return without_credentials(match.group(0))
    except ValueError:  # malformed: drop the whole text rather than guess where the password ends
        return SCRUBBED_PLACEHOLDER


def redact_child_output(text: str, environment: Mapping[str, str]) -> str:
    """Return child process output that is safe to store: no environment secrets and no URL userinfo."""
    secrets: set[str] = set()
    for key, value in environment.items():
        if is_secret_like_key(key, policy=_SECRET_ENVIRONMENT_KEYS):
            secrets.add(value)
        try:
            password = urllib.parse.urlsplit(value).password
        except ValueError:
            continue
        if password:
            secrets.update((password, urllib.parse.unquote(password)))
    redacted = _URL_IN_TEXT.sub(_url_without_credentials, text)
    # Longest first, so a secret that contains another one is replaced whole. Very short values are
    # flags or counters, not secrets, and replacing them would destroy the evidence text.
    for secret in sorted(secrets, key=len, reverse=True):
        if len(secret) >= 4:
            redacted = redacted.replace(secret, SCRUBBED_PLACEHOLDER)
    return scrub_credential_literals(redacted.encode("utf-8")).decode("utf-8")


def _basic_authorization(url: str) -> str | None:
    parts = urllib.parse.urlsplit(url)
    if parts.username is None and parts.password is None:
        return None
    userinfo = f"{urllib.parse.unquote(parts.username or '')}:{urllib.parse.unquote(parts.password or '')}"
    return "Basic " + base64.b64encode(userinfo.encode("utf-8")).decode("ascii")


def spawn_worker_child(
    environment: Mapping[str, str],
    *,
    subprocess_runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> WorkerProcessEvidence:
    started_at = datetime.now(UTC)
    completed = subprocess_runner(
        [
            sys.executable,
            str(_WORKER_CHILD_SCRIPT),
        ],
        cwd=str(_REPO_ROOT),
        env=dict(environment),
        capture_output=True,
        text=True,
        check=False,
    )
    finished_at = datetime.now(UTC)
    return WorkerProcessEvidence(
        pid=None,
        exit_code=int(completed.returncode),
        stdout=completed.stdout,
        stderr=completed.stderr,
        started_at=started_at,
        finished_at=finished_at,
    )


def build_canonical_diagnostic_read_service(
    environment: Mapping[str, str],
) -> tuple[DiagnosticReadService, str]:
    previous: dict[str, str | None] = {}
    for key, value in environment.items():
        previous[key] = os_environ_get(key)
        os_environ_set(key, value)
    try:
        settings = LocalWorkspaceBackendSettings.from_env()
        environment_profile = build_local_workspace_environment_profile(settings)
        _, registry_projection = activate_local_workspace_reference_production_authority(
            settings,
            environment_profile=environment_profile,
        )
        document_store = resolve_lkw_runtime_document_store(settings)
        runtime = build_harness_host_runtime(
            LOCAL_WORKSPACE_APPLICATION_MANIFEST,
            LOCAL_WORKSPACE_APPLICATION_MANIFEST.resolved_environment(),
            settings=settings,
            idempotency_db_path=Path(settings.idempotency_db_path),
            runtime_events_db_path=Path(settings.sqlite_data_dir) / "runtime_events.db",
            document_store=document_store,
            registry_projection=registry_projection,
        )
        read_service = build_diagnostic_read_service(
            resolve_host_diagnostic_read_dependencies(runtime),
        )
        return read_service, environment_profile.profile_id
    finally:
        for key, old_value in previous.items():
            if old_value is None:
                os_environ_pop(key)
            else:
                os_environ_set(key, old_value)


def os_environ_get(key: str) -> str | None:
    import os

    return os.environ.get(key)


def os_environ_set(key: str, value: str) -> None:
    import os

    os.environ[key] = value


def os_environ_pop(key: str) -> None:
    import os

    os.environ.pop(key, None)


def _signal_signature_fields(
    detail: DiagnosticProblemDetail,
) -> tuple[str, str, str] | None:
    signature = detail.grouping_provenance.deterministic_signature
    if signature is None:
        return None
    for finding in signature.findings:
        if type(finding) is not DeterministicSignalFindingSignature:
            continue
        return finding.source_component, finding.error_code or "", finding.exception_type or ""
    return None


def read_diagnostic_evidence(
    environment: Mapping[str, str],
    *,
    marker: str,
    not_before: datetime | None = None,
) -> DiagnosticReadEvidence | None:
    read_service, tenant_id = build_canonical_diagnostic_read_service(environment)
    listed = read_service.list_problems(tenant_id=tenant_id)

    candidates: list[tuple[datetime, DiagnosticReadEvidence]] = []
    for summary in listed.problems:
        detail = read_service.get_problem(tenant_id=tenant_id, problem_id=summary.problem_id)
        if detail is None:
            continue
        signature_fields = _signal_signature_fields(detail)
        if signature_fields is None:
            continue
        phase, reason_code, exception_type = signature_fields
        if phase != "worker_construction":
            continue
        if reason_code != BOOTSTRAP_UNHANDLED_EXCEPTION_REASON_CODE:
            continue
        if exception_type != InjectedWorkerConstructionFailure.__name__:
            continue
        for occurrence_view in detail.occurrences:
            if not_before is not None and occurrence_view.observed_at < not_before:
                continue
            application_subject = occurrence_view.subject_ref.application_instance()
            if application_subject is None:
                continue
            if application_subject.application_id != LOCAL_WORKSPACE_APPLICATION_MANIFEST.app_id:
                continue
            occurrence = _occurrence_from_view(occurrence_view)
            occurrence_id = str(problem_occurrence_id_for(occurrence))
            serialized = json.dumps(
                {
                    "problem_id": str(summary.problem_id),
                    "occurrence_id": occurrence_id,
                    "marker": marker,
                },
            )
            if _SECRET_SENTINEL in serialized:
                continue
            evidence = DiagnosticReadEvidence(
                application_id=application_subject.application_id,
                instance_id=application_subject.instance_id,
                tenant_id=tenant_id,
                problem_id=str(summary.problem_id),
                occurrence_id=occurrence_id,
                subject_kind=occurrence_view.subject_ref.kind,
                phase=phase,
                reason_code=reason_code,
                exception_type=exception_type,
                task_id="",
                run_id="",
                attempt_id="",
                execution_id="",
            )
            candidates.append((occurrence_view.observed_at, evidence))

    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0], reverse=True)
    return candidates[0][1]


def _occurrence_from_view(occurrence_view: DiagnosticProblemOccurrenceView) -> ProblemOccurrence:
    return ProblemOccurrence(
        subject_ref=occurrence_view.subject_ref,
        observed_at=occurrence_view.observed_at,
        strategy_id=occurrence_view.strategy_id,
        strategy_version=occurrence_view.strategy_version,
        method=occurrence_view.method,
    )


def query_observability_export_by_instance(
    *,
    elasticsearch_url: str,
    index: str,
    instance_id: str,
    marker: str,
) -> ObservabilityExportEvidence | None:
    query = {
        "size": 5,
        "sort": [{"@timestamp": {"order": "desc", "unmapped_type": "date"}}],
        "query": {
            "bool": {
                "must": [
                    {
                        "bool": {
                            "should": [
                                {"term": {"hosting.instance_id.keyword": instance_id}},
                                {"term": {"hosting.instance_id": instance_id}},
                                {"term": {"intergrax.instance_id.keyword": instance_id}},
                                {"term": {"intergrax.instance_id": instance_id}},
                            ],
                            "minimum_should_match": 1,
                        },
                    },
                    {
                        "bool": {
                            "should": [
                                {
                                    "term": {
                                        "intergrax.event_type.keyword": "hosting.application.failed",
                                    },
                                },
                                {"term": {"intergrax.event_type": "hosting.application.failed"}},
                            ],
                            "minimum_should_match": 1,
                        },
                    },
                ],
            },
        },
    }
    return _query_observability(query, elasticsearch_url=elasticsearch_url, index=index, marker=marker)


def query_observability_export(
    *,
    elasticsearch_url: str,
    index: str,
    event_id: str,
    marker: str,
) -> ObservabilityExportEvidence | None:
    query = {
        "size": 5,
        "sort": [{"@timestamp": {"order": "desc", "unmapped_type": "date"}}],
        "query": {
            "bool": {
                "should": [
                    {"term": {"intergrax.event_id.keyword": event_id}},
                    {"term": {"intergrax.event_id": event_id}},
                ],
                "minimum_should_match": 1,
            },
        },
    }
    return _query_observability(query, elasticsearch_url=elasticsearch_url, index=index, marker=marker)


def _query_observability(
    query: dict[str, object],
    *,
    elasticsearch_url: str,
    index: str,
    marker: str,
) -> ObservabilityExportEvidence | None:
    # No failure propagates: the URL may hold a password that a traceback would print.
    try:
        request = urllib.request.Request(
            without_credentials(f"{elasticsearch_url.rstrip('/')}/{index}/_search"),
            data=json.dumps(query).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        authorization = _basic_authorization(elasticsearch_url)
        if authorization is not None:
            # Unredirected: a redirect target never receives the credentials of this server.
            request.add_unredirected_header("Authorization", authorization)
        with urllib.request.urlopen(request, timeout=10.0) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except (OSError, http.client.HTTPException, ValueError):
        return None

    hits = payload.get("hits", {}).get("hits", [])
    if not isinstance(hits, list) or not hits:
        return None
    first = hits[0]
    if not isinstance(first, dict):
        return None
    source = first.get("_source", {})
    if not isinstance(source, dict):
        source = {}
    intergrax = source.get("intergrax", {})
    if not isinstance(intergrax, dict):
        intergrax = {}

    resolved_event_id = str(intergrax.get("event_id", "") or source.get("intergrax.event_id", ""))
    application_id = str(
        source.get("hosting.application_id", "")
        or intergrax.get("application_id", "")
        or source.get("intergrax.application_id", ""),
    )
    instance_id = str(
        source.get("hosting.instance_id", "")
        or intergrax.get("instance_id", "")
        or source.get("intergrax.instance_id", ""),
    )
    lifecycle_state = str(
        source.get("hosting.lifecycle_state", "")
        or intergrax.get("lifecycle_state", "")
        or source.get("intergrax.lifecycle_state", ""),
    )
    event_type = str(intergrax.get("event_type", "") or source.get("intergrax.event_type", ""))
    occurred_at = str(
        source.get("hosting.occurred_at", "") or intergrax.get("occurred_at", "") or source.get("@timestamp", ""),
    )
    if not resolved_event_id:
        return None
    serialized = json.dumps(source)
    if _SECRET_SENTINEL in serialized:
        return None
    return ObservabilityExportEvidence(
        event_id=resolved_event_id,
        application_id=application_id,
        instance_id=instance_id,
        lifecycle_state=lifecycle_state,
        event_type=event_type,
        occurred_at=occurred_at,
        qualification_marker=marker,
        backend_id="elasticsearch",
        index=index,
    )


def extract_event_id_from_worker_output(worker: WorkerProcessEvidence) -> str | None:
    combined = f"{worker.stdout}\n{worker.stderr}"
    for line in combined.splitlines():
        if "event_id=" not in line:
            continue
        _, tail = line.split("event_id=", 1)
        candidate = tail.strip().split()[0].strip(",")
        if candidate.startswith("evt-"):
            return candidate
    return None
