# © Artur Czarnecki. All rights reserved.

"""DIST-SCALE-X P2 physical qualification helpers (infra, metrics, manifests)."""

from __future__ import annotations

import os
import socket
import subprocess
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import pytest
from tests.qualification.dist_scale_x.evidence_manifest import (
    UNDETECTED_ENV_LABEL,
    DistScaleXEvidenceManifest,
    catalog_integrity_digest,
    write_manifest,
)
from tests.qualification.dist_scale_x.evidence_schema import (
    DistScaleXEvidenceRecord,
)

_REPO_ROOT = Path(__file__).resolve().parents[3]

P2_POSTGRES_DSN_ENV = "INTERGRAX_POSTGRESQL_DSN"
P2_RABBIT_HOST = "localhost"
P2_RABBIT_PORT = 5672
P2_RABBIT_USER = "intergrax"
P2_RABBIT_PASS = "intergrax"

_LOCK_ENV_BASE = (
    "local Windows; docker compose postgresql:16.6 + rabbitmq:3.13-management; "
    "DSN taken from the INTERGRAX_POSTGRESQL_DSN environment variable (never recorded)"
)
# A run on another environment (for example native PostgreSQL 17 without Docker) must say so in every record and
# manifest; the locked label alone would claim the Docker profile. Set to a short free text, no secrets.
P2_ACTUAL_ENV_LABEL_ENV = "DIST_SCALE_X_ACTUAL_ENV_LABEL"
_ACTUAL_ENV_LABEL = os.environ.get(P2_ACTUAL_ENV_LABEL_ENV, "").strip()
LOCK_ENV_DEFINITION = (
    f"{_LOCK_ENV_BASE}; ACTUAL RUN ENVIRONMENT (out of locked profile): {_ACTUAL_ENV_LABEL}"
    if _ACTUAL_ENV_LABEL
    else f"{_LOCK_ENV_BASE}; PostgreSQL server version {UNDETECTED_ENV_LABEL}; "
    f"ACTUAL RUN ENVIRONMENT NOT DECLARED (the harness does not detect it; "
    f"the locked profile is only claimed, not verified; set {P2_ACTUAL_ENV_LABEL_ENV} for any other environment)"
)
LOCK_TOPOLOGY_TEMPLATE = (
    "LKW-qual: DocumentStoreTaskWorker OS processes + PostgreSQL DocumentStore + RabbitMQ M; "
    "N={n_workers}; in_flight={in_flight}; duration_s={duration_s}"
)

POINT_DURATION_SECONDS = int(os.environ.get("DIST_SCALE_X_P2_POINT_DURATION_SECONDS", "180"))
WL2_WARMUP_SECONDS = int(os.environ.get("DIST_SCALE_X_P2_WL2_WARMUP_SECONDS", "60"))
OVERLOAD_STEP_SECONDS = int(os.environ.get("DIST_SCALE_X_P2_OVERLOAD_SECONDS", "60"))


def code_sha() -> str:
    out = subprocess.check_output(
        ["git", "rev-parse", "HEAD"],
        cwd=_REPO_ROOT,
        text=True,
    )
    return out.strip()


def resolve_pg_dsn() -> str:
    """The DSN from the environment, or an empty string: there is no default and no invented credential."""
    return os.environ.get(P2_POSTGRES_DSN_ENV, "").strip()


def detect_pg_server_version(dsn: str | None = None) -> str | None:
    """The server version the DSN really reaches (``SHOW server_version``), or None when it cannot be read."""
    dsn = dsn or resolve_pg_dsn()
    if not dsn:
        return None
    try:
        import psycopg

        with psycopg.connect(dsn, connect_timeout=3) as conn:
            row = conn.execute("SHOW server_version").fetchone()
        return str(row[0]).strip() if row and row[0] else None
    except Exception:
        return None


def detect_rabbitmq_server_version() -> str | None:
    """The version the broker reports in the AMQP server properties, or None when it cannot be read.

    Only the ``version`` property is returned: the others (cluster name) carry host names.
    """
    if not rabbit_port_open():
        return None
    try:
        import pika  # type: ignore[import-untyped]

        params = pika.ConnectionParameters(
            host=P2_RABBIT_HOST,
            port=P2_RABBIT_PORT,
            credentials=pika.PlainCredentials(P2_RABBIT_USER, P2_RABBIT_PASS),
            socket_timeout=3.0,
        )
        connection = pika.BlockingConnection(params)
        try:
            # BlockingConnection does not re-export the properties of the underlying connection.
            version = connection._impl.server_properties.get("version")
        finally:
            connection.close()
        if isinstance(version, bytes):
            version = version.decode("utf-8", "replace")
        return str(version).strip() or None if version else None
    except Exception:
        return None


#: Code and test roots whose tracked changes make the tree under test differ from its commit.
TREE_UNDER_TEST_ROOTS = ("intergrax", "agents", "applications", "testing_support", "tests", "conftest.py")


def detect_tree_changes(repo_root: Path | None = None) -> tuple[str, ...] | None:
    """Tracked changes (staged or not) under the code and test roots; None when git cannot say."""
    try:
        out = subprocess.check_output(
            ["git", "status", "--porcelain", "--untracked-files=no", "--", *TREE_UNDER_TEST_ROOTS],
            cwd=repo_root or _REPO_ROOT,
            text=True,
            stderr=subprocess.DEVNULL,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return tuple(line for line in out.splitlines() if line.strip())


def pg_port_open(dsn: str | None = None) -> bool:
    """PostgreSQL readiness — protocol handshake (TCP-only check is insufficient on Docker Desktop)."""
    dsn = dsn or resolve_pg_dsn()
    if not dsn:
        return False
    try:
        import psycopg

        with psycopg.connect(dsn, connect_timeout=3) as conn:
            conn.execute("SELECT 1")
        return True
    except Exception:
        return False


def rabbit_port_open() -> bool:
    try:
        with socket.create_connection((P2_RABBIT_HOST, P2_RABBIT_PORT), timeout=2.0):
            return True
    except OSError:
        return False


def rabbit_broker_ready() -> bool:
    if not rabbit_port_open():
        return False
    try:
        import pika  # type: ignore[import-untyped]
    except ImportError:
        return rabbit_port_open()
    try:
        params = pika.ConnectionParameters(
            host=P2_RABBIT_HOST,
            port=P2_RABBIT_PORT,
            credentials=pika.PlainCredentials(P2_RABBIT_USER, P2_RABBIT_PASS),
            socket_timeout=3.0,
        )
        conn = pika.BlockingConnection(params)
        conn.close()
        return True
    except Exception:
        return False


def require_p2_infra() -> None:
    if not pg_port_open():
        pytest.skip("PostgreSQL not reachable for DIST-SCALE-X P2 qual")
    if not rabbit_broker_ready():
        pytest.skip("RabbitMQ broker not ready for DIST-SCALE-X P2 qual")


@dataclass(slots=True)
class LatencySample:
    latency_ms: float


def percentile_ms(samples: list[float], pct: float) -> float | None:
    if not samples:
        return None
    ordered = sorted(samples)
    idx = int(round((pct / 100.0) * (len(ordered) - 1)))
    return ordered[min(idx, len(ordered) - 1)]


def run_timed_submissions(
    *,
    duration_s: float,
    submit: Callable[[], None],
    max_in_flight: int,
    in_flight: list[float],
) -> tuple[int, list[float]]:
    deadline = time.monotonic() + duration_s
    submitted = 0
    latencies: list[float] = []
    while time.monotonic() < deadline:
        while len(in_flight) >= max_in_flight:
            time.sleep(0.01)
        start = time.monotonic()
        submit()
        submitted += 1
        in_flight.append(start)
        while in_flight and time.monotonic() - in_flight[0] > 0.05:
            latencies.append((time.monotonic() - in_flight.pop(0)) * 1000.0)
    while in_flight:
        latencies.append((time.monotonic() - in_flight.pop(0)) * 1000.0)
    return submitted, latencies


def write_p2_manifest(
    *,
    run_id: str,
    records: tuple[DistScaleXEvidenceRecord, ...],
    topology_description: str,
) -> Path:
    manifest = DistScaleXEvidenceManifest(
        schema_version=1,
        run_id=run_id,
        code_sha=code_sha(),
        catalog_integrity_sha256=catalog_integrity_digest(),
        environment_definition=LOCK_ENV_DEFINITION,
        topology_description=topology_description,
        qualification_phase="P2",
        records=records,
    )
    return write_manifest(_REPO_ROOT, manifest)


def new_run_id(prefix: str) -> str:
    return f"{prefix}-{uuid.uuid4().hex[:12]}"
