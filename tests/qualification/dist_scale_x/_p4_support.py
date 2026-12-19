# © Artur Czarnecki. All rights reserved.

"""DIST-SCALE-X P4 physical qualification helpers."""

from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path

from tests.qualification.dist_scale_x._p2_support import pg_port_open, resolve_pg_dsn
from tests.qualification.dist_scale_x._p3_support import (
    code_sha,
    new_run_id,
    write_p3_manifest,
)

P4_ENVELOPE_RECORD_ID = "DIST-SCALE-X-ENVELOPE-P4-v1"
P4_ENV_DEFINITION = f"PostgreSQL M; 90/10 write/read; ENVELOPE_ONLY; NOT_LOCKED; envelope {P4_ENVELOPE_RECORD_ID}"

WL5_WARMUP_SECONDS = int(os.environ.get("DIST_SCALE_X_P4_WL5_WARMUP_SECONDS", "60"))
WL5_MEASURE_SECONDS = int(os.environ.get("DIST_SCALE_X_P4_WL5_MEASURE_SECONDS", "120"))
WL5_WRITERS = int(os.environ.get("DIST_SCALE_X_P4_WL5_WRITERS", "2"))
WL5_WRITE_RATE_CAP = float(os.environ.get("DIST_SCALE_X_P4_WL5_WRITE_RATE_CAP", "40"))
WL5_PAYLOAD_BYTES = int(os.environ.get("DIST_SCALE_X_P4_WL5_PAYLOAD_BYTES", "1024"))
P4_FAULT_WINDOW_SECONDS = int(os.environ.get("DIST_SCALE_X_P4_FAULT_WINDOW_SECONDS", "30"))
P4_PG_CONTAINER = os.environ.get("DIST_SCALE_X_P4_PG_CONTAINER", "intergrax-postgresql")
P4_QUAL_DECISION_ID = "decision_0123456789abcdef0123456789abcdef"


def require_p4_pg_infra() -> None:
    if not pg_port_open():
        import pytest

        pytest.fail("QUALIFICATION BLOCKED: PostgreSQL handshake failed for DIST-SCALE-X P4")


def require_p4_docker_infra() -> None:
    import pytest

    try:
        subprocess.run(
            ["docker", "info"],
            check=True,
            capture_output=True,
            timeout=15,
        )
    except (subprocess.CalledProcessError, FileNotFoundError, subprocess.TimeoutExpired) as exc:
        pytest.fail(f"QUALIFICATION BLOCKED: Docker required for F-STORAGE ({exc})")


def qual_pg_schema(run_id: str) -> str:
    safe = run_id.replace("-", "_")[:32]
    return f"dist_scale_x_p4_{safe}"


def prime_p4_qualification_stores(dsn: str, schema: str) -> None:
    """Initialize PG relational + document DDL once before multi-process WL-5 workers."""
    from intergrax.integrations.providers.document_store.postgresql.bundle import (
        create_postgresql_document_store,
    )
    from intergrax.integrations.providers.relational_store.postgresql.config import (
        PostgreSQLIntegrationConfig,
    )
    from intergrax.runtime.execution.decision_finalization_conformance import (
        conformance_artifact_payload_codec_registry,
    )
    from intergrax.runtime.long_running.postgresql_task_checkpoint_store import (
        PostgreSQLTaskCheckpointStore,
    )
    from intergrax.runtime.persistence.postgresql_opens import open_postgresql_decision_checkpoint_store

    ensure_qual_pg_schema(dsn, schema)
    config = PostgreSQLIntegrationConfig.from_env().model_copy(
        update={"dsn": dsn, "tenant_schema": schema},
    )
    PostgreSQLTaskCheckpointStore(config=config)
    open_postgresql_decision_checkpoint_store(
        config=config,
        payload_codecs=conformance_artifact_payload_codec_registry(),
    )
    create_postgresql_document_store(tenant_schema=schema, dsn=dsn)


def ensure_qual_pg_schema(dsn: str, schema: str) -> None:
    import psycopg
    from psycopg import sql

    with psycopg.connect(dsn, connect_timeout=5) as conn:
        try:
            with conn.cursor() as cur:
                cur.execute(
                    sql.SQL("CREATE SCHEMA IF NOT EXISTS {}").format(sql.Identifier(schema)),
                )
            conn.commit()
        except psycopg.errors.UniqueViolation:
            conn.rollback()


_REPO_ROOT = Path(__file__).resolve().parents[3]


def write_p4_manifest(**kwargs):  # type: ignore[no-untyped-def]
    from tests.qualification.dist_scale_x.evidence_manifest import (
        DistScaleXEvidenceManifest,
        catalog_integrity_digest,
        write_manifest,
    )

    manifest = DistScaleXEvidenceManifest(
        schema_version=1,
        run_id=kwargs["run_id"],
        code_sha=code_sha(),
        catalog_integrity_sha256=catalog_integrity_digest(),
        environment_definition=kwargs.get("environment_definition", P4_ENV_DEFINITION),
        topology_description=kwargs["topology_description"],
        qualification_phase="P4",
        records=kwargs["records"],
    )
    return write_manifest(_REPO_ROOT, manifest)


def write_p4_crash_manifest(
    *,
    dimension_id: str,
    label: str,
    topology: str,
    duration_seconds: float,
):  # type: ignore[no-untyped-def]
    """F02 manifest for a G/H crash run; call only after the run's assertions held."""
    from tests.qualification.dist_scale_x.evidence_schema import (
        DistScaleXEvidenceRecord,
        DistScaleXMetricsSnapshot,
        EvidenceDisposition,
    )

    run_id = new_run_id(f"p4-{label}")
    record = DistScaleXEvidenceRecord(
        record_id=f"{run_id}-crash",
        code_sha=code_sha(),
        topology_description=topology,
        environment_definition=P4_ENV_DEFINITION,
        workload_id="WL-5",
        dimension_ids=(dimension_id,),
        duration_seconds=duration_seconds,
        metrics=DistScaleXMetricsSnapshot(),
        fault_description="worker process kill",
        disposition=EvidenceDisposition.PASS,
    )
    return write_p4_manifest(run_id=run_id, records=(record,), topology_description=topology)


def docker_pause_pg(container: str | None = None) -> None:
    name = container or P4_PG_CONTAINER
    subprocess.run(["docker", "pause", name], check=True, capture_output=True)


def docker_unpause_pg(container: str | None = None) -> None:
    name = container or P4_PG_CONTAINER
    subprocess.run(["docker", "unpause", name], check=False, capture_output=True)


def bounded_pg_outage(seconds: int | None = None) -> None:
    window = seconds if seconds is not None else P4_FAULT_WINDOW_SECONDS
    docker_pause_pg()
    time.sleep(window)
    docker_unpause_pg()


__all__ = [
    "P4_ENVELOPE_RECORD_ID",
    "P4_ENV_DEFINITION",
    "WL5_MEASURE_SECONDS",
    "WL5_PAYLOAD_BYTES",
    "WL5_WARMUP_SECONDS",
    "WL5_WRITE_RATE_CAP",
    "WL5_WRITERS",
    "P4_FAULT_WINDOW_SECONDS",
    "P4_PG_CONTAINER",
    "bounded_pg_outage",
    "code_sha",
    "docker_pause_pg",
    "docker_unpause_pg",
    "new_run_id",
    "ensure_qual_pg_schema",
    "prime_p4_qualification_stores",
    "qual_pg_schema",
    "require_p4_docker_infra",
    "require_p4_pg_infra",
    "resolve_pg_dsn",
    "write_p3_manifest",
    "write_p4_crash_manifest",
    "write_p4_manifest",
]
