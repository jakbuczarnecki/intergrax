# © Artur Czarnecki. All rights reserved.

"""IIS-W1-03 connectivity probe: one goal through the real Local Workspace host.

Phase B script; run it at the recorded baseline SHA::

    uv run python scripts/qualification/intelligence_x/connectivity/ii_w1_03_connectivity_probe.py

The host is composed by its own reference production lifecycle and factory, and the goal enters
through ``POST /run``. Nothing on the path is replaced: hops are observed with ``sys.setprofile``.
Connections to non-loopback addresses and to local provider ports are refused and reported, so the
probe calls no live provider. The goal (``local.workspace.synthesize`` with a caller draft) needs
no model and no embedding call; hops that would need one are reported as unavailable.

Output is one JSON report plus the host's own durable stores under ``--out``. The report is an
observation record, not a verdict.
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import sqlite3
import subprocess
import sys
import threading
import traceback
from datetime import UTC, datetime
from pathlib import Path
from types import FrameType
from typing import Any

from intergrax.contracts.execution_identity import (
    peek_active_execution_id,
    peek_active_execution_identity,
)
from intergrax.runtime.execution.active_execution_budget import peek_active_execution_budget
from intergrax.runtime.governance.active_execution_governance_identity import (
    peek_active_execution_governance_identity,
)

REPO_ROOT = Path(__file__).resolve().parents[4]

TENANT_ID = "ii-w1-03-tenant"
PRINCIPAL_ID = "ii-w1-03-principal"
CAPABILITY = "local.workspace.synthesize"

# (hop, source file, code qualified name); order is the canonical path.
HOPS: tuple[tuple[str, str, str], ...] = (
    ("admission.ingress_identity", "serving/fastapi_router.py", "bind_run_request_identity"),
    ("admission.task_executor", "host/task_executor.py", "LocalWorkspaceTaskExecutor.execute"),
    ("admission.source_guard", "host/source_scope_authority.py", "_SourceScopeGuardedHostExecution.execute"),
    ("execution.host_task", "execution/host_task.py", "HostTaskExecution.execute"),
    ("execution.root_identity", "execution/host_task.py", "HostTaskExecution._admit_root_governance_identity"),
    ("execution.launcher", "execution/launcher.py", "DefaultRootExecutionLauncher.launch"),
    ("execution.runtime", "execution/runtime.py", "ExecutionRuntime.execute"),
    ("orchestration.delegate", "execution/orchestration.py", "TaskBoundOrchestrationDelegate.execute"),
    ("orchestration.nexus_loop", "nexus/nexus_loop.py", "NexusLoop.handle_task"),
    ("orchestration.planning", "orchestration/planning_runner.py", "NexusPlanningRunner.run"),
    ("orchestration.graph", "orchestration/graph_runner.py", "NexusGraphRunner.run"),
    ("orchestration.child", "execution/child.py", "ChildExecutionRunner.execute"),
    ("uaep.engine", "agents/agent_engine.py", "AgentEngine.run_with_result"),
    ("uaep.executor", "uaep/uaep_executor.py", "UAEPExecutor.execute"),
    ("tool.bound_gateway", "tools/uaep_tool_gateway.py", "BoundToolGateway.invoke"),
    ("tool.gateway", "tools/tool_gateway.py", "RuntimeToolGateway.invoke"),
    ("tool.catalog_dispatch", "tools/catalog_dispatch.py", "invoke_catalog_tool_request"),
    ("tool.invoker", "tools/invoker.py", "RuntimeToolInvoker.invoke"),
    (
        "tool.side_effect_authorization",
        "tools/invoker.py",
        "RuntimeToolInvoker._require_canonical_meaningful_side_effect_authorization",
    ),
    ("verification.decision_flow", "runtime/decision_flow_host.py", "evaluate_agent_execution_flow"),
    ("verification.durable_commit", "decision_finalization_persistence.py", "commit_durable_authoritative_outcome"),
    ("outcome.finish", "nexus/nexus_loop.py", "NexusLoop._finish_task"),
    ("outcome.terminal_authority", "nexus/nexus_loop.py", "NexusLoop._commit_durable_terminal_authority"),
    (
        "outcome.terminal_publish",
        "execution/host_task.py",
        "_HostTaskTerminalPublishingDelegate._publish_terminal_for_state",
    ),
)

UNAVAILABLE_HOPS: dict[str, str] = {
    "model": "LKW agents build a PrefixStubLLMAdapter; no model hop is exercised or proven.",
    "retrieval": "rag.retrieve / rag.ingest_document need an embedding provider; not exercised.",
}

_PROVIDER_PORTS = frozenset({11434, 6333, 6334, 27017, 4317, 4318})
_LOOPBACK = frozenset({"127.0.0.1", "::1", "localhost"})


class NetworkGuard:
    """Refuse live-provider connections for the whole probe process and record each attempt."""

    def __init__(self) -> None:
        self.refused: list[str] = []
        original_connect = socket.socket.connect
        original_connect_ex = socket.socket.connect_ex
        guard = self

        def _check(address: object) -> None:
            if not isinstance(address, tuple) or len(address) < 2:
                return
            host, port = str(address[0]), address[1]
            if host not in _LOOPBACK or port in _PROVIDER_PORTS:
                guard.refused.append(f"{host}:{port}")
                raise ConnectionRefusedError("ii_w1_03_probe_network_guard")

        def connect(sock: socket.socket, address: Any) -> None:
            _check(address)
            original_connect(sock, address)

        def connect_ex(sock: socket.socket, address: Any) -> int:
            _check(address)
            return original_connect_ex(sock, address)

        socket.socket.connect = connect  # type: ignore[method-assign]
        socket.socket.connect_ex = connect_ex  # type: ignore[method-assign]


class HopRecorder:
    """Passive profiler: first entry and entry count of each declared hop, with active identities."""

    def __init__(self) -> None:
        self.observed: dict[str, dict[str, Any]] = {}
        self._by_name: dict[str, list[tuple[str, str]]] = {}
        for hop, suffix, qualname in HOPS:
            self._by_name.setdefault(qualname, []).append((hop, suffix))
        self._seen_frames: set[int] = set()

    def __call__(self, frame: FrameType, event: str, arg: object) -> None:
        if event != "call":
            return
        code = frame.f_code
        candidates = self._by_name.get(code.co_qualname)
        if candidates is None:
            return
        filename = code.co_filename.replace("\\", "/")
        for hop, suffix in candidates:
            if not filename.endswith(suffix):
                continue
            # A coroutine reports "call" on every resume; count one entry per frame.
            if id(frame) in self._seen_frames:
                return
            self._seen_frames.add(id(frame))
            record = self.observed.get(hop)
            if record is None:
                self.observed[hop] = {
                    "order": len(self.observed),
                    "entries": 1,
                    "source": f"{filename}:{code.co_firstlineno}",
                    "identity": _active_identity(),
                }
            else:
                record["entries"] += 1
            return


def _active_identity() -> dict[str, str | None]:
    run = peek_active_execution_identity()
    execution_id = peek_active_execution_id()
    governance = peek_active_execution_governance_identity()
    budget = peek_active_execution_budget()
    return {
        "run_id": str(run[0]) if run else None,
        "attempt_id": str(run[1]) if run else None,
        "execution_id": str(execution_id) if execution_id else None,
        "tenant_id": governance.tenant_id if governance else None,
        "workspace_id": governance.workspace_id if governance else None,
        "principal_id": governance.principal_id if governance else None,
        "budget_execution_id": str(budget.execution_id) if budget else None,
    }


def _git(*args: str) -> str:
    completed = subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, check=True)
    return completed.stdout.strip()


def _configure_environment(data_home: Path) -> None:
    """Development settings for a local, provider-free composition. Set before any host import."""
    os.environ.update(
        {
            "LOCAL_WORKSPACE_BACKEND_ENV": "dev",
            "LOCAL_WORKSPACE_DATA_HOME": data_home.as_posix(),
            "LOCAL_WORKSPACE_DOCUMENT_STORE_BACKEND": "inmemory",
            "LOCAL_WORKSPACE_VECTOR_STORE": "inmemory",
            "LOCAL_WORKSPACE_HOST_TENANT_ID": TENANT_ID,
            "LOCAL_WORKSPACE_BACKEND_API_KEYS_JSON": "",
            "LOCAL_WORKSPACE_BACKEND_BOOTSTRAP_API_KEY": "",
            "LOCAL_WORKSPACE_INCLUDE_MCP": "false",
            "LOCAL_WORKSPACE_INCLUDE_SCHEDULER": "false",
            "LOCAL_WORKSPACE_OBSERVABILITY_EXPORT_ENABLED": "false",
            "OTEL_SDK_DISABLED": "true",
        }
    )


def _store_receipts(data_home: Path) -> dict[str, Any]:
    """Identity and reference columns of every row the host persisted in SQLite (no payloads)."""
    wanted = ("_id", "type", "outcome", "status", "state", "decision", "action", "sequence")
    stores: dict[str, Any] = {}
    for db_path in sorted(data_home.rglob("*.db")):
        tables: dict[str, Any] = {}
        connection = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True)
        try:
            names = [row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")]
            for name in names:
                columns = [row[1] for row in connection.execute(f'PRAGMA table_info("{name}")')]
                selected = [c for c in columns if c == "id" or any(w in c.lower() for w in wanted)]
                count = connection.execute(f'SELECT COUNT(*) FROM "{name}"').fetchone()[0]
                rows: list[dict[str, str]] = []
                if selected and count:
                    listing = ", ".join(f'"{c}"' for c in selected)
                    for row in connection.execute(f'SELECT {listing} FROM "{name}" LIMIT 100'):
                        rows.append(dict(zip(selected, (str(v) for v in row), strict=True)))
                tables[name] = {"columns": columns, "count": count, "rows": rows}
        finally:
            connection.close()
        stores[db_path.relative_to(data_home).as_posix()] = tables
    return stores


def _drive_goal(report: dict[str, Any], recorder: HopRecorder) -> None:
    from fastapi.testclient import TestClient

    from local_workspace_application.host.background_worker_main import (
        activate_local_workspace_reference_production_authority,
    )
    from local_workspace_application.host.main import create_local_workspace_process_app
    from local_workspace_application.host.settings import LocalWorkspaceBackendSettings

    report["stage"] = "settings"
    settings = LocalWorkspaceBackendSettings.from_env()
    report["stage"] = "lifecycle_activate"
    composition, projection = activate_local_workspace_reference_production_authority(settings)
    report["runtime_revision_id"] = str(projection.evidence.runtime_revision_id)
    report["stage"] = "host_compose"
    app = create_local_workspace_process_app(process_composition=composition, settings=settings)

    path = f"{settings.route_prefix}/run"
    report["entrypoint"] = {
        "host_factory": "local_workspace_application.host.main.create_local_workspace_process_app",
        "route": f"POST {path}",
    }
    body = {
        "tenant_id": TENANT_ID,
        "user_id": PRINCIPAL_ID,
        "message": "Write the II-W1-03 connectivity draft.",
        "capability": CAPABILITY,
        "metadata": {
            "shadow_workspace": True,
            "draft": "II-W1-03 connectivity probe draft.",
            "output_name": "ii_w1_03_probe.md",
        },
    }
    report["request"] = body
    sys.setprofile(recorder)
    threading.setprofile(recorder)
    try:
        report["stage"] = "host_start"
        with TestClient(app, raise_server_exceptions=True) as client:
            report["stage"] = "goal"
            response = client.post(path, json=body)
            report["response"] = {"http_status": response.status_code, "body": response.json()}
    finally:
        threading.setprofile(None)
        sys.setprofile(None)
    report["stage"] = "done"


def main() -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "IIS-W1-03 probe").splitlines()[0])
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / ".tmp" / "session" / "ii-w1-03" / f"probe-{stamp}")
    out = parser.parse_args().out.resolve()
    data_home = out / "data_home"
    data_home.mkdir(parents=True, exist_ok=False)

    _configure_environment(data_home)
    guard = NetworkGuard()
    recorder = HopRecorder()
    report: dict[str, Any] = {
        "item": "IIS-W1-03",
        "source_sha": _git("rev-parse", "HEAD"),
        "source_dirty": bool(_git("status", "--porcelain")),
        "started_at": datetime.now(UTC).isoformat(),
        "stage": "start",
    }
    try:
        _drive_goal(report, recorder)
    except Exception as exc:  # A failed stage is the finding this probe exists to record.
        report["failure"] = {
            "stage": report["stage"],
            "type": type(exc).__name__,
            "message": str(exc),
            "traceback": traceback.format_exc(),
        }
    report["hops"] = [{"hop": hop, "observed": recorder.observed.get(hop)} for hop, _, _ in HOPS]
    report["unavailable_hops"] = UNAVAILABLE_HOPS
    report["network_refused"] = guard.refused
    report["receipts"] = _store_receipts(data_home)

    target = out / "report.json"
    target.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(f"report: {target}")
    return 1 if "failure" in report else 0


if __name__ == "__main__":
    raise SystemExit(main())
