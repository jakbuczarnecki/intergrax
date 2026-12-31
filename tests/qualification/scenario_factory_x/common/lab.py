# © Artur Czarnecki. All rights reserved.

"""Throwaway LAB stack for a development check: PostgreSQL on a private port and the real host.

Only the identity provider is the local test one (``lab_host``). Started by an explicit runner
command, never by test collection. The installed PostgreSQL service is never addressed.
"""

# The host imports itself by its application name, which only the run's path resolves.
# pyright: reportMissingImports=false

from __future__ import annotations

import json
import os
import secrets
import shutil
import socket
import subprocess
import sys
import time
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path

import httpx

from .doubles import TEST_SCANNER_ENV

DEFAULT_PG_BIN = Path("C:/Program Files/PostgreSQL/17/bin")
_HOST_MODULE = "tests.qualification.scenario_factory_x.common.lab_host"


def require_free_port(port: int) -> None:
    if port == 5432:
        raise ValueError("port 5432 belongs to the installed service and is never used")
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", port))


@contextmanager
def throwaway_postgres(directory: Path, *, port: int, bin_dir: Path = DEFAULT_PG_BIN) -> Iterator[str]:
    """A new cluster under ``directory``; stopped and deleted afterwards. Yields its DSN."""
    require_free_port(port)
    cluster = directory / "pg"
    if cluster.exists():
        raise ValueError("the cluster folder exists; it is not reused")
    directory.mkdir(parents=True, exist_ok=True)

    def run(tool: str, *args: str) -> None:
        with open(directory / "pg.log", "a", encoding="utf-8") as log:
            subprocess.run([str(bin_dir / tool), *args], stdout=log, stderr=log, check=True)

    run("initdb", "-D", str(cluster), "-U", "walk", "-A", "trust", "-E", "UTF8", "--no-sync")
    try:
        options = f"-p {port} -c listen_addresses=127.0.0.1"
        run("pg_ctl", "-D", str(cluster), "-o", options, "-l", str(directory / "server.log"), "-w", "start")
        try:
            yield f"postgresql://walk@127.0.0.1:{port}/postgres"
        finally:
            run("pg_ctl", "-D", str(cluster), "-m", "fast", "-w", "stop")
    finally:
        shutil.rmtree(cluster, ignore_errors=True)


def lab_environment(repo_root: Path, directory: Path, *, dsn: str, tenant_id: str) -> dict[str, str]:
    """Environment of the host and its operator commands. The API key is new per run."""
    budgets = {
        "max_llm_calls": 1,
        "max_tool_calls": 10,
        "max_total_tokens": 1000,
        "max_wall_time_seconds": 60,
        "max_cost_minor_units": 1,
        "currency": "USD",
    }
    # Product roots as in the repository ``pythonpath``; the host processes and this one need them.
    roots = [str(repo_root), str(repo_root / "agents"), str(repo_root / "applications")]
    sys.path.extend(root for root in roots if root not in sys.path)
    from scenario_studio_application.host.malware import MICROSOFT_DEFENDER, defender_executable
    from scenario_studio_application.manifest import build_scenario_studio_manifest

    profile = build_scenario_studio_manifest().environment
    if profile is None:
        raise RuntimeError("the scenario_studio manifest declares no environment")
    key_name = profile.identity_profile.api_key_env
    # Without a scanner every upload stays quarantined. The double is used only where the machine has
    # no Microsoft Defender, and is named in the bundle.
    if defender_executable().is_file():
        scanner = {"SCENARIO_STUDIO_MALWARE_SCANNER": MICROSOFT_DEFENDER, TEST_SCANNER_ENV: ""}
    else:
        scanner = {TEST_SCANNER_ENV: "1"}
    python_path = os.pathsep.join([*roots, *filter(None, [os.environ.get("PYTHONPATH")])])
    return {
        **os.environ,
        "PYTHONPATH": python_path,
        "SCENARIO_STUDIO_BACKEND_ENV": "dev",
        # The development check drives API v1 only; it needs no MCP server.
        "SCENARIO_STUDIO_INCLUDE_MCP": "false",
        **scanner,
        "SCENARIO_STUDIO_IDENTITY_PROVIDER": "auth0",
        "SCENARIO_STUDIO_TOKEN_AUDIENCE": "scenario-studio-lab",
        "SCENARIO_STUDIO_DATA_DIR": str(directory / "data"),
        "SCENARIO_STUDIO_WORKSPACE_ROOT": str(directory / "work"),
        "SCENARIO_STUDIO_JOB_WORKER_PRINCIPAL_ID": "job-worker",
        "SCENARIO_STUDIO_HOST_TENANT_ID": tenant_id,
        "INTERGRAX_HARNESS_TENANT_ID": tenant_id,
        "INTERGRAX_POSTGRESQL_DSN": dsn,
        "PGPASSFILE": str(directory / "no-pgpass"),
        "PGCONNECT_TIMEOUT": "10",
        "SCENARIO_STUDIO_SANDBOX_BUDGETS": json.dumps(budgets),
        "SCENARIO_STUDIO_MEASUREMENT_REPO_ROOT": str(repo_root),
        str(key_name): secrets.token_urlsafe(24),
    }


def grant_principals(
    repo_root: Path,
    env: Mapping[str, str],
    *,
    tenant_id: str,
    workspace_id: str,
    members: Sequence[str],
    approvers: Sequence[str],
) -> None:
    """Memberships and approval rights through the host's own operator commands."""
    calls = [("membership", user) for user in members]
    calls += [("approval_rights", user) for user in approvers]
    for command, user in calls:
        subprocess.run(
            [
                sys.executable,
                "-m",
                f"scenario_studio_application.host.{command}",
                "--tenant",
                tenant_id,
                "--workspace",
                workspace_id,
                "--principal",
                user,
            ],
            cwd=repo_root,
            env=dict(env),
            check=True,
        )


@contextmanager
def studio_host(repo_root: Path, env: Mapping[str, str], *, port: int, log_path: Path) -> Iterator[str]:
    require_free_port(port)
    base_url = f"http://127.0.0.1:{port}"
    with open(log_path, "a", encoding="utf-8") as log:
        process = subprocess.Popen(
            [sys.executable, "-m", _HOST_MODULE, str(port)],
            cwd=repo_root,
            env=dict(env),
            stdout=log,
            stderr=log,
        )
        try:
            for _ in range(180):
                if process.poll() is not None:
                    raise RuntimeError(f"the host exited; see {log_path}")
                try:
                    httpx.get(f"{base_url}/openapi.json", timeout=2)
                    break
                except httpx.HTTPError:
                    time.sleep(1)
            else:
                raise RuntimeError("the host did not answer")
            yield base_url
        finally:
            process.terminate()
            process.wait(timeout=30)
