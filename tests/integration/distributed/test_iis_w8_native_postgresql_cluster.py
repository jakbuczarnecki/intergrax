# © Artur Czarnecki. All rights reserved.

"""The throwaway cluster helper: unavailable is typed, teardown leaves no process and no directory."""

from __future__ import annotations

import os
import socket
import subprocess
from pathlib import Path

import pytest
from testing_support.native_postgresql_cluster import (
    BIN_DIR_ENV,
    NativePostgreSQLCluster,
    NativePostgreSQLUnavailable,
    native_postgresql_cluster,
)

pytestmark = [pytest.mark.integration, pytest.mark.network]


def _alive(pid: int) -> bool:
    if os.name == "nt":  # os.kill(pid, 0) would terminate the process on Windows
        listed = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, check=True)
        return str(pid).encode() in listed.stdout.split()
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def _listening(port: int) -> bool:
    with socket.socket() as probe:
        probe.settimeout(1.0)
        return probe.connect_ex(("127.0.0.1", port)) == 0


def test_missing_binaries_are_a_typed_unavailable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(BIN_DIR_ENV, str(tmp_path / "no-such-bin"))

    with pytest.raises(NativePostgreSQLUnavailable, match="native PostgreSQL unavailable"):
        with native_postgresql_cluster(tmp_path / "clusters"):
            pytest.fail("no cluster can exist without binaries")

    assert not (tmp_path / "clusters").exists()


def test_teardown_after_a_failure_leaves_no_process_and_no_directory(tmp_path: Path) -> None:
    seen: list[NativePostgreSQLCluster] = []

    with pytest.raises(RuntimeError, match="the test body failed"):
        with native_postgresql_cluster(tmp_path) as cluster:
            seen.append(cluster)
            assert _alive(cluster.postmaster_pid) and _listening(cluster.port)
            raise RuntimeError("the test body failed")

    [cluster] = seen
    assert not _alive(cluster.postmaster_pid)
    assert not _listening(cluster.port)
    assert not cluster.directory.exists()
