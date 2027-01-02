# © Artur Czarnecki. All rights reserved.

"""Throwaway native PostgreSQL cluster for tests: loopback only, own data directory, own port.

Trust authentication is acceptable only because the cluster listens on 127.0.0.1 and is deleted
after use. The helper never looks at an installed PostgreSQL service, and stops only the cluster
it initialised itself. Missing binaries raise ``NativePostgreSQLUnavailable``; nothing is skipped.
"""

from __future__ import annotations

import os
import shutil
import socket
import subprocess
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

BIN_DIR_ENV = "INTERGRAX_NATIVE_POSTGRESQL_BIN"
_DEFAULT_BIN_DIR = Path("C:/Program Files/PostgreSQL/17/bin")
_USER = "intergrax"
_COMMAND_TIMEOUT_SECONDS = 90
_START_ATTEMPTS = 3
_REMOVE_ATTEMPTS = 50


class NativePostgreSQLUnavailable(RuntimeError):
    """The native PostgreSQL binaries are missing or a throwaway cluster cannot be started."""


@dataclass(frozen=True)
class NativePostgreSQLCluster:
    dsn: str
    port: int
    directory: Path
    postmaster_pid: int


def _binary(name: str) -> Path:
    bin_dir = Path(os.environ.get(BIN_DIR_ENV, "").strip() or _DEFAULT_BIN_DIR)
    for candidate in (bin_dir / f"{name}.exe", bin_dir / name):
        if candidate.is_file():
            return candidate
    raise NativePostgreSQLUnavailable(f"native PostgreSQL unavailable: no {name} in {bin_dir} (set {BIN_DIR_ENV})")


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


def _run(command: list[str], log: Path) -> int:
    # A file, never a pipe: on Windows the started server inherits the handles and a pipe never closes.
    with log.open("ab") as out:
        return subprocess.run(
            command,
            stdin=subprocess.DEVNULL,
            stdout=out,
            stderr=subprocess.STDOUT,
            timeout=_COMMAND_TIMEOUT_SECONDS,
            check=False,
        ).returncode


def _tail(log: Path) -> str:
    if not log.is_file():
        return ""
    return log.read_text(encoding="utf-8", errors="replace")[-2000:]


def _stop(pg_ctl: Path, data: Path, log: Path) -> None:
    if not (data / "postmaster.pid").is_file():
        return
    for mode in ("fast", "immediate"):
        if _run([str(pg_ctl), "-D", str(data), "-m", mode, "-w", "-t", "60", "stop"], log) == 0:
            return
    raise RuntimeError(f"throwaway PostgreSQL cluster did not stop: {data}\n{_tail(log)}")


def _remove(directory: Path) -> None:
    for attempt in range(_REMOVE_ATTEMPTS):
        try:
            shutil.rmtree(directory)
            return
        except OSError:
            if attempt == _REMOVE_ATTEMPTS - 1:
                raise
            time.sleep(0.1)  # Windows releases the handles of a stopped server with a delay


@contextmanager
def native_postgresql_cluster(parent: Path) -> Iterator[NativePostgreSQLCluster]:
    """Initialise, start and finally stop and delete one cluster under ``parent``."""
    initdb = _binary("initdb")
    pg_ctl = _binary("pg_ctl")
    directory = parent / f"pg-{uuid.uuid4().hex[:12]}"
    directory.mkdir(parents=True, exist_ok=False)
    data = directory / "data"
    log = directory / "cluster.log"
    try:
        init = [str(initdb), "-D", str(data), "-U", _USER, "-A", "trust", "-E", "UTF8", "--locale=C", "--no-sync"]
        if _run(init, log) != 0:
            raise NativePostgreSQLUnavailable(f"native PostgreSQL unavailable: initdb failed\n{_tail(log)}")
        server_log = directory / "server.log"
        for _ in range(_START_ATTEMPTS):
            port = _free_port()
            options = f"-p {port} -c listen_addresses=127.0.0.1"
            start = [str(pg_ctl), "-D", str(data), "-l", str(server_log), "-o", options, "-w", "-t", "60", "start"]
            if _run(start, log) == 0:
                break
        else:
            raise NativePostgreSQLUnavailable(
                f"native PostgreSQL unavailable: pg_ctl start failed\n{_tail(log)}\n{_tail(server_log)}"
            )
        pid = int((data / "postmaster.pid").read_text(encoding="utf-8").splitlines()[0])
        yield NativePostgreSQLCluster(
            dsn=f"postgresql://{_USER}@127.0.0.1:{port}/postgres",
            port=port,
            directory=directory,
            postmaster_pid=pid,
        )
    finally:
        _stop(pg_ctl, data, log)
        _remove(directory)
