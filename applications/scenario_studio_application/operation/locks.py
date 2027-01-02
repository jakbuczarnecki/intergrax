# © Artur Czarnecki. All rights reserved.

"""Who may use a data directory: any number of hosts, or one maintenance command alone.

Every host holds a lock file of its own below ``hosts/``; maintenance holds ``.maintenance.lock``.
Each side takes its own lock before it looks for the other's, so they never both proceed. The
operating system releases the locks of a process that died.
"""

from __future__ import annotations

import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from intergrax.hosting.instance._native_lock import NativeFileLock, NativeFileLockError

from scenario_studio_application.operation.errors import OperationRefused

HOSTS_DIR = "hosts"
MAINTENANCE_LOCK = ".maintenance.lock"


def _busy(path: Path) -> bool:
    try:
        NativeFileLock(path).close()
    except NativeFileLockError:
        return True
    return False


def hold_host_lock(data: Path) -> NativeFileLock:
    """Held while the host runs; ``close`` releases it. Refused during maintenance."""
    hosts = data / HOSTS_DIR
    hosts.mkdir(parents=True, exist_ok=True)
    lock = NativeFileLock(hosts / f"{uuid.uuid4().hex}.lock")
    maintenance = data / MAINTENANCE_LOCK
    if maintenance.is_file() and _busy(maintenance):
        lock.close()
        raise OperationRefused(
            "sfx.store.maintenance_running", "a backup, restore or upgrade uses the data directory; start again later"
        )
    return lock


@contextmanager
def maintenance_lock(data: Path) -> Iterator[None]:
    """Only while no host runs over ``data`` and no other maintenance does."""
    try:
        lock = NativeFileLock(data / MAINTENANCE_LOCK)
    except NativeFileLockError as error:
        raise OperationRefused(
            "sfx.store.maintenance_running", "another maintenance command uses the data directory"
        ) from error
    with lock:
        hosts = data / HOSTS_DIR
        for path in sorted(hosts.glob("*.lock")) if hosts.is_dir() else ():
            if _busy(path):
                raise OperationRefused("sfx.store.host_running", "a host runs over the data directory; stop it first")
            path.unlink(missing_ok=True)
        yield
