# © Artur Czarnecki. All rights reserved.

"""How a starting host takes its data directory into use."""

from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path

from scenario_studio_application.host.resources import long_path
from scenario_studio_application.operation.errors import OperationRefused
from scenario_studio_application.operation.locks import hold_host_lock
from scenario_studio_application.operation.store_format import (
    FORMAT,
    MARKER,
    holds_stores,
    new_marker,
    read_marker,
    write_marker,
)


def create_marker(data: Path) -> None:
    """Gives the directory its identity once; of two hosts starting together one wins."""
    if (data / MARKER).exists():
        return
    own = data / f".own-{os.getpid()}.tmp"
    own.mkdir(exist_ok=True)
    try:
        write_marker(own, new_marker())
        try:
            os.link(own / MARKER, data / MARKER)
        except FileExistsError:
            return
    finally:
        (own / MARKER).unlink(missing_ok=True)
        own.rmdir()


def open_data_dir(data_dir: str) -> Callable[[], None]:
    """Refused during maintenance; the returned call releases the directory."""
    data = long_path(Path(data_dir))
    data.mkdir(parents=True, exist_ok=True)
    lock = hold_host_lock(data)
    accepted = False
    try:
        _require_current(data)
        accepted = True
    finally:
        if not accepted:
            lock.close()
    return lock.close


def _require_current(data: Path) -> None:
    """A new directory is marked; an older one waits for the upgrade, a newer one is refused."""
    marker = read_marker(data)
    if marker is None and not holds_stores(data):
        create_marker(data)
        marker = read_marker(data)
    if marker is None or marker.format < FORMAT:
        raise OperationRefused(
            "sfx.store.needs_upgrade",
            "the data directory is of an older format: back it up, then run the upgrade command",
        )
