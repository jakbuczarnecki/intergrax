# © Artur Czarnecki. All rights reserved.

"""Bringing a data directory forward, one format at a time, while no host runs.

A step adds or converts what the next format needs and never rewrites a published record or its
digest. The marker advances after each step, so an interrupted upgrade is run again and continues
where it stopped; every step must therefore accept a directory it has already half done.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path

from scenario_studio_application.host.resources import long_path
from scenario_studio_application.operation.errors import OperationRefused
from scenario_studio_application.operation.locks import maintenance_lock
from scenario_studio_application.operation.store_format import (
    FORMAT,
    StoreMarker,
    holds_stores,
    new_marker,
    read_marker,
    write_marker,
)

Migration = Callable[[Path], None]


def _mark_only(_data: Path) -> None:
    """Format 1 keeps the stores of format 0 as they are and adds the marker."""


#: The step from each older format to the next one.
MIGRATIONS: Mapping[int, Migration] = {0: _mark_only}


def upgrade(data_dir: Path, migrations: Mapping[int, Migration] = MIGRATIONS, target: int = FORMAT) -> tuple[int, int]:
    """Returns the format before and after."""
    data = long_path(data_dir)
    if not data.is_dir() or not (holds_stores(data) or read_marker(data)):
        raise OperationRefused("sfx.upgrade.no_data", "there is no stored data to upgrade")
    with maintenance_lock(data):
        marker = read_marker(data)
        if marker is None:
            marker = new_marker(0)
            write_marker(data, marker)
        before = marker.format
        while marker.format < target:
            step = migrations.get(marker.format)
            if step is None:
                raise OperationRefused("sfx.upgrade.no_step", f"no step upgrades format {marker.format}")
            step(data)
            marker = StoreMarker(marker.format + 1, marker.installation_id)
            write_marker(data, marker)
    return before, marker.format
