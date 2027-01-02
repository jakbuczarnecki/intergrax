# © Artur Czarnecki. All rights reserved.

"""Removing an installation's data: a plan that says what stays, and removal on an explicit command.

Only the Studio's own stores are removed. Backups may outlive the data directory, so deletions of
customer data are exported before it goes; without them such a backup could not be restored.
"""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path

from scenario_studio_application.host.resources import long_path
from scenario_studio_application.operation.backup import is_store_entry, is_transient, lies_within
from scenario_studio_application.operation.deletions import read_deletions
from scenario_studio_application.operation.errors import OperationRefused
from scenario_studio_application.operation.ledger import export_deletions
from scenario_studio_application.operation.locks import HOSTS_DIR, MAINTENANCE_LOCK, maintenance_lock
from scenario_studio_application.operation.store_format import MARKER, read_marker

STAYS = (
    "job records in the PostgreSQL schema of the Studio (drop it with the database's own tools)",
    "every backup and exported deletions file",
    "the installed program, its environment, its settings and the web client build",
    "what other systems keep: provider, database and operating system logs and backups",
)


@dataclass(frozen=True)
class RemovalPlan:
    data: Path
    workspace: Path | None
    installation_id: str
    removed: tuple[str, ...]
    stays: tuple[str, ...]


def plan_removal(data_dir: Path, workspace_root: Path | None = None) -> RemovalPlan:
    """Reads only; ``workspace_root`` is given when its trees are to go too."""
    data = long_path(data_dir)
    marker = read_marker(data) if data.is_dir() else None
    if marker is None:
        raise OperationRefused(
            "sfx.remove.unmarked", "the directory has no marker of this Studio; nothing is taken from it"
        )
    entries = [path for path in sorted(data.iterdir()) if not is_transient(path.name)]
    removed = [path.name for path in entries if is_store_entry(path)]
    foreign = tuple(
        f"{path.name} in the data directory: not a store of the Studio" for path in entries if not is_store_entry(path)
    )
    workspace = None if workspace_root is None else long_path(workspace_root)
    stays = STAYS + foreign
    if workspace is None:
        stays += ("the workspace trees, unless --workspace is given",)
    else:
        removed.append("the workspace trees")
    return RemovalPlan(data, workspace, marker.installation_id, tuple(removed), stays)


def _delete(path: Path) -> None:
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path)
    else:
        path.unlink(missing_ok=True)


def _remove_stores(plan: RemovalPlan) -> None:
    """The marker goes last, so an interrupted removal can be repeated."""
    try:
        stores = [path for path in sorted(plan.data.iterdir()) if not is_transient(path.name) and is_store_entry(path)]
        for path in sorted(stores, key=lambda item: item.name == MARKER):
            _delete(path)
        if plan.workspace is not None and plan.workspace.is_dir():
            for path in sorted(plan.workspace.iterdir()):
                _delete(path)
    except OSError as error:
        raise OperationRefused(
            "sfx.remove.incomplete",
            f"a file is in use or cannot be removed ({type(error).__name__}); close the program holding it and "
            "repeat the command",
        ) from None


def remove(plan: RemovalPlan, *, confirm: str, deletions_out: Path | None = None) -> None:
    """``confirm`` names the installation; refused while a host runs."""
    if confirm != plan.installation_id:
        raise OperationRefused("sfx.remove.not_confirmed", "--confirm does not name this installation")
    with maintenance_lock(plan.data):
        if read_deletions(plan.data):
            if deletions_out is None or lies_within(deletions_out, plan.data):
                raise OperationRefused(
                    "sfx.remove.keep_deletions",
                    "customer data was deleted here: name --deletions-out outside the data directory",
                )
            export_deletions(plan.data, deletions_out)
        _remove_stores(plan)
    shutil.rmtree(plan.data / HOSTS_DIR, ignore_errors=True)
    (plan.data / MAINTENANCE_LOCK).unlink(missing_ok=True)
