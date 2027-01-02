# © Artur Czarnecki. All rights reserved.

"""The directories the factory made for a customer: planned from the records, deleted and checked."""

from __future__ import annotations

import os
import shutil
from collections.abc import Sequence
from pathlib import Path

from ..contracts import EngineeringJobRecord
from ..deployment.composition import deployment_storage
from ..deployment.contracts import DeploymentRecord
from ..jobs.workspace import job_directory
from .contracts import RemovedDirectory
from .errors import CustomerRefused
from .records import Found


class CustomerFiles:
    """``workspace_root`` and ``runtime_root`` are the roots the host gives to jobs and to composition."""

    def __init__(self, *, workspace_root: Path, runtime_root: Path) -> None:
        self._roots = {"job_workspace": workspace_root, "scenario_runtime": runtime_root}

    def plan(self, found: Sequence[Found]) -> tuple[RemovedDirectory, ...]:
        """Every directory the readable job and deployment records stand for, existing or not."""
        listed: set[tuple[str, str, str]] = set()
        for item in found:
            document = item.document()
            if document is None:
                continue
            workspace_id = item.scope.workspace_id
            if item.version.schema_id == EngineeringJobRecord.SCHEMA_ID:
                # The job id is the last segment of the record's artifact id.
                job_id = item.version.artifact_id.rsplit(":", 1)[1]
                path = job_directory(self._roots["job_workspace"], item.scope, job_id)
                listed.add(("job_workspace", workspace_id, path.name))
            elif item.version.schema_id == DeploymentRecord.SCHEMA_ID:
                for package in (document["package"], document["rollback"]["package"]):
                    path = deployment_storage(
                        self._roots["scenario_runtime"],
                        item.scope,
                        str(document["deployment_id"]),
                        str(package["package_checksum"]),
                    )
                    listed.add(("scenario_runtime", workspace_id, path.name))
        return tuple(
            RemovedDirectory.model_validate({"store": store, "workspace_id": workspace_id, "name": name})
            for store, workspace_id, name in sorted(listed)
        )

    def erase(self, directories: Sequence[RemovedDirectory]) -> None:
        """Delete and read back; may be repeated. A directory that stays is a refusal."""
        left = 0
        for item in directories:
            path = _long(self._roots[item.store] / item.name)
            try:
                if os.path.lexists(path):
                    shutil.rmtree(path)
            except OSError as exc:
                raise CustomerRefused(
                    "sfx.customer.not_erased",
                    f"{item.store} {item.name} cannot be deleted; close what holds it and run again",
                ) from exc
            left += os.path.lexists(path)
        if left:
            raise CustomerRefused("sfx.customer.not_erased", f"{left} directories still exist; run the call again")


def _long(path: Path) -> str:
    """The extended form on Windows: a generated tree may pass the 260 character limit."""
    text = str(path.resolve())
    if os.name != "nt" or text.startswith("\\\\"):
        return text
    return "\\\\?\\" + text
