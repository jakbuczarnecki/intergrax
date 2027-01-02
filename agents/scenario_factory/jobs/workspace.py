# © Artur Czarnecki. All rights reserved.

"""Where the generated files of one job lie below the server-configured workspace root."""

from __future__ import annotations

from pathlib import Path

from ..canonical import canonical_digest
from ..persistence import SfxScope


def job_directory(workspace_root: Path, scope: SfxScope, job_id: str) -> Path:
    # 128 bits keep jobs apart and leave path room for the generated tree on Windows.
    return workspace_root / canonical_digest([scope.tenant_id, scope.workspace_id, job_id]).partition(":")[2][:32]
