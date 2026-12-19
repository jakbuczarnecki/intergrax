# © Artur Czarnecki. All rights reserved.

"""AFS-W3-09 (T-IGX-043-D) - skill pin written by one process is recovered by a new process (SQLite KV)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import intergrax
import pytest

pytestmark = pytest.mark.unit

_REPO_ROOT = Path(intergrax.__file__).resolve().parent.parent

_PROCESS_A = """
import sys
from intergrax.contracts.execution_identity import mint_execution_id
from intergrax.distributed.providers.sqlite_kv_store import SqliteDistributedKVStore
from intergrax.skills.core.contracts import SkillManifest
from intergrax.skills.execution_binding import bind_resolved_skill_pack
from intergrax.skills.execution_pinning_persistence import KvSkillExecutionPinningStore
from intergrax.skills.registry.profile import SkillProfile
from intergrax.skills.registry.runtime import SkillRegistry
from intergrax.skills.resolver import SkillResolver

registry = SkillRegistry()
registry.register(SkillManifest(skill_id="a.pack", description="a.pack", version="1.0.0", tool_ids=("tool.x",)))
composition = SkillResolver(registry).resolve_composition(["a.pack"])
execution_id = mint_execution_id()
binding = bind_resolved_skill_pack(
    tenant_id="tenant-a",
    execution_id=execution_id,
    skill_profile=SkillProfile(enabled=["a.pack"]),
    skill_registry=registry,
    pinning_store=KvSkillExecutionPinningStore(SqliteDistributedKVStore(sys.argv[1])),
    resolved_composition=composition,
)
print(__import__("json").dumps({"execution_id": str(execution_id), "digest": binding.resolved_pack.snapshot_digest}))
"""

_PROCESS_B = """
import sys
from intergrax.distributed.providers.sqlite_kv_store import SqliteDistributedKVStore
from intergrax.skills.execution_binding import recover_skill_execution_binding
from intergrax.skills.execution_pinning_persistence import KvSkillExecutionPinningStore

recovered = recover_skill_execution_binding(
    tenant_id="tenant-a",
    execution_id=sys.argv[2],
    pinning_store=KvSkillExecutionPinningStore(SqliteDistributedKVStore(sys.argv[1])),
)
print(__import__("json").dumps({"digest": recovered.resolved_pack.snapshot_digest}))
"""


def _run(code: str, *args: str) -> dict[str, str]:
    env = dict(os.environ)
    existing = env.get("PYTHONPATH")
    env["PYTHONPATH"] = str(_REPO_ROOT) if not existing else str(_REPO_ROOT) + os.pathsep + existing
    done = subprocess.run(
        [sys.executable, "-c", code, *args],
        cwd=_REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout.strip().splitlines()[-1])


def test_pin_written_by_one_process_is_recovered_by_a_new_process(tmp_path: Path) -> None:
    db_path = str(tmp_path / "kv.sqlite3")
    written = _run(_PROCESS_A, db_path)
    recovered = _run(_PROCESS_B, db_path, written["execution_id"])
    assert recovered["digest"] == written["digest"]
