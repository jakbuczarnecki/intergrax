# © Artur Czarnecki. All rights reserved.

"""AFS-W3-09 (A4-002) - a skill pin acknowledged by the production composition survives a restart.

Each side of the restart is a separate Python process that composes the pin store through
``resolve_skill_execution_pinning_wiring(production_mode=True)``. The composition either refuses
the backend before any pin is written, or the pin it accepted must be recovered by the new process.
Only the exact durability refusal counts as a refusal; any other error fails the test.
"""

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

_COMPOSITION = """
import json
import sys

from intergrax.distributed.contracts.kv_store import DistributedKVStore
from intergrax.distributed.providers.sqlite_kv_store import SqliteDistributedKVStore
from intergrax.integrations._shared.in_memory_document_store import InMemoryDocumentStore
from intergrax.skills.skill_execution_pinning_wiring import resolve_skill_execution_pinning_wiring


class ProcessMemoryKV(DistributedKVStore):
    def __init__(self):
        self._data = {}

    def get(self, tenant_id, key):
        return self._data.get((tenant_id, key))

    def set(self, tenant_id, key, value, *, ttl_seconds=None):
        self._data[(tenant_id, key)] = value

    def delete(self, tenant_id, key):
        self._data.pop((tenant_id, key), None)

    def compare_and_set(self, tenant_id, key, expected, new_value, *, ttl_seconds=None):
        if self._data.get((tenant_id, key)) != expected:
            return False
        self._data[(tenant_id, key)] = new_value
        return True


def compose():
    backend, db_path = sys.argv[1], sys.argv[2]
    stores = {
        "no_store_configured": lambda: {},
        "in_memory_kv": lambda: {"kv_store": ProcessMemoryKV()},
        "in_memory_document_store": lambda: {"document_store": InMemoryDocumentStore()},
        "sqlite_kv": lambda: {"kv_store": SqliteDistributedKVStore(db_path)},
    }[backend]()
    return resolve_skill_execution_pinning_wiring(production_mode=True, **stores).pinning_store
"""

_PROCESS_A = (
    _COMPOSITION
    + """
from intergrax.contracts.execution_identity import mint_execution_id
from intergrax.skills.core.contracts import SkillManifest
from intergrax.skills.execution_binding import bind_resolved_skill_pack
from intergrax.skills.execution_pinning_durability import DURABLE_SKILL_EXECUTION_PINNING_REQUIRED_MSG
from intergrax.skills.registry.profile import SkillProfile
from intergrax.skills.registry.runtime import SkillRegistry
from intergrax.skills.resolver import SkillResolutionError, SkillResolver

try:
    pinning_store = compose()
except SkillResolutionError as refusal:
    if str(refusal) != DURABLE_SKILL_EXECUTION_PINNING_REQUIRED_MSG:
        raise
    print(json.dumps({"status": "refused"}))
else:
    registry = SkillRegistry()
    registry.register(SkillManifest(skill_id="a.pack", description="a.pack", version="1.0.0", tool_ids=("tool.x",)))
    execution_id = mint_execution_id()
    binding = bind_resolved_skill_pack(
        tenant_id="tenant-a",
        execution_id=execution_id,
        skill_profile=SkillProfile(enabled=["a.pack"]),
        skill_registry=registry,
        pinning_store=pinning_store,
        resolved_composition=SkillResolver(registry).resolve_composition(["a.pack"]),
    )
    digest = binding.resolved_pack.snapshot_digest
    print(json.dumps({"status": "pinned", "execution_id": str(execution_id), "digest": digest}))
"""
)

_PROCESS_B = (
    _COMPOSITION
    + """
from intergrax.skills.execution_binding import recover_skill_execution_binding

recovered = recover_skill_execution_binding(
    tenant_id="tenant-a",
    execution_id=sys.argv[3],
    pinning_store=compose(),
)
print(json.dumps({"digest": recovered.resolved_pack.snapshot_digest}))
"""
)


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


@pytest.mark.parametrize(
    "backend",
    ["no_store_configured", "in_memory_kv", "in_memory_document_store", "sqlite_kv"],
)
def test_production_composition_never_loses_an_acknowledged_pin_on_restart(
    backend: str,
    tmp_path: Path,
) -> None:
    db_path = str(tmp_path / "kv.sqlite3")
    written = _run(_PROCESS_A, backend, db_path)
    if written["status"] == "refused":
        assert backend != "sqlite_kv", "the durable backend must be accepted"
        return
    recovered = _run(_PROCESS_B, backend, db_path, written["execution_id"])
    assert recovered["digest"] == written["digest"]
