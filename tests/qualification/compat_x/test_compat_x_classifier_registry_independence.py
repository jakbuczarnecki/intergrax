# © Artur Czarnecki. All rights reserved.

"""ECS-S2-01-CLX (RP5-5b-7-CLS): the classifier itself takes the defined registry state.

The witness runs in a child process without the directory ``conftest.py``, so only the classifier's own imports
decide which registry state is read. Nothing leaks into the measuring process.
"""

from __future__ import annotations

import json
import subprocess
import sys
from functools import lru_cache
from typing import Final

from tests.qualification.compat_x import _compat_x_clean_registry_state as state

_SENTINEL: Final = "IGX_CLASSIFIER_INDEPENDENCE="
_EXTENSION_POLLUTER: Final = "security.audit_entry.v1"
_CANONICAL_POLLUTER: Final = "zz.compat_x.canonical_polluter.v1"

_WITNESS_CODE: Final = f"""
import json
from typing import ClassVar

from tests.qualification.compat_x import _compat_x_closed_world as closed_world
from tests.qualification.compat_x import _compat_x_event_evolution_inventory as event_inventory
from tests.qualification.compat_x import _compat_x_registry_analysis as registry_analysis
from intergrax.runtime.events import payload_registry
from intergrax.runtime.events.payloads import RuntimeEventPayload


def read():
    return {{
        "candidates": sorted(c.candidate_id for c in closed_world._registry_event_candidates()),
        "overlap": sorted(registry_analysis._event_identities()),
        "canonical": list(event_inventory.list_registered_payload_schema_ids(include_extensions=False)),
    }}


before = read()


class _CanonicalPolluter(RuntimeEventPayload):
    schema_id: ClassVar[str] = {_CANONICAL_POLLUTER!r}
    schema_version: ClassVar[int] = 1


payload_registry.register_payload_schema(_CanonicalPolluter)
import intergrax.runtime.security.security_audit_trail  # noqa: F401  registers an extension schema

live = payload_registry.list_registered_payload_schema_ids()
print({_SENTINEL!r} + json.dumps({{"before": before, "after": read(), "live": live}}))
"""


@lru_cache(maxsize=1)
def _witness() -> dict:
    done = subprocess.run(
        [sys.executable, "-c", _WITNESS_CODE],
        cwd=state._REPO_ROOT,
        env=state._child_env(),
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    lines = [line for line in done.stdout.splitlines() if line.startswith(_SENTINEL)]
    assert len(lines) == 1, done.stdout
    return json.loads(lines[0][len(_SENTINEL) :])


def test_the_witness_really_pollutes_the_live_registry() -> None:
    assert {_EXTENSION_POLLUTER, _CANONICAL_POLLUTER} <= set(_witness()["live"])


def test_registry_pollution_does_not_change_what_the_classifier_reads() -> None:
    seen = _witness()
    assert seen["after"] == seen["before"]
    assert seen["before"]["canonical"]


def test_the_classifier_reads_the_defined_state_without_the_conftest() -> None:
    canonical, extension = state.clean_registry_state()
    seen = _witness()["after"]
    assert seen["canonical"] == list(canonical)
    assert seen["candidates"] == sorted(f"event.payload.{i}" for i in (*canonical, *extension))
    assert seen["overlap"] == sorted(i.strip().lower() for i in (*canonical, *extension))
