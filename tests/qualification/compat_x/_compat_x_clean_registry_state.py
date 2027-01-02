# © Artur Czarnecki. All rights reserved.

"""Defined registry state for the COMPAT-X inventory gates (ECS-S2-01-GATE-R1, finding F1).

The payload schema registry is process-global and extension modules register into it at import
time, so the live registry depends on what was imported before the first inventory build. The
inventory modules therefore import ``clean_list_registered_payload_schema_ids`` as their registry
reader (ECS-S2-01-CLX); ``conftest.py`` additionally installs it and the gates check that it is in
force. The function answers from a fresh child process that imported only the
closed-world module. The answer does not depend on the state of the measuring process.

Fail closed: when the child cannot establish the state, ``CleanRegistryStateError`` is raised with
the reason; nothing is filtered or defaulted.
"""

from __future__ import annotations

import importlib
import json
import os
import subprocess
import sys
from functools import lru_cache
from pathlib import Path
from typing import Final

_REPO_ROOT: Final = Path(__file__).resolve().parents[3]
_SENTINEL: Final = "IGX_CLEAN_REGISTRY_STATE="
_TIMEOUT_SECONDS: Final = 600

# (module, attribute) pairs that read the live payload registry for inventory measurement.
PATCH_TARGETS: Final[tuple[tuple[str, str], ...]] = (
    ("tests.qualification.compat_x._compat_x_closed_world", "list_registered_payload_schema_ids"),
    ("tests.qualification.compat_x._compat_x_registry_analysis", "list_registered_payload_schema_ids"),
    ("tests.qualification.compat_x._compat_x_event_evolution_inventory", "list_registered_payload_schema_ids"),
)

_CHILD_CODE: Final = (
    "import json\n"
    "import tests.qualification.compat_x._compat_x_closed_world  # noqa: F401\n"
    "from intergrax.runtime.events.payload_registry import list_registered_payload_schema_ids as ids\n"
    "canonical = ids(include_extensions=False)\n"
    "full = ids()\n"
    f"print({_SENTINEL!r} + json.dumps({{'canonical': canonical, 'extension': full[len(canonical):]}}))\n"
)


class CleanRegistryStateError(RuntimeError):
    """The defined registry state could not be established; the gate must not measure."""


def _child_env() -> dict[str, str]:
    env = dict(os.environ)
    roots = [str(_REPO_ROOT), str(_REPO_ROOT / "agents"), str(_REPO_ROOT / "applications")]
    env["PYTHONPATH"] = os.pathsep.join(roots)
    return env


@lru_cache(maxsize=1)
def clean_registry_state() -> tuple[tuple[str, ...], tuple[str, ...]]:
    """(canonical ids, extension ids) of a fresh process that imported the closed-world module only."""
    try:
        proc = subprocess.run(
            [sys.executable, "-c", _CHILD_CODE],
            cwd=_REPO_ROOT,
            env=_child_env(),
            capture_output=True,
            text=True,
            timeout=_TIMEOUT_SECONDS,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise CleanRegistryStateError(f"fresh-process registry state not established: {exc!r}") from exc
    if proc.returncode != 0:
        tail = proc.stderr.strip().splitlines()[-5:]
        raise CleanRegistryStateError(
            f"fresh-process registry state not established: exit {proc.returncode}: {' | '.join(tail)}"
        )
    lines = [line for line in proc.stdout.splitlines() if line.startswith(_SENTINEL)]
    if len(lines) != 1:
        raise CleanRegistryStateError(
            f"fresh-process registry state not established: {len(lines)} sentinel lines in child output"
        )
    try:
        data = json.loads(lines[0][len(_SENTINEL) :])
        canonical = tuple(str(x) for x in data["canonical"])
        extension = tuple(str(x) for x in data["extension"])
    except (ValueError, KeyError, TypeError) as exc:
        raise CleanRegistryStateError(f"fresh-process registry state not parseable: {exc!r}") from exc
    if not canonical:
        raise CleanRegistryStateError("fresh-process registry state is empty (no canonical payload schemas)")
    return canonical, extension


def clean_list_registered_payload_schema_ids(*, include_extensions: bool = True) -> list[str]:
    """Same contract as ``list_registered_payload_schema_ids`` but over the defined state."""
    canonical, extension = clean_registry_state()
    ids = list(canonical)
    if include_extensions:
        ids.extend(extension)
    return ids


def install() -> None:
    """Replace the registry reader in every inventory module. Fails closed if a target is missing."""
    for module_name, attribute in PATCH_TARGETS:
        module = importlib.import_module(module_name)
        if not hasattr(module, attribute):
            raise CleanRegistryStateError(
                f"{module_name} no longer reads the registry through {attribute!r}; "
                "the defined-state mechanism must be re-targeted before the gates can measure"
            )
        vars(module)[attribute] = clean_list_registered_payload_schema_ids


def uninstalled_targets() -> list[str]:
    """Targets still reading the live registry (empty when the mechanism is in force)."""
    missing: list[str] = []
    for module_name, attribute in PATCH_TARGETS:
        module = importlib.import_module(module_name)
        if vars(module).get(attribute) is not clean_list_registered_payload_schema_ids:
            missing.append(f"{module_name}.{attribute}")
    return missing
