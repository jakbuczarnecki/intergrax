# © Artur Czarnecki. All rights reserved.

"""Environment for the pytest child of a formal launcher (qualification, SDD evidence, enterprise audit).

A launcher is an agreed checkpoint: it runs the directories its manifest lists, and the root pytest hook must not
refuse them as a broad run (``testing_support/pytest_admission.py``). The launcher marks only the child environment
through this one helper; nothing is sniffed from the parent process, and the shell guard still denies an agent
typing the variable. Stdlib only, so every launcher can import it.
"""

from __future__ import annotations

import os
from collections.abc import Mapping

CHECKPOINT_ENV = "IGX_TEST_CHECKPOINT"
HEAVY_ENV = "IGX_OPERATOR_HEAVY_TESTS"

# The ONE table of environment variables that switch a test refusal or the machine-wide admission off, and who may
# set each. The shell guard denies an agent setting any of them (every assignment form, case-insensitively, whatever
# the command runs); the refusals read their exemptions through the helpers below. Adding a name anywhere else
# without a row here fails ``tests/unit/testing_support/test_launcher_checkpoint.py``.
PROTECTED_ENV: Mapping[str, str] = {
    "CI": "CI infrastructure, outside the agent session",
    HEAVY_ENV: "the Operator, in the process environment of the session",
    CHECKPOINT_ENV: "launchers, in the CHILD environment only (child_env)",
    "IGX_PYTEST_ADMISSION_SLOT": "the pytest admission plugin, for its own run",
    "IGX_PYTEST_ADMISSION": "the Operator (off switch of machine admission)",
}


def operator_or_ci(env: Mapping[str, str]) -> bool:
    """``CI`` is set or Operator mode (``IGX_OPERATOR_HEAVY_TESTS=1``): every broad run is allowed."""
    return bool(env.get("CI")) or env.get(HEAVY_ENV, "").strip() == "1"


def checkpoint_active(env: Mapping[str, str]) -> bool:
    """Operator mode, CI or an agreed checkpoint (a launcher or ``igx_gov prepush`` for its own run)."""
    return operator_or_ci(env) or bool(env.get(CHECKPOINT_ENV))


def child_env(extra: Mapping[str, str] | None = None, *, base: Mapping[str, str] | None = None) -> dict[str, str]:
    """Copy of ``base`` (default: the process environment) plus ``extra``, carrying the checkpoint marker."""
    merged = dict(os.environ if base is None else base)
    if extra:
        merged.update(extra)
    merged[CHECKPOINT_ENV] = "launcher"
    return merged
