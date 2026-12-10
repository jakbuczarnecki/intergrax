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


def child_env(extra: Mapping[str, str] | None = None, *, base: Mapping[str, str] | None = None) -> dict[str, str]:
    """Copy of ``base`` (default: the process environment) plus ``extra``, carrying the checkpoint marker."""
    merged = dict(os.environ if base is None else base)
    if extra:
        merged.update(extra)
    merged[CHECKPOINT_ENV] = "launcher"
    return merged
