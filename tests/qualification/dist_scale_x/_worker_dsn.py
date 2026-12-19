# © Artur Czarnecki. All rights reserved.

"""Hand a PostgreSQL DSN to a child worker through its environment, never through argv (invariant I-7)."""

from __future__ import annotations

import os
from collections.abc import Mapping

from tests.qualification.dist_scale_x._p2_support import P2_POSTGRES_DSN_ENV

WORKER_DSN_ENV = P2_POSTGRES_DSN_ENV


def worker_env(dsn: str, base: Mapping[str, str] | None = None) -> dict[str, str]:
    """Return a child environment that carries the DSN (copy of ``base`` or of the current environment)."""
    env = dict(os.environ if base is None else base)
    env[WORKER_DSN_ENV] = dsn
    return env


def require_worker_dsn() -> str:
    """Read the DSN in the child; fail closed with a message that names the variable but never a value."""
    value = os.environ.get(WORKER_DSN_ENV, "").strip()
    if not value:
        raise SystemExit(f"worker requires the PostgreSQL DSN in the {WORKER_DSN_ENV} environment variable (not set)")
    return value
