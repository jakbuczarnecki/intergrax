# © Artur Czarnecki. All rights reserved.

"""Partition names of deployment state and the guard that turns an unreadable store into a refusal."""

from __future__ import annotations

from collections.abc import Callable

from ..persistence.scope import SfxScope
from .errors import DeploymentRefused


def partition_of(prefix: str, *parts: str) -> str:
    return f"{prefix}:" + ":".join(f"{len(part)}:{part}" for part in parts)


def suspension_partition(scope: SfxScope, scenario_id: str) -> str:
    return partition_of("sfx.suspension", scope.tenant_id, scope.workspace_id, scenario_id)


def readable[ResultT](call: Callable[[], ResultT]) -> ResultT:
    """A store that fails or holds damaged data means stop, never go on."""
    try:
        return call()
    except DeploymentRefused:
        raise
    except (OSError, RuntimeError, ValueError, KeyError, TypeError) as exc:
        raise DeploymentRefused(
            "sfx.suspension.state_unreadable",
            f"the suspension state cannot be read or written ({type(exc).__name__}); repair the store, then retry",
        ) from exc
