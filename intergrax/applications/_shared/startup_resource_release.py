# © Artur Czarnecki. All rights reserved.

"""Release resources built during a host construction when that construction fails (T-IGX-320-A).

A harness host runtime owns non-daemon threads (the dependency admission boundary). A host
factory that builds the runtime and then fails before its ASGI lifespan owns it leaves nothing
to close it, and the process never exits. A factory decorated with
:func:`releases_resources_on_startup_failure` opens a scope; every resource registered inside
the scope through :func:`register_startup_failure_release` is released if the factory raises.
On success the registrations move to the enclosing scope (if any), and the lifespan owns them.
"""

from __future__ import annotations

import functools
from collections.abc import Callable
from contextvars import ContextVar

__all__ = [
    "register_startup_failure_release",
    "releases_resources_on_startup_failure",
]

_active_scope: ContextVar[list[Callable[[], None]] | None] = ContextVar(
    "intergrax_startup_failure_release_scope",
    default=None,
)


def register_startup_failure_release(release: Callable[[], None]) -> None:
    """Register ``release`` with the innermost active scope; no-op outside any scope."""
    scope = _active_scope.get()
    if scope is not None:
        scope.append(release)


def releases_resources_on_startup_failure[**P, R](factory: Callable[P, R]) -> Callable[P, R]:
    """Run registered releases (newest first) when ``factory`` raises; the failure is preserved."""

    @functools.wraps(factory)
    def _wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
        parent = _active_scope.get()
        scope: list[Callable[[], None]] = []
        token = _active_scope.set(scope)
        try:
            result = factory(*args, **kwargs)
        except BaseException as startup_exc:
            _active_scope.reset(token)
            _release_all(scope, startup_exc)
            raise
        _active_scope.reset(token)
        if parent is not None:
            parent.extend(scope)
        return result

    return _wrapper


def _release_all(scope: list[Callable[[], None]], startup_exc: BaseException) -> None:
    cleanup_errors: list[BaseException] = []
    for release in reversed(scope):
        try:
            release()
        except BaseException as exc:
            cleanup_errors.append(exc)
    scope.clear()
    if cleanup_errors:
        from intergrax.applications._shared.process_lifecycle_resource_cleanup import (
            raise_primary_with_cleanup_errors,
        )

        raise_primary_with_cleanup_errors(
            startup_exc,
            cleanup_errors,
            message="host startup failed; errors while releasing resources built before the failure",
        )
