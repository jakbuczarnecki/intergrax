# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Runtime guard: a background handler declared without external side effects has no egress.

``mark_background_task_without_external_side_effects`` is a declaration; this guard makes it
enforceable at the platform's outbound HTTP seam. The refusal is scoped to the invoking
context (``ContextVar``), so it covers the handler call and the code it runs in that context.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

_egress_refused: ContextVar[bool] = ContextVar("intergrax_background_egress_refused", default=False)


class BackgroundEgressRefusedError(PermissionError):
    """Outbound egress attempted by a handler declared without external side effects."""


@contextmanager
def refuse_outbound_egress() -> Iterator[None]:
    token = _egress_refused.set(True)
    try:
        yield
    finally:
        _egress_refused.reset(token)


def assert_outbound_egress_permitted(destination: str) -> None:
    if _egress_refused.get():
        raise BackgroundEgressRefusedError(
            f"handler declared without external side effects attempted outbound egress to {destination!r}",
        )


__all__ = [
    "BackgroundEgressRefusedError",
    "assert_outbound_egress_permitted",
    "refuse_outbound_egress",
]
