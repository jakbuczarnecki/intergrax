# © Artur Czarnecki. All rights reserved.

"""Leaf cooperative-cancellation primitives with no runtime dependencies.

Provider adapters need these during import, so this module must not import
``intergrax.runtime`` (that closes an import cycle through the cancellation package).
"""

from __future__ import annotations

import time
from collections.abc import Callable

__all__ = ["CooperativeCancellationAbort", "cooperative_delay_seconds"]


class CooperativeCancellationAbort(BaseException):
    """Blocking retry/backoff aborted after cooperative cancellation was requested."""


def cooperative_delay_seconds(
    delay_seconds: float,
    *,
    should_abort: Callable[[], bool] | None = None,
    poll_interval_seconds: float = 0.05,
) -> None:
    """Sleep up to ``delay_seconds``; raise when ``should_abort`` becomes true."""
    if delay_seconds <= 0:
        if should_abort is not None and should_abort():
            raise CooperativeCancellationAbort()
        return
    if should_abort is None:
        time.sleep(delay_seconds)
        return
    deadline = time.monotonic() + delay_seconds
    while time.monotonic() < deadline:
        if should_abort():
            raise CooperativeCancellationAbort()
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        time.sleep(min(poll_interval_seconds, remaining))
    if should_abort is not None and should_abort():
        raise CooperativeCancellationAbort()
