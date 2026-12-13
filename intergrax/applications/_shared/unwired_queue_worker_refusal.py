# © Artur Czarnecki. All rights reserved.

"""Refusal of ``include_queue_worker`` by hosts that wire no queue worker (AFS-W3-23-P3)."""

from __future__ import annotations


class UnwiredQueueWorkerConfigurationError(ValueError):
    """``include_queue_worker`` is set in a host that composes no queue worker."""


def refuse_unwired_queue_worker(
    *, host: str, setting_env: str, include_queue_worker: bool, production_mode: bool
) -> None:
    """Raise in the strict composition when the request for a queue worker would be ignored silently."""
    if production_mode and include_queue_worker:
        raise UnwiredQueueWorkerConfigurationError(
            f"{setting_env}=true is not supported: no queue worker is wired in the {host} host; "
            f"unset {setting_env} or set it to false"
        )


__all__ = ["UnwiredQueueWorkerConfigurationError", "refuse_unwired_queue_worker"]
