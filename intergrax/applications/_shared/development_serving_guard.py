# © Artur Czarnecki. All rights reserved.

"""Refusal of strict profiles by development and example serving entrypoints (A4-040, EDER-F-0149).

Development and example entrypoints serve through a direct ``uvicorn.run``, which has none of the
hosted runtime invariants (lifecycle, startup failure release, shutdown budget, active work drain).
A strict profile must not be served that way: the entrypoint refuses instead of serving.
"""

from __future__ import annotations

from intergrax.contracts.execution_mode import ExecutionMode


class DevelopmentServingRefusedError(RuntimeError):
    """A development or example entrypoint was asked to serve a strict profile."""


def refuse_strict_development_serving(*, entrypoint: str, execution_mode: ExecutionMode) -> None:
    """Raise when ``execution_mode`` is strict; strict production serves through the hosted runner."""
    if execution_mode is ExecutionMode.STRICT:
        raise DevelopmentServingRefusedError(
            f"{entrypoint} is a development entrypoint with a direct uvicorn.run and cannot serve a "
            "STRICT profile; serve strict production through run_hosted_application "
            "(intergrax.applications._shared.hosted_asgi_serving.run_hosted_asgi_application)"
        )


__all__ = ["DevelopmentServingRefusedError", "refuse_strict_development_serving"]
