# © Artur Czarnecki. All rights reserved.

"""Map a hosted supervisor result to a process exit status (a failed hosted run must not exit 0)."""

from __future__ import annotations

from intergrax.hosting import HostedApplicationExitKind, HostedApplicationSupervisorResult


def hosted_run_exit_code(result: HostedApplicationSupervisorResult) -> int:
    """0 only for a clean stop; instance conflict is 2; any other exit or exhausted restarts is 1."""
    kind = result.final_exit.exit_kind
    if kind is HostedApplicationExitKind.INSTANCE_CONFLICT:
        return 2
    if result.restart_exhausted or kind is not HostedApplicationExitKind.CLEAN_STOP:
        return 1
    return 0


def raise_on_failed_hosted_run(result: HostedApplicationSupervisorResult) -> None:
    """Raise ``SystemExit`` with a non-zero code unless the hosted run ended in a clean stop."""
    code = hosted_run_exit_code(result)
    if code != 0:
        raise SystemExit(code)


__all__ = ["hosted_run_exit_code", "raise_on_failed_hosted_run"]
