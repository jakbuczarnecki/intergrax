# © Artur Czarnecki. All rights reserved.

"""Typed fail-closed refusals of the L2 sandbox runner; no result record exists when one is raised.

Admission refusals run nothing. A tree that changes during the run refuses the result.
"""

from __future__ import annotations


class ExecutionRefused(ValueError):
    """The run was refused; ``code`` is stable."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code


class CodedSandboxFailure:
    """A failure of a sandbox runtime that states its stable codes, never text or content.

    A mixin, so the failure keeps the type the runner reads its case status from.
    """

    code: str
    #: The platform's own code of the failure; empty where it gave none.
    detail_code: str = ""


class TenantScopeRefused(ExecutionRefused):
    """A record, request or runtime belongs to another tenant, workspace or scenario."""


class DigestRefused(ExecutionRefused):
    """Blueprint, plan or package tree is not the content that was bound."""


class RunApprovalRefused(ExecutionRefused):
    """No valid blueprint approval of this exact blueprint."""


class SandboxProfileRefused(ExecutionRefused):
    """The run would leave the L2 sandbox (authority, environment, egress or budget)."""


class SafetyGateRefused(ExecutionRefused):
    """The safety gates gave no passing verdict for this exact package tree."""


class PackageRefused(ExecutionRefused):
    """The package tree or its result label is not admissible."""


class RunRecordRefused(ExecutionRefused):
    """A run is not the recorded one, or cannot be recorded once."""
