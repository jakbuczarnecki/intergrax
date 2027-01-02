# © Artur Czarnecki. All rights reserved.

"""Proposal package: one readable basis for a decision of the customer (SFP-S8-08)."""

from __future__ import annotations

from .approval import ProposalApprovalService
from .commitment import require_no_commitment
from .contracts import Detail, ProposalApprovalRef, ProposalPackage, ProposalPart, ProposalStatement
from .export import ProposalExport, ProposalExportService
from .render import render_proposal_package
from .service import ProposalPackageService

__all__ = [
    "Detail",
    "ProposalApprovalRef",
    "ProposalApprovalService",
    "ProposalExport",
    "ProposalExportService",
    "ProposalPackage",
    "ProposalPackageService",
    "ProposalPart",
    "ProposalStatement",
    "render_proposal_package",
    "require_no_commitment",
]
