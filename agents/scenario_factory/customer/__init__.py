# © Artur Czarnecki. All rights reserved.

"""Opening and closing a customer (SFP-S13-08)."""

from __future__ import annotations

from .access import CustomerAccess
from .approval import CustomerClosureApprovalService
from .closing import ClosingResult, CustomerClosing
from .contracts import (
    CustomerClosureApprovalRef,
    CustomerClosureProgress,
    CustomerClosureProof,
    CustomerClosureRequest,
    CustomerLimits,
    CustomerMember,
    CustomerOrder,
    CustomerProfile,
)
from .errors import CustomerRefused
from .files import CustomerFiles
from .opening import CustomerOpening

__all__ = [
    "ClosingResult",
    "CustomerAccess",
    "CustomerClosing",
    "CustomerClosureApprovalRef",
    "CustomerClosureApprovalService",
    "CustomerClosureProgress",
    "CustomerClosureProof",
    "CustomerClosureRequest",
    "CustomerFiles",
    "CustomerLimits",
    "CustomerMember",
    "CustomerOpening",
    "CustomerOrder",
    "CustomerProfile",
    "CustomerRefused",
]
