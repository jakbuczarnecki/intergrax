# © Artur Czarnecki. All rights reserved.

"""Decided approval rules (OD-SFX-17, OD-SFX-18; both decided 2026-12-13).

Contracts enforce what one record can express; the service layer enforces the rest
from these values.
"""

from __future__ import annotations

from typing import Final

#: OD-SFX-17: any door may record an approval, only with a human-attributable principal.
APPROVER_ACTOR_KIND: Final = "HUMAN"
#: OD-SFX-17: API-key callers stay at L0 and L1.
API_KEY_MAX_AUTHORITY_LEVEL: Final = "L1"
#: OD-SFX-18: self-approval is forbidden on gated transitions.
SELF_APPROVAL_ALLOWED: Final = False
#: OD-SFX-18: dossier export needs its own human decision of this approval kind.
DOSSIER_EXPORT_APPROVAL_KIND: Final = "DOSSIER_EXPORT"
