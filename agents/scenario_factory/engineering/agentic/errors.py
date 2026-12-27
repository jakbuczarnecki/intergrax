# © Artur Czarnecki. All rights reserved.

"""Typed refusals of the ``AGENTIC_ENGINEERING`` adapter."""

from __future__ import annotations

from ..errors import EngineeringHandoffError


class AgenticEngineeringDisabled(EngineeringHandoffError):
    """The mode is off, or no SEF-X client was supplied."""

    code = "sfx.engineering.agentic_disabled"


class SubmitRefused(EngineeringHandoffError):
    """No human-attributable evidence for this submit (HO-2, OD-SFX-17)."""

    code = "sfx.engineering.submit_refused"


class DelegatedSubmitRefused(SubmitRefused):
    code = "sfx.engineering.delegated_submit_refused"


class HumanSubmitRequired(EngineeringHandoffError):
    """No job is recorded for this draft; only an explicit human submit creates one."""

    code = "sfx.engineering.human_submit_required"


class DraftRefused(EngineeringHandoffError):
    """The draft is not the one derived from the approved records."""

    code = "sfx.engineering.draft_refused"


class SubmissionInFlight(EngineeringHandoffError):
    """Another holder owns the submission claim; retry later, nothing was sent."""

    code = "sfx.engineering.submission_in_flight"


class SubmissionConflict(EngineeringHandoffError):
    """The ledger or SEF-X answered with a record that does not belong to this draft."""

    code = "sfx.engineering.submission_conflict"


class LedgerRefused(EngineeringHandoffError):
    """The submission ledger cannot give its guarantee for this store, input or row."""

    code = "sfx.engineering.ledger_refused"
