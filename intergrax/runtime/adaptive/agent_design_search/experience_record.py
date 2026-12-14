# © Artur Czarnecki. All rights reserved.

"""ADAS experience record (AHS-W4-01, roadmap section 7.4).

The record wraps the scoped :class:`AdasExperienceReference` (identity, provenance, lineage,
outcome and evidence references) with the remaining section 7.4 retained fields. Its identity is
the reference identity: the same source search, candidate and evidence in the same tenant give
the same ``experience_id``; another tenant or workspace gives another one. A record holds
references and short codes only, never payloads, and never grants execution permission.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime

from intergrax.runtime.adaptive.agent_design_search.experience_contracts import (
    AdasExperienceReference,
    ExperienceError,
)

_CODE = re.compile(r"[a-z0-9_.\-]{1,64}")
_REF = re.compile(r"[A-Za-z0-9_.:\-/]{1,200}")


class ExperienceRecordError(ExperienceError):
    """The experience record violates a roadmap section 7.4 constraint."""


def _codes(name: str, values: tuple[str, ...]) -> None:
    if not isinstance(values, tuple):
        raise ExperienceRecordError(f"{name} must be a tuple")
    for value in values:
        if not isinstance(value, str) or not _CODE.fullmatch(value):
            raise ExperienceRecordError(f"{name} entries must be short codes")


@dataclass(frozen=True, slots=True)
class AdasExperienceRecord:
    """Roadmap 7.4: scope, task class and domain, versions, strategy and change, conditions,
    outcome and evaluation references, failure modes, provenance, freshness, confidence,
    limitations, retention and deletion requirements."""

    reference: AdasExperienceReference
    strategy_id: str
    applicable_conditions: tuple[str, ...]
    failure_mode_codes: tuple[str, ...]
    provenance_refs: tuple[str, ...]
    fresh_until: datetime
    confidence: float
    limitation_codes: tuple[str, ...]
    retention_days: int
    deletion_requirement: str

    def __post_init__(self) -> None:
        if not isinstance(self.reference, AdasExperienceReference):
            raise ExperienceRecordError("reference must be an AdasExperienceReference")
        if not isinstance(self.strategy_id, str) or not _CODE.fullmatch(self.strategy_id):
            raise ExperienceRecordError("strategy_id must be a short code")
        if not isinstance(self.deletion_requirement, str) or not _CODE.fullmatch(self.deletion_requirement):
            raise ExperienceRecordError("deletion_requirement must be a short code")
        _codes("applicable_conditions", self.applicable_conditions)
        _codes("failure_mode_codes", self.failure_mode_codes)
        _codes("limitation_codes", self.limitation_codes)
        if not isinstance(self.provenance_refs, tuple) or not self.provenance_refs:
            raise ExperienceRecordError("provenance_refs must be a non-empty tuple")
        if any(not isinstance(ref, str) or not _REF.fullmatch(ref) for ref in self.provenance_refs):
            raise ExperienceRecordError("provenance_refs must be references, not payloads")
        if not isinstance(self.fresh_until, datetime):
            raise ExperienceRecordError("fresh_until must be a datetime")
        if type(self.confidence) is not float or not 0.0 <= self.confidence <= 1.0:
            raise ExperienceRecordError("confidence must be a float in [0, 1]")
        if type(self.retention_days) is not int or self.retention_days < 1:
            raise ExperienceRecordError("retention_days must be a positive int")
        if self.fresh_until.utcoffset() is None:
            raise ExperienceRecordError("fresh_until must be timezone-aware")
        if self.fresh_until <= self.reference.observed_at:
            raise ExperienceRecordError("fresh_until must be after observation")
        if not self.reference.tenant_id.strip() or not self.reference.workspace_id.strip():
            raise ExperienceRecordError("tenant and workspace scope are required")

    @property
    def experience_id(self) -> str:
        return self.reference.experience_id

    @property
    def tenant_id(self) -> str:
        return self.reference.tenant_id

    @property
    def workspace_id(self) -> str:
        return self.reference.workspace_id

    @property
    def task_class(self) -> str:
        return self.reference.task_class

    @property
    def grants_execution_permission(self) -> bool:
        return False
