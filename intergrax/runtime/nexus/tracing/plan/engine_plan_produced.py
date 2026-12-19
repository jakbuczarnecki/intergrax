# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.
# Use, modification, or distribution without written permission is prohibited.

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from intergrax.runtime.nexus.tracing.trace_models import DiagnosticPayload


@dataclass(frozen=True)
class PlannerEnginePlanProducedDiagV1(DiagnosticPayload):
    """
    Summary payload emitted when EnginePlanner produced an EnginePlan.
    """

    intent: str
    next_step: str | None

    def redact(self) -> PlannerEnginePlanProducedDiagV1:
        """
        This diagnostic payload contains only planner control metadata
        (no user content, no prompt fragments, no tool outputs).
        Therefore it is considered PII-safe.
        """
        return self

    @classmethod
    def schema_id(cls) -> str:
        return "intergrax.diag.planner.engine_plan_produced"

    def to_dict(self) -> dict[str, Any]:
        # Keep serialization stable and JSON-safe.
        return {
            "intent": self.intent,
            "next_step": self.next_step,
        }
