# © Artur Czarnecki. All rights reserved.

"""Tool selection diagnostic payloads (TOOL-ENG-32)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from intergrax.runtime.nexus.tracing.trace_models import DiagnosticPayload


@dataclass(frozen=True)
class ToolSelectionCandidateDiagV1:
    tool_id: str
    score: float | None = None
    eligibility: str | None = None
    selection: str | None = None
    reason: str | None = None
    rank: int | None = None
    admission: str | None = None
    version: str | None = None
    namespace: str | None = None
    provider_release: dict[str, str] | None = None

    def to_dict(self) -> dict[str, Any]:
        """Unset fields are omitted."""
        return {key: value for key, value in asdict(self).items() if value is not None}


@dataclass(frozen=True)
class ToolSelectionDiagV1(DiagnosticPayload):
    strategy_id: str
    selection_mode: str
    candidate_tool_ids: list[str]
    candidates: list[ToolSelectionCandidateDiagV1]
    ops: str = "tool_selection"
    run_id: str | None = None
    ranking_dependency: str | None = None
    abstention_reason: str | None = None

    def redact(self) -> ToolSelectionDiagV1:
        return self

    @classmethod
    def schema_id(cls) -> str:
        return "intergrax.diag.tools.selection"

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "strategy_id": self.strategy_id,
            "selection_mode": self.selection_mode,
            "candidate_tool_ids": list(self.candidate_tool_ids),
            "candidates": [item.to_dict() for item in self.candidates],
            "ops": self.ops,
            "run_id": self.run_id,
            "ranking_dependency": self.ranking_dependency,
            "abstention_reason": self.abstention_reason,
        }
        return {key: value for key, value in payload.items() if value is not None}
