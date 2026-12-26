# © Artur Czarnecki. All rights reserved.

"""Deterministic tool chain specification (TOOL-ENG-20)."""

from __future__ import annotations

from typing import Union

from pydantic import BaseModel, Field, model_validator

USER_QUERY_SOURCE = "__user_query__"
ChainInputSource = Union[str, "FieldRef"]


class FieldRef(BaseModel):
    """Reference a field from a prior chain step output."""

    step: int = Field(ge=0)
    field: str = Field(min_length=1)


class ChainStep(BaseModel):
    """One tool invocation in a fixed pipeline."""

    tool_id: str = Field(min_length=1)
    step_id: str = ""
    input_mappings: dict[str, ChainInputSource] = Field(
        default_factory=dict,
        description="Input field name → literal, user query sentinel, or FieldRef.",
    )


class ToolChainSpec(BaseModel):
    """Ordered deterministic tool pipeline — no LLM between steps."""

    steps: list[ChainStep] = Field(min_length=1)

    @model_validator(mode="after")
    def _dependencies_point_backwards(self) -> ToolChainSpec:
        """A step may depend only on an earlier one, so the graph has no cycle or unknown step."""
        seen: set[str] = set()
        for index, step in enumerate(self.steps):
            if step.step_id:
                if step.step_id in seen:
                    raise ValueError(f"Duplicate chain step_id: {step.step_id}")
                seen.add(step.step_id)
            for name, source in step.input_mappings.items():
                if isinstance(source, FieldRef) and source.step >= index:
                    raise ValueError(
                        f"Chain step {index} field '{name}' depends on step {source.step}, which does not run before it"
                    )
        return self
