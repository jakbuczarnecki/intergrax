# © Artur Czarnecki. All rights reserved.

"""Deprecation path for the pre-context ``get_steps()`` signature (KR-15, AFS-W3-22)."""

from __future__ import annotations

import warnings

import pytest
from intergrax.contracts.agent_step import AgentStep
from intergrax.contracts.evaluation_contracts import (
    EvalScenarioStepSignatureError,
    resolve_eval_scenario_steps,
)

pytestmark = pytest.mark.unit

_STEP = AgentStep(step_id="s1", step_name="s1", step_index=0, trace_label="t", allowed_tools=[])


class _LegacyAgent:
    def get_steps(self) -> list[AgentStep]:
        return [_STEP]


class _CanonicalAgent:
    def get_steps(self, context: object) -> list[AgentStep]:
        return [_STEP]


class _TwoArgAgent:
    def get_steps(self, context: object, extra: object) -> list[AgentStep]:
        return [_STEP]


class _EmptyLegacyAgent:
    def get_steps(self) -> list[AgentStep]:
        return []


def test_legacy_signature_works_and_warns() -> None:
    with pytest.warns(DeprecationWarning, match="without a context argument"):
        steps = resolve_eval_scenario_steps(_LegacyAgent(), object())  # type: ignore[arg-type]
    assert steps == (_STEP,)


def test_canonical_signature_does_not_warn() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        steps = resolve_eval_scenario_steps(_CanonicalAgent(), object())  # type: ignore[arg-type]
    assert steps == (_STEP,)


def test_more_than_one_context_argument_is_still_refused() -> None:
    with pytest.raises(EvalScenarioStepSignatureError):
        resolve_eval_scenario_steps(_TwoArgAgent(), object())  # type: ignore[arg-type]


def test_legacy_signature_still_requires_non_empty_steps() -> None:
    with pytest.warns(DeprecationWarning), pytest.raises(EvalScenarioStepSignatureError):
        resolve_eval_scenario_steps(_EmptyLegacyAgent(), object())  # type: ignore[arg-type]
