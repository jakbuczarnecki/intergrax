# © Artur Czarnecki. All rights reserved.

"""AHS-W3-03: rubric assessment inside a real search: objective binding and accounted consumption."""

from __future__ import annotations

import pytest
from intergrax.llm_adapters.base.usage_log import LLMAdapterUsageLog
from intergrax.runtime.adaptive.agent_design_search.multi_criteria import (
    CriterionPreference,
    SelectionCriterion,
    SelectionPolicy,
)
from intergrax.runtime.adaptive.agent_design_search.rubric_assessment import (
    LabRubricAssessor,
    Rubric,
    RubricCriterion,
)
from intergrax.runtime.adaptive.agent_design_search.search_controller import AdasSelectionSettings
from intergrax.runtime.execution.budget.aggregate_accounting import ConsumptionKind, ModelUsage
from tests.integration.runtime.adaptive.agent_design_search.test_ahs_xp_02_production_accounting import (
    _seam,  # noqa: F401 - autouse fixture of the shared seam
    _search,
    _UsageHost,
)

pytestmark = pytest.mark.integration


class _ModelAssessor(LabRubricAssessor):
    """LAB assessor that reports an accounted model call for the model it names."""

    def __init__(self, model: str) -> None:
        super().__init__()
        self._model = model

    def drain_model_usages(self) -> tuple[ModelUsage, ...]:
        return (ModelUsage(self._model, 200, 50),)


def _settings(objective_id: str, assessor: LabRubricAssessor) -> AdasSelectionSettings:
    return AdasSelectionSettings(
        policy=SelectionPolicy(priority=(CriterionPreference(criterion=SelectionCriterion.QUALITY),)),
        blinding_salt=b"lab-blinding-salt-0123456789",
        assessor=assessor,
        rubric=Rubric(
            rubric_id="r",
            revision="1",
            objective_id=objective_id,
            criteria=(RubricCriterion(criterion_id="c", description="answer"),),
        ),
    )


@pytest.mark.asyncio
async def test_rubric_bound_to_another_objective_fails_the_evaluation() -> None:
    host = _UsageHost(LLMAdapterUsageLog())
    controller, objective, _, _ = _search(host)
    controller._selection = _settings("another-objective", LabRubricAssessor())

    result = await controller.run(objective)

    assert result.status == "failed"


@pytest.mark.asyncio
async def test_priced_assessment_consumption_is_in_the_aggregate() -> None:
    host = _UsageHost(LLMAdapterUsageLog())
    controller, objective, owner, scope = _search(host)
    controller._selection = _settings(objective.objective_id, _ModelAssessor("lab-model-aux"))

    result = await controller.run(objective)

    assert result.status == "completed"
    assert owner.aggregate(scope).model_calls_by_kind[ConsumptionKind.ASSESSMENT_CALL] == 1
    assert owner.read_usage(scope).tokens == 3000 + 250
    assert owner.verify(scope).ok


@pytest.mark.asyncio
async def test_unpriced_assessment_cost_stays_unknown_never_zero() -> None:
    host = _UsageHost(LLMAdapterUsageLog())
    controller, objective, owner, scope = _search(host)
    controller._selection = _settings(objective.objective_id, _ModelAssessor("model-without-price"))

    await controller.run(objective)

    record = next(r for r in owner.records(scope) if r.kind is ConsumptionKind.ASSESSMENT_CALL)
    assert record.tokens == 250
    assert record.monetary is None
    assert owner.read_usage(scope).monetary is None
