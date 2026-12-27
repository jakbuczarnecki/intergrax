# © Artur Czarnecki. All rights reserved.

"""Independent business evaluation of one L2 run and its verdict, CON-R2-05 (SFS-W2-07)."""

from .contracts import (
    CaseEvaluation,
    CriterionVerdict,
    ScenarioEvaluationReport,
    ScenarioEvaluationVerdict,
)
from .errors import (
    EvaluationError,
    EvaluationInputError,
    EvaluationMismatchError,
    EvaluationScopeError,
)
from .evaluator import EvaluationInputs, evaluate_run, overall_result
from .ports import RunObservation, RunUnderEvaluation
from .service import (
    REPORT_KIND,
    VERDICT_KIND,
    EvaluationRequest,
    PersistedEvaluation,
    ScenarioEvaluationService,
    evaluation_artifact_id,
)

__all__ = [
    "REPORT_KIND",
    "VERDICT_KIND",
    "CaseEvaluation",
    "CriterionVerdict",
    "EvaluationError",
    "EvaluationInputError",
    "EvaluationInputs",
    "EvaluationMismatchError",
    "EvaluationRequest",
    "EvaluationScopeError",
    "PersistedEvaluation",
    "RunObservation",
    "RunUnderEvaluation",
    "ScenarioEvaluationReport",
    "ScenarioEvaluationService",
    "ScenarioEvaluationVerdict",
    "evaluate_run",
    "evaluation_artifact_id",
    "overall_result",
]
