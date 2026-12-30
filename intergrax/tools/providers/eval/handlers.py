# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

from __future__ import annotations

from intergrax.tools.core.run_tenant_handler import (
    RunTenantBoundToolHandler,
    RunTenantScopedToolHandler,
)
from intergrax.tools.providers.eval.contracts import (
    EvalCompareReleasesInput,
    EvalCompareReleasesOutput,
    EvalExportObservationsInput,
    EvalExportObservationsOutput,
    EvalJudgeInput,
    EvalJudgeOutput,
    EvalListObservationsInput,
    EvalListObservationsOutput,
    EvalRecordObservationInput,
    EvalRecordObservationOutput,
    EvalSummarizeReleaseInput,
    EvalSummarizeReleaseOutput,
    EvalTrajectoryInput,
    EvalTrajectoryOutput,
)
from intergrax.tools.providers.eval.judge import eval_judge_for_run
from intergrax.tools.providers.eval.service import (
    eval_compare_releases_for_run,
    eval_export_observations_for_run,
    eval_list_observations_for_run,
    eval_record_observation_for_run,
    eval_summarize_release_for_run,
)
from intergrax.tools.providers.eval.trajectory import eval_trajectory_for_run


class EvalRecordObservationHandler(RunTenantScopedToolHandler[EvalRecordObservationInput, EvalRecordObservationOutput]):
    _service = eval_record_observation_for_run


class EvalListObservationsHandler(RunTenantScopedToolHandler[EvalListObservationsInput, EvalListObservationsOutput]):
    _service = eval_list_observations_for_run


class EvalSummarizeReleaseHandler(RunTenantScopedToolHandler[EvalSummarizeReleaseInput, EvalSummarizeReleaseOutput]):
    _service = eval_summarize_release_for_run


class EvalCompareReleasesHandler(RunTenantScopedToolHandler[EvalCompareReleasesInput, EvalCompareReleasesOutput]):
    _service = eval_compare_releases_for_run


class EvalExportObservationsHandler(
    RunTenantScopedToolHandler[EvalExportObservationsInput, EvalExportObservationsOutput]
):
    _service = eval_export_observations_for_run


class EvalJudgeHandler(RunTenantScopedToolHandler[EvalJudgeInput, EvalJudgeOutput]):
    _service = eval_judge_for_run


class EvalTrajectoryHandler(RunTenantBoundToolHandler[EvalTrajectoryInput, EvalTrajectoryOutput]):
    _service = eval_trajectory_for_run
