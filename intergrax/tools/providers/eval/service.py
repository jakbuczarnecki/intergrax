# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

from __future__ import annotations

import json
from dataclasses import replace

from intergrax.runtime.architecture.online_evaluation_models import OnlineEvaluationMode, OnlineEvaluationObservation
from intergrax.runtime.architecture.online_evaluation_registry import (
    FileOnlineEvaluationRegistry,
    InMemoryOnlineEvaluationRegistry,
    TenantScopedOnlineEvaluationRegistry,
)
from intergrax.tools.providers.eval.contracts import (
    EvalCompareReleasesInput,
    EvalCompareReleasesOutput,
    EvalExportObservationsInput,
    EvalExportObservationsOutput,
    EvalListObservationsInput,
    EvalListObservationsOutput,
    EvalObservationOutput,
    EvalRecordObservationInput,
    EvalRecordObservationOutput,
    EvalSummarizeReleaseInput,
    EvalSummarizeReleaseOutput,
)
from intergrax.tools.providers.storage.service import TenantScopeRequiredError
from intergrax.tools.registry.runtime_bindings import OnlineEvaluationRegistryBinding
from intergrax.tools.registry.tenant_binding import require_run_tenant
from intergrax.tools.registry.wiring import ToolWiringContext

EVAL_RECORD_OBSERVATION_TOOL_ID = "eval.record_observation"
EVAL_LIST_OBSERVATIONS_TOOL_ID = "eval.list_observations"
EVAL_SUMMARIZE_RELEASE_TOOL_ID = "eval.summarize_release"
EVAL_COMPARE_RELEASES_TOOL_ID = "eval.compare_releases"
EVAL_EXPORT_OBSERVATIONS_TOOL_ID = "eval.export_observations"


def _require_eval_registry(ctx: ToolWiringContext) -> OnlineEvaluationRegistryBinding:
    registry = ctx.evaluation_registry
    if registry is None:
        raise RuntimeError("evaluation_registry_not_configured")
    return registry


def _append_eval_observation(
    ctx: ToolWiringContext,
    *,
    record: bool,
    observation_id: str,
    run_id: str | None,
    agent_id: str | None,
    scenario_id: str,
    mode: str,
    passed: bool,
    score: float,
    candidate_profile_version_id: str | None,
) -> bool:
    """Append eval tool result to evaluation registry when requested."""
    if not record:
        return False
    if not run_id or not agent_id:
        raise RuntimeError("eval_observation_requires_run_id_and_agent_id")
    observation = OnlineEvaluationObservation(
        observation_id=observation_id.strip(),
        run_id=run_id.strip(),
        agent_id=agent_id.strip(),
        mode=OnlineEvaluationMode(mode),
        scenario_id=scenario_id.strip(),
        passed=passed,
        score=score,
        candidate_profile_version_id=candidate_profile_version_id,
    )
    _require_eval_registry(ctx).append(observation)
    return True


def _observation_output(item: OnlineEvaluationObservation) -> EvalObservationOutput:
    return EvalObservationOutput(
        observation_id=item.observation_id,
        run_id=item.run_id,
        agent_id=item.agent_id,
        mode=item.mode.value,
        scenario_id=item.scenario_id,
        passed=item.passed,
        score=item.score,
        candidate_profile_version_id=item.candidate_profile_version_id,
        recorded_at=item.recorded_at.isoformat(),
    )


def eval_record_observation(
    ctx: ToolWiringContext,
    params: EvalRecordObservationInput,
) -> EvalRecordObservationOutput:
    observation = OnlineEvaluationObservation(
        observation_id=params.observation_id.strip(),
        run_id=params.run_id.strip(),
        agent_id=params.agent_id.strip(),
        mode=OnlineEvaluationMode(params.mode),
        scenario_id=params.scenario_id.strip(),
        passed=params.passed,
        score=params.score,
        candidate_profile_version_id=params.candidate_profile_version_id,
    )
    _require_eval_registry(ctx).append(observation)
    return EvalRecordObservationOutput(recorded=True, observation_id=observation.observation_id)


def eval_list_observations(ctx: ToolWiringContext, params: EvalListObservationsInput) -> EvalListObservationsOutput:
    raw = _require_eval_registry(ctx).list_observations()
    observations: list[EvalObservationOutput] = []
    for item in raw[: params.limit]:
        if not isinstance(item, OnlineEvaluationObservation):
            continue
        observations.append(_observation_output(item))
    passed_count = sum(1 for item in observations if item.passed)
    total = len(observations)
    pass_rate = float(passed_count) / float(total) if total else 0.0
    average_score = sum(item.score for item in observations) / float(total) if total else 0.0
    return EvalListObservationsOutput(
        observations=observations,
        total=total,
        pass_rate=pass_rate,
        average_score=average_score,
    )


def eval_summarize_release(ctx: ToolWiringContext, params: EvalSummarizeReleaseInput) -> EvalSummarizeReleaseOutput:
    release_id = params.release_id.strip()
    raw = _require_eval_registry(ctx).list_observations()
    matched: list[OnlineEvaluationObservation] = []
    for item in raw:
        if not isinstance(item, OnlineEvaluationObservation):
            continue
        if item.scenario_id.startswith(release_id) or item.run_id.startswith(release_id):
            matched.append(item)
    if not matched:
        matched = [item for item in raw if isinstance(item, OnlineEvaluationObservation)]
    observations = [_observation_output(item) for item in matched]
    passed_count = sum(1 for item in observations if item.passed)
    total = len(observations)
    pass_rate = float(passed_count) / float(total) if total else 0.0
    average_score = sum(item.score for item in observations) / float(total) if total else 0.0
    return EvalSummarizeReleaseOutput(
        release_id=release_id,
        observation_count=total,
        pass_rate=pass_rate,
        average_score=average_score,
        passed_count=passed_count,
        failed_count=total - passed_count,
    )


def _release_summary(
    ctx: ToolWiringContext,
    release_id: str,
) -> EvalSummarizeReleaseOutput:
    return eval_summarize_release(ctx, EvalSummarizeReleaseInput(release_id=release_id))


def eval_compare_releases(
    ctx: ToolWiringContext,
    params: EvalCompareReleasesInput,
) -> EvalCompareReleasesOutput:
    baseline_id = params.baseline_release_id.strip()
    candidate_id = params.candidate_release_id.strip()
    baseline = _release_summary(ctx, baseline_id)
    candidate = _release_summary(ctx, candidate_id)
    pass_rate_delta = candidate.pass_rate - baseline.pass_rate
    score_delta = candidate.average_score - baseline.average_score
    candidate_better = pass_rate_delta > 0.0 or (pass_rate_delta == 0.0 and score_delta > 0.0)
    return EvalCompareReleasesOutput(
        baseline_release_id=baseline_id,
        candidate_release_id=candidate_id,
        baseline_observation_count=baseline.observation_count,
        candidate_observation_count=candidate.observation_count,
        baseline_pass_rate=baseline.pass_rate,
        candidate_pass_rate=candidate.pass_rate,
        pass_rate_delta=pass_rate_delta,
        baseline_average_score=baseline.average_score,
        candidate_average_score=candidate.average_score,
        score_delta=score_delta,
        candidate_better=candidate_better,
    )


def eval_export_observations(
    ctx: ToolWiringContext,
    params: EvalExportObservationsInput,
) -> EvalExportObservationsOutput:
    raw = _require_eval_registry(ctx).list_observations()
    observations: list[dict[str, object]] = []
    for item in raw[: params.limit]:
        if not isinstance(item, OnlineEvaluationObservation):
            continue
        observations.append(_observation_output(item).model_dump())
    payload = {"observations": observations, "total": len(observations)}
    return EvalExportObservationsOutput(
        exported=True,
        observation_count=len(observations),
        export_json=json.dumps(payload, sort_keys=True),
    )


def scope_eval_registry_to_run(ctx: ToolWiringContext) -> ToolWiringContext:
    """Context whose evaluation registry only writes and reads the run tenant's observations."""
    tenant_id = require_run_tenant(ctx, "")
    registry = ctx.evaluation_registry
    if registry is None:
        return ctx
    if isinstance(registry, TenantScopedOnlineEvaluationRegistry):
        if registry.tenant_id != tenant_id:
            raise TenantScopeRequiredError("evaluation registry is bound to another tenant")
        return ctx
    if isinstance(registry, (InMemoryOnlineEvaluationRegistry, FileOnlineEvaluationRegistry)):
        return replace(ctx, evaluation_registry=TenantScopedOnlineEvaluationRegistry(registry, tenant_id))
    raise TenantScopeRequiredError("evaluation registry cannot be scoped to the run tenant")


def eval_record_observation_for_run(
    ctx: ToolWiringContext, params: EvalRecordObservationInput
) -> EvalRecordObservationOutput:
    """Catalog entry point: observations are confined to the run tenant."""
    return eval_record_observation(scope_eval_registry_to_run(ctx), params)


def eval_list_observations_for_run(
    ctx: ToolWiringContext, params: EvalListObservationsInput
) -> EvalListObservationsOutput:
    """Catalog entry point: observations are confined to the run tenant."""
    return eval_list_observations(scope_eval_registry_to_run(ctx), params)


def eval_summarize_release_for_run(
    ctx: ToolWiringContext, params: EvalSummarizeReleaseInput
) -> EvalSummarizeReleaseOutput:
    """Catalog entry point: observations are confined to the run tenant."""
    return eval_summarize_release(scope_eval_registry_to_run(ctx), params)


def eval_compare_releases_for_run(
    ctx: ToolWiringContext, params: EvalCompareReleasesInput
) -> EvalCompareReleasesOutput:
    """Catalog entry point: observations are confined to the run tenant."""
    return eval_compare_releases(scope_eval_registry_to_run(ctx), params)


def eval_export_observations_for_run(
    ctx: ToolWiringContext, params: EvalExportObservationsInput
) -> EvalExportObservationsOutput:
    """Catalog entry point: observations are confined to the run tenant."""
    return eval_export_observations(scope_eval_registry_to_run(ctx), params)
