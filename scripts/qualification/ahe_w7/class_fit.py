# © Artur Czarnecki. All rights reserved.

"""Class-fit check of protocol section 1: every admitted configuration over the search partition.

It runs the search tasks on the canonical LAB path with the pinned model and grades them with the
campaign's evaluators. It is never a measured run: no journal, no budget of the campaign, no holdout,
and the record carries counts and latency only, no task content.
"""

from __future__ import annotations

from itertools import product

from intergrax.contracts.evaluation_contracts import (
    EvalDataset,
    EvalRevisionRef,
    EvalScenario,
    EvalSubjectOutput,
)
from intergrax.contracts.orchestration_enums import MergeStrategy
from intergrax.eval.typed_run import EvalRunProvenance, execute_eval_run
from intergrax.runtime.adaptive.agent_design_search.contracts import W2_ALLOWED_MAX_PARALLEL_NODES
from pydantic import JsonValue
from scripts.qualification.ahe_w7.campaign import (
    CampaignPort,
    Configuration,
    InfrastructureLost,
    TaskOutcome,
    TaskRequest,
    campaign_registry,
)
from scripts.qualification.ahe_w7.protocol import Arm, ModelSettings, task_class


def _run(port: CampaignPort, request: TaskRequest) -> TaskOutcome:
    try:
        return port.run_task(request)
    except InfrastructureLost:
        return TaskOutcome(
            output_text="",
            cost=None,
            latency_ms=None,
            tokens=None,
            error="infrastructure_lost",
            human_interventions=0,
        )


def run_class_fit(
    port: CampaignPort,
    *,
    tenant_id: str,
    model: ModelSettings,
    dataset: EvalDataset,
    token_ceiling: int,
    code_sha: str = "0" * 40,
) -> dict[str, JsonValue]:
    """``dataset`` is the search partition; the caller checks that against its pin."""
    results: list[dict[str, JsonValue]] = []
    for merge, width in product(MergeStrategy, (None, *W2_ALLOWED_MAX_PARALLEL_NODES)):
        if merge not in (MergeStrategy.CONCAT, MergeStrategy.LAST_WINS):
            continue
        baseline = merge is MergeStrategy.CONCAT and width is None
        configuration = None if baseline else Configuration(merge_strategy=merge.value, max_parallel_nodes=width)
        outcomes = {
            scenario.scenario_id: _run(
                port,
                TaskRequest(
                    arm=Arm.BASELINE,
                    seed=0,
                    attempt=1,
                    tenant_id=tenant_id,
                    scenario=scenario,
                    configuration=configuration,
                    model=model,
                    token_ceiling=token_ceiling,
                ),
            )
            for scenario in dataset.scenarios
        }

        def replay(scenario: EvalScenario, _seed: int, found=outcomes) -> EvalSubjectOutput:
            return EvalSubjectOutput(**found[scenario.scenario_id].model_dump(exclude={"human_interventions", "calls"}))

        agent, prompt, profile = port.revisions(Arm.BASELINE, configuration)
        successes = execute_eval_run(
            dataset=dataset,
            executor=replay,
            registry=campaign_registry(port),
            provenance=EvalRunProvenance(
                tenant_id=tenant_id,
                agent=agent,
                model=EvalRevisionRef(ref_id=model.model_id, revision=model.revision),
                prompt=prompt,
                profile=profile,
                code_sha=code_sha,
                seed=0,
            ),
        ).scenario_successes()
        for name in sorted({str(task_class(scenario)) for scenario in dataset.scenarios}):
            ids = [s.scenario_id for s in dataset.scenarios if str(task_class(s)) == name]
            latencies = [outcomes[i].latency_ms for i in ids]
            known = [value for value in latencies if value is not None]
            results.append(
                {
                    "task_class": name,
                    "merge_strategy": merge.value,
                    "max_parallel_nodes": width,
                    "tasks": len(ids),
                    "passed": sum(successes[i] for i in ids),
                    "errors": [*sorted({error for i in ids if (error := outcomes[i].error) is not None})],
                    "mean_latency_ms": sum(known) / len(known) if len(known) == len(ids) else None,
                }
            )
    rows: list[JsonValue] = [*results]
    return {
        "kind": "class_fit",
        "measured_run": False,
        "partition": "search",
        "dataset_digest": dataset.content_digest,
        "model_id": model.model_id,
        "model_revision": model.revision,
        "results": rows,
    }
