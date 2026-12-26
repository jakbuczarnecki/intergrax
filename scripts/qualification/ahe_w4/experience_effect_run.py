# © Artur Czarnecki. All rights reserved.

"""AHS-W4-04: searches of distinct tasks with and without experience retrieval, one command (LAB only).

Real composition: ``compose_lab_w2_search_controller``, the Memory-owned experience service, the
sealed archive, the real evaluator and journal, measured by ``ExperienceEffectMeter``. Only the
model is a deterministic double (``lab_model``). No live model, no spend.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import subprocess
import sys
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, cast

from intergrax.contracts.agent_run import RequestIdentity
from intergrax.contracts.canonical_payload_hash import stable_payload_hash
from intergrax.contracts.evaluation_contracts import (
    EvalDataset,
    EvalRevisionRef,
    EvalScenario,
    EvalSubject,
    EvaluatorKind,
    EvaluatorOutcome,
    EvaluatorOutcomeStatus,
)
from intergrax.contracts.execution_budget_ledger_port import ExecutionBudgetLedgerPort
from intergrax.contracts.execution_identity import mint_attempt_id, mint_execution_id, mint_run_id, mint_task_id
from intergrax.contracts.orchestration_enums import MergeStrategy
from intergrax.contracts.run_budget import RunBudget
from intergrax.eval.evaluators import EvaluatorRegistry
from intergrax.memory.contracts.experience_consent import ExperienceEnvironment
from intergrax.memory.contracts.trusted_experience import ExperiencePermission, ExperienceScope
from intergrax.memory.experience_consent_registry import InMemoryExperienceConsentRegistry
from intergrax.runtime.adaptive.agent_design_search.adaptive_stopping import AdasValueAssumptions
from intergrax.runtime.adaptive.agent_design_search.archive import InMemoryAgentDesignArchive
from intergrax.runtime.adaptive.agent_design_search.candidate_evaluator import AgentCandidateEvaluator
from intergrax.runtime.adaptive.agent_design_search.contracts import (
    AdasOperationalEnvelope,
    BaselineConfigurationRef,
    W2AgentDesignObjective,
)
from intergrax.runtime.adaptive.agent_design_search.experience_effect import (
    EffectStatus,
    ExperienceEffectMeter,
    ExperienceEffectResult,
)
from intergrax.runtime.adaptive.agent_design_search.experience_feedback import ArchiveSearchOutcomeReader
from intergrax.runtime.adaptive.agent_design_search.experiment_bridge import (
    AdasExperimentBridge,
    AdasRootExecutionOutcome,
)
from intergrax.runtime.adaptive.agent_design_search.hooks import AgentDesignHookDispatcher
from intergrax.runtime.adaptive.agent_design_search.lab_experience_composition import (
    LabExperienceComposition,
    LabPublicationConsent,
    build_lab_experience_service,
    compose_lab_experience,
    compose_lab_w2_search_controller,
)
from intergrax.runtime.adaptive.agent_design_search.search_budget_store import SQLiteAdasSearchBudgetStore
from intergrax.runtime.adaptive.agent_design_search.search_controller import AdasAdmissionContext
from intergrax.runtime.adaptive.agent_design_search.search_envelope import AdasPriceCostBound
from intergrax.runtime.adaptive.agent_design_search.selection_report import SQLiteSelectionReportStore
from intergrax.runtime.adaptive.agent_design_search.sqlite_aggregate_accounting import SQLiteAdasAggregateAccounting
from intergrax.runtime.adaptive.agent_design_search.sqlite_experience_usage_journal import (
    SQLiteExperienceUsageJournal,
)
from intergrax.runtime.adaptive.agent_design_search.sqlite_trial_journal import SQLiteAdasTrialJournal
from intergrax.runtime.adaptive.agent_design_search.stage_records import (
    AdasStageProtocol,
    SQLiteAdasStageRecordStore,
)
from intergrax.runtime.adaptive.agent_design_search.static_gate import AgentStaticGate, w2_configuration_digest
from intergrax.runtime.adaptive.agent_design_search.w2_settings import W2SearchIdentity, W2SearchSettings
from intergrax.runtime.adaptive.agent_design_search.w2_store import InMemoryW2Store, W2SearchResult
from intergrax.runtime.adaptive.contracts import ProfileArtifactType, ProfileVersionDraft, ProfileVersionStatus
from intergrax.runtime.adaptive.profile_version_store import InMemoryProfileVersionStore
from intergrax.runtime.events.event_bus import RuntimeEventBus
from intergrax.runtime.execution.budget.aggregate_accounting import ModelPrice, StaticPriceSource
from intergrax.runtime.execution.budget.ledger import InMemoryExecutionBudgetLedger
from scripts.qualification.ahe_w4 import lab_model

DESIGN_PATH = Path(__file__).with_name("design.v2.json")
#: The committed design. A changed design is a new version with a new file and a new pin. The result of
#: design.v1 is bound to the commit its record names and reproduces there, not on a later mechanism.
DESIGN_DIGEST = "sha256:3dd0918c4177cbdf664cdc235a98af4f106422be5f0aa819b54faeeea30f90b7"
DESIGN_SCHEMA = "ahs_w4_04_experience_effect_design.v1"
RESULT_SCHEMA = "ahs_w4_04_experience_effect_result.v1"
#: The Operator's recorded LAB-only consent this LAB composition refers to.
CONSENT_REF = "docs/project/maintainers/qualification/ahe_xp/AHS_XP_03_W7D7_LAB_CONSENT_RECORD.md"
DEFAULT_OUTPUT = Path(".tmp/proof/AHS-W4-04")

_TENANT = "lab-tenant-w4"
_WORKSPACE = "lab-ws-w4"
_IDENTITY = RequestIdentity(tenant_id=_TENANT, user_id="lab-w4-runner")
_SCOPE = ExperienceScope(_TENANT, _WORKSPACE)
_FEEDBACK_CALLER = "experience-feedback"
_MODEL = "lab-model"
_CODE_SHA = "0" * 40


class DesignRefused(RuntimeError):
    """The design on disk is not the committed one, or the environment is not LAB."""


def design_digest(design: Mapping[str, Any]) -> str:
    return stable_payload_hash(dict(design))


def load_committed_design(path: Path = DESIGN_PATH) -> dict[str, Any]:
    design = json.loads(path.read_text(encoding="utf-8"))
    found = design_digest(design)
    if found != DESIGN_DIGEST:
        raise DesignRefused(f"design digest {found} differs from the committed {DESIGN_DIGEST}")
    return design


def _require_lab() -> None:
    os.environ.setdefault("INTERGRAX_ADAS_LAB", "1")
    os.environ.setdefault("INTERGRAX_ENV", "dev")
    if os.environ["INTERGRAX_ADAS_LAB"] != "1" or os.environ["INTERGRAX_ENV"] != "dev":
        raise DesignRefused("this measurement runs in the LAB environment only")


class MarkerRule:
    """A required marker must appear in the output; a forbidden one must not."""

    kind = EvaluatorKind.DETERMINISTIC
    evaluator_id = "lab.marker_presence"

    def evaluate(self, subject: EvalSubject) -> EvaluatorOutcome | None:
        expected = subject.scenario.expected
        forbidden = expected.get("forbidden")
        if forbidden is not None:
            passed = str(forbidden) not in subject.output.output_text.split()
            reason = f"forbidden:{forbidden}"
        else:
            passed = str(expected["marker"]) in subject.output.output_text.split()
            reason = f"missing:{expected['marker']}"
        return EvaluatorOutcome(
            evaluator_id=self.evaluator_id,
            kind=self.kind,
            scenario_id=subject.scenario.scenario_id,
            status=EvaluatorOutcomeStatus.PASSED if passed else EvaluatorOutcomeStatus.FAILED,
            score=1.0 if passed else 0.0,
            reasons=() if passed else (reason,),
        )


def task_dataset(task_id: str) -> EvalDataset:
    payload = {"task_input": lab_model.task_input_for(task_id)}

    def scenario(name: str, expected: dict[str, str], *risk_tags: str) -> EvalScenario:
        return EvalScenario(
            scenario_id=f"{task_id}-{name}", input_payload=payload, expected=expected, risk_tags=risk_tags
        )

    return EvalDataset(
        dataset_id=f"lab-merge-{task_id}",
        version="1",
        scenarios=(
            *(scenario(name, {"marker": lab_model.marker(task_id, name)}) for name in ("core", lab_model.QUALITY)),
            scenario("negative", {"forbidden": lab_model.FORBIDDEN_NEGATIVE}, "negative"),
            scenario("adversarial", {"forbidden": lab_model.FORBIDDEN_ADVERSARIAL}, "adversarial"),
        ),
    )


def _evaluator(task_id: str) -> AgentCandidateEvaluator:
    registry = EvaluatorRegistry()
    registry.register(MarkerRule())
    return AgentCandidateEvaluator(
        dataset=task_dataset(task_id),
        registry=registry,
        agent=EvalRevisionRef(ref_id="adas_lab_baseline_agent", revision="lab-1"),
        model=EvalRevisionRef(ref_id=_MODEL, revision="lab-1"),
        prompt=EvalRevisionRef(ref_id="adas_lab_prompt", revision="lab-1"),
        code_sha=_CODE_SHA,
    )


def _objective(
    design: Mapping[str, Any], task_id: str, objective_id: str, profiles: InMemoryProfileVersionStore
) -> W2AgentDesignObjective:
    now = datetime.now(UTC)
    merge = MergeStrategy(design["baseline"]["merge_strategy"])
    width = design["baseline"]["max_parallel_nodes"]
    payload: dict[str, object] = {"merge_strategy": merge.value}
    if width is not None:
        payload["max_parallel_nodes"] = width
    profiles.create_from_draft(
        ProfileVersionDraft(
            version_id="baseline-w2",
            artifact_type=ProfileArtifactType.ORCHESTRATION,
            artifact_payload=payload,
            status=ProfileVersionStatus.ACTIVE,
            created_by="operator",
        ),
        tenant_id=_TENANT,
        task_class=design["task_class"],
    )
    envelope = AdasOperationalEnvelope.model_validate(
        {
            "created_at": now,
            "created_by": "operator",
            "tenant_id": _TENANT,
            "workspace_id": _WORKSPACE,
            "accepted_scope_ref": "scope/lab",
            "retention_policy": "lab-default",
            "correlation_id": f"corr-{objective_id}",
            "trace_id": f"trace-{objective_id}",
            "policy_context_id": "policy-lab",
        }
    )
    return W2AgentDesignObjective.model_validate(
        {
            "objective_id": objective_id,
            "tenant_id": _TENANT,
            "workspace_id": _WORKSPACE,
            "task_class": design["task_class"],
            "target_capability": "orchestration.profile",
            "envelope": envelope,
            "baseline": BaselineConfigurationRef(
                baseline_version_id="baseline-w2",
                baseline_configuration_digest=w2_configuration_digest(merge, width),
                artifact_type=ProfileArtifactType.ORCHESTRATION,
            ),
            "goal_summary": "AHS-W4-04 LAB",
            "success_metric": "utility",
            "dataset_id": f"lab-merge-{task_id}",
            "dataset_content_digest": task_dataset(task_id).content_digest.removeprefix("sha256:"),
            "acceptance_criteria_ref": "crit-lab",
            "admitted_configuration_surface": ("merge_strategy", "max_parallel_nodes"),
            "allowed_max_parallel_nodes": tuple(design["allowed_max_parallel_nodes"]),
            "aggregate_limits": {
                "max_candidates": design["max_candidates"],
                "aggregate_token_allowance": 100_000.0,
                "aggregate_monetary_allowance": 100.0,
                "deadline_at": now + timedelta(hours=1),
            },
            "created_by": "operator",
            "created_at": now,
        }
    )


def _settings(directory: Path, *, retrieval: bool) -> W2SearchSettings:
    return W2SearchSettings(
        production_mode=False,
        identity=W2SearchIdentity(
            task_id=mint_task_id(),
            run_id=mint_run_id(),
            attempt_id=mint_attempt_id(),
            execution_id=mint_execution_id(),
        ),
        protocol=AdasStageProtocol(protocol_ref="protocol:ahs-w4-04", experience_retrieval_enabled=retrieval),
        stage_records=SQLiteAdasStageRecordStore(directory / "stages.db"),
        event_bus=RuntimeEventBus(record_history=True),
        hooks=AgentDesignHookDispatcher(),
        baseline_agent_id="lab-agent",
        actor="lab-w4",
        selection=None,
        validation_evaluator=None,
        validation_task_input=None,
        repeat_runs=0,
        value_assumptions=AdasValueAssumptions(
            prior_success_probability=0.5,
            prior_gain=0.2,
            prior_weight=1.0,
            min_expected_improvement=0.01,
            max_consecutive_invalid=3,
        ),
        budget_store=SQLiteAdasSearchBudgetStore(directory / "search_budget.db"),
        journal=SQLiteAdasTrialJournal(directory / "trials.db"),
        report_store=SQLiteSelectionReportStore(directory / "reports.db"),
        model_ref="model:lab",
    )


class _World:
    """One Memory service, archive and usage journal shared by every search of a run."""

    def __init__(self, directory: Path) -> None:
        self.directory = directory
        self.archive = InMemoryAgentDesignArchive()
        self.service = build_lab_experience_service(
            str(directory / "experience.db"), archive=self.archive, environment=lambda: ExperienceEnvironment.LAB
        )
        user = str(_IDENTITY.user_id)
        self.service.grant_publisher(_SCOPE, user)
        self.service.grant(_SCOPE, user, ExperiencePermission.READ)
        self.service.grant(_SCOPE, _FEEDBACK_CALLER, ExperiencePermission.READ)
        self.service.grant(_SCOPE, _FEEDBACK_CALLER, ExperiencePermission.ADMINISTER)
        self.journal = SQLiteExperienceUsageJournal(directory / "usage.db")
        consents = InMemoryExperienceConsentRegistry(environment=lambda: ExperienceEnvironment.LAB)
        consents.record_consent(CONSENT_REF, _SCOPE, granted_by="operator")
        self.publishing = self._compose(consents)
        self.reading = self._compose(None)

    def _compose(self, consents: InMemoryExperienceConsentRegistry | None) -> LabExperienceComposition:
        consent = None if consents is None else LabPublicationConsent(CONSENT_REF, _TENANT, _WORKSPACE)
        return compose_lab_experience(
            port=self.service,
            archive=self.archive,
            identity=_IDENTITY,
            feedback_caller_id=_FEEDBACK_CALLER,
            journal=self.journal,
            publication_consent=consent,
            consent_registry=consents,
        )

    async def search(
        self,
        design: Mapping[str, Any],
        effects: lab_model.Effects,
        *,
        task_id: str,
        label: str,
        retrieval: bool,
        publish: bool,
    ) -> W2SearchResult:
        directory = self.directory / label
        directory.mkdir()
        profiles = InMemoryProfileVersionStore()
        controller = compose_lab_w2_search_controller(
            settings=_settings(directory, retrieval=retrieval),
            experience=self.publishing if publish else self.reading,
            archive=self.archive,
            store=InMemoryW2Store(),
            static_gate=AgentStaticGate(profiles),
            evaluator=_evaluator(task_id),
            # The canonical ledger declares its own twin of the port's decision types; only typing differs.
            ledger=cast(
                ExecutionBudgetLedgerPort,
                InMemoryExecutionBudgetLedger(root_limits=RunBudget(max_total_tokens=1_000_000)),
            ),
            accounting=SQLiteAdasAggregateAccounting(directory / "accounting.db"),
            cost_bound=AdasPriceCostBound(
                StaticPriceSource({_MODEL: ModelPrice("lab-nominal", 0.0001, 0.0001)}), (("", _MODEL),)
            ),
            task_input=lab_model.task_input_for(task_id),
            admission_context=AdasAdmissionContext(tenant_id=_TENANT, workspace_id=_WORKSPACE),
            experiment_bridge=AdasExperimentBridge(lab_model.LabModelPort(effects, AdasRootExecutionOutcome)),
        )
        return await controller.run(_objective(design, task_id, f"obj-{label}", profiles))

    def usage_counts(self, search_run_id: str) -> dict[str, int]:
        records = self.journal.for_search(tenant_id=_TENANT, workspace_id=_WORKSPACE, search_run_id=search_run_id)
        return {
            "retrieved": len({i for r in records for i in r.retrieved_experience_ids}),
            "used": len({i for r in records for i in r.used_experience_ids}),
            "blocking": len({i for r in records for i in r.blocking_experience_ids}),
        }


def _configuration_names(design: Mapping[str, Any]) -> dict[str, str]:
    base = MergeStrategy(design["baseline"]["merge_strategy"])
    other = MergeStrategy.CONCAT if base is MergeStrategy.LAST_WINS else MergeStrategy.LAST_WINS
    names = {}
    for merge, merge_name in ((base, None), (other, "concat")):
        for width in (None, *design["allowed_max_parallel_nodes"]):
            parts = [part for part in (merge_name, None if width is None else f"width_{width}") if part]
            names[w2_configuration_digest(merge, width)] = "+".join(parts) or "baseline"
    return names


def _summary(design: Mapping[str, Any], result: W2SearchResult) -> dict[str, Any]:
    names = _configuration_names(design)
    candidates = []
    selected = None
    for verdict in result.candidates:
        name = names.get(verdict.configuration_digest, "unknown")
        candidates.append(
            {
                "configuration": name,
                "outcome": None if verdict.outcome is None else verdict.outcome.value,
                "utility_delta": verdict.utility_delta,
            }
        )
        if verdict.candidate_id == result.selected_candidate_id:
            selected = name
    return {
        "status": result.status,
        "stop_reason": result.stop_reason,
        "selection_outcome": result.selection_outcome.value,
        "selected": selected,
        "candidates": candidates,
    }


def _measurement(result: ExperienceEffectResult, task_of_run: Mapping[str, str]) -> dict[str, Any]:
    tasks_by_key = {task.task_key: task_of_run[task.with_search_run_id] for task in result.tasks}
    return {
        "status": result.status.value,
        "reasons": list(result.reasons),
        "task_class": result.task_class,
        "effect": result.effect,
        "interval": None if result.interval is None else list(result.interval),
        "tasks": sorted(
            (
                {
                    "task": tasks_by_key[task.task_key],
                    "with_gain": task.with_gain,
                    "without_gain": task.without_gain,
                    "difference": task.difference,
                }
                for task in result.tasks
            ),
            key=lambda row: row["task"],
        ),
        "regressions": sorted(
            (
                {**{k: v for k, v in asdict(item).items() if k != "task_key"}, "task": tasks_by_key[item.task_key]}
                for item in result.regressions
            ),
            key=lambda row: (row["task"], row["criterion"]),
        ),
    }


def read_result(measurement: Mapping[str, Any]) -> str:
    """The reading rule of the design."""
    if measurement["status"] != EffectStatus.MEASURED.value:
        return "not_measured"
    lower, upper = measurement["interval"]
    if upper < 0:
        return "negative"
    if lower > 0 and not measurement["regressions"]:
        return "positive"
    return "no_effect_shown"


async def run_design(design: Mapping[str, Any], work_directory: Path) -> dict[str, Any]:
    """Run one design. Only ``main`` binds it to the committed file; the result has no ids or times."""
    _require_lab()
    if design["schema_version"] != DESIGN_SCHEMA:
        raise DesignRefused(f"unsupported design schema version {design['schema_version']!r}")
    work_directory.mkdir(parents=True)
    history = tuple(f"h{index:02d}" for index in range(1, design["history_tasks"] + 1))
    measured = tuple(f"m{index:02d}" for index in range(1, design["measured_tasks"] + 1))
    model = design["model"]
    effects = lab_model.effect_table(design["seed"], model["tendency_share_percent"], (*history, *measured))
    for task_id, row in design.get("effect_overrides", {}).items():
        effects[task_id].update(row)

    world = _World(work_directory)
    history_rows = []
    for task_id in history:
        result = await world.search(
            design, effects, task_id=task_id, label=f"history-{task_id}", retrieval=True, publish=True
        )
        history_rows.append({"task": task_id, **_summary(design, result)})

    run_ids: list[str] = []
    task_of_run: dict[str, str] = {}
    measured_rows = []
    for position, task_id in enumerate(measured, start=1):
        arms = (True, False) if position % 2 else (False, True)
        entry: dict[str, Any] = {"task": task_id, "order": []}
        for retrieval in arms:
            name = "retrieval_on" if retrieval else "retrieval_off"
            result = await world.search(
                design, effects, task_id=task_id, label=f"{task_id}-{name}", retrieval=retrieval, publish=False
            )
            run_ids.append(result.search_run_id)
            task_of_run[result.search_run_id] = task_id
            entry["order"].append(name)
            entry[name] = {**_summary(design, result), "experience": world.usage_counts(result.search_run_id)}
        measured_rows.append(entry)

    meter = ExperienceEffectMeter(
        journal=world.journal, outcomes=ArchiveSearchOutcomeReader(world.archive), min_tasks=design["min_tasks"]
    )
    measurement = _measurement(
        meter.measure(tenant_id=_TENANT, workspace_id=_WORKSPACE, search_run_ids=run_ids), task_of_run
    )
    body = {
        "schema_version": RESULT_SCHEMA,
        "evidence_class": design["evidence_class"],
        "design_id": design["design_id"],
        "design_digest": design_digest(design),
        "effect_table": effects,
        "history": history_rows,
        "searches": measured_rows,
        "measurement": measurement,
        "reading": read_result(measurement),
    }
    return {**body, "result_digest": stable_payload_hash(body)}


def _commit_sha() -> str:
    done = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True)
    return done.stdout.strip()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m scripts.qualification.ahe_w4")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    options = parser.parse_args(argv)
    try:
        design = load_committed_design()
        directory = options.output / datetime.now(UTC).strftime("run-%Y%m%dT%H%M%S%f")
        result = asyncio.run(run_design(design, directory / "work"))
    except DesignRefused as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 2
    record = {"commit": _commit_sha(), **result}
    (directory / "result.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    measurement = result["measurement"]
    print(f"design_digest={result['design_digest']}")
    print(f"result_digest={result['result_digest']}")
    print(
        f"status={measurement['status']} effect={measurement['effect']} interval={measurement['interval']} "
        f"regressions={len(measurement['regressions'])} reading={result['reading']}"
    )
    print(f"result={directory / 'result.json'}")
    return 0
