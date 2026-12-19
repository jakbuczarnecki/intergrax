# © Artur Czarnecki. All rights reserved.

"""Executed architecture §5.30 witnesses for rows that were previously offered as written arguments."""

from __future__ import annotations

import ast
import json
import socket
import sqlite3
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
from intergrax.applications._shared.adaptive_runtime_bridge import apply_resolved_profile_versions_to_runtime_config
from intergrax.contracts.execution_identity import validate_execution_id
from intergrax.contracts.orchestration_enums import MergeStrategy
from intergrax.runtime.adaptive.agent_design_search import search_controller
from intergrax.runtime.adaptive.agent_design_search.archive import InMemoryAgentDesignArchive
from intergrax.runtime.adaptive.agent_design_search.candidate_evaluator import AdasArmOutput
from intergrax.runtime.adaptive.agent_design_search.contracts import (
    AgentCandidateEvidenceBundle,
    SearchSelectionOutcome,
)
from intergrax.runtime.adaptive.agent_design_search.experiment_bridge import (
    AdasExperimentBridge,
    AdasRootExecutionOutcome,
    AdasRootExecutionRequest,
)
from intergrax.runtime.adaptive.agent_design_search.search_controller import AgentDesignSearchController
from intergrax.runtime.adaptive.agent_design_search.search_policy import AgentDesignSearchPolicy
from intergrax.runtime.adaptive.agent_design_search.sqlite_archive import SQLiteAgentDesignArchive
from intergrax.runtime.adaptive.agent_design_search.static_gate import AgentStaticGate
from intergrax.runtime.adaptive.agent_design_search.strategies import RuleBasedVariantStrategy
from intergrax.runtime.adaptive.contracts import ProfileArtifactType, ProfileVersionDraft, ProfileVersionStatus
from intergrax.runtime.adaptive.profile_resolution import ResolvedProfileVersions
from intergrax.runtime.adaptive.profile_version_store import InMemoryProfileVersionStore
from intergrax.runtime.nexus.response.final_response_composer import FinalResponseComposer
from tests.integration.runtime.adaptive.agent_design_search import test_minimum_adaptive_loop as minimum_loop
from tests.integration.runtime.adaptive.agent_design_search.test_minimum_adaptive_loop import (
    AdasAggregateCanonicalLedger,
    FinalResponseLabRootPort,
    sample_w1_objective,
    seed_baseline_profile,
)
from tests.unit.runtime.adaptive.agent_design_search.lab_eval import (
    SilentOnSecondScenarioEvaluator,
    lab_admission,
    lab_evaluator,
)


class _RecordingPort(FinalResponseLabRootPort):
    def __init__(self) -> None:
        super().__init__()
        self.requests: list[AdasRootExecutionRequest] = []
        self.outcomes: list[AdasRootExecutionOutcome] = []

    async def execute_root(self, request: AdasRootExecutionRequest) -> AdasRootExecutionOutcome:
        self.requests.append(request)
        outcome = await super().execute_root(request)
        self.outcomes.append(outcome)
        return outcome


class _UnmeasuredBaselinePort(_RecordingPort):
    async def execute_root(self, request: AdasRootExecutionRequest) -> AdasRootExecutionOutcome:
        outcome = await super().execute_root(request)
        return replace(outcome, tokens_consumed=None) if request.label == "baseline" else outcome


async def _run(
    archive,
    *,
    port: FinalResponseLabRootPort,
    evaluator=None,
    objective_scope: dict[str, Any] | None = None,
):
    store = InMemoryProfileVersionStore()
    baseline = seed_baseline_profile(store, merge=MergeStrategy.LAST_WINS)
    objective = sample_w1_objective(baseline=baseline, **(objective_scope or {}))
    controller = AgentDesignSearchController(
        production_mode=False,
        archive=archive,
        static_gate=AgentStaticGate(store),
        strategy=RuleBasedVariantStrategy(),
        experiment_bridge=AdasExperimentBridge(port),
        evaluator=evaluator or lab_evaluator(),
        policy=AgentDesignSearchPolicy(
            objective=objective, ledger=AdasAggregateCanonicalLedger.for_objective(objective)
        ),
        task_input="lab-task",
        baseline_merge_strategy=MergeStrategy.LAST_WINS,
        admission_context=lab_admission(),
    )
    return await controller.run(objective), objective


def _only_bundle_id(db_path: Path) -> str:
    with sqlite3.connect(db_path) as conn:
        rows = conn.execute("SELECT bundle_id FROM adas_evidence_bundles").fetchall()
    assert len(rows) == 1
    return rows[0][0]


def _reload(db_path: Path, objective) -> AgentCandidateEvidenceBundle:
    bundle = SQLiteAgentDesignArchive(db_path).get_sealed_evidence_bundle(
        _only_bundle_id(db_path), tenant_id=objective.tenant_id, workspace_id=objective.workspace_id
    )
    assert bundle is not None
    return bundle


@pytest.mark.asyncio
async def test_both_arms_run_the_multi_agent_graph_and_compose_under_their_own_configuration(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    composed: list[tuple[MergeStrategy, str, tuple[tuple[str, str], ...]]] = []
    compose = FinalResponseComposer.compose_summary

    def recording_compose(self, results):
        answer = compose(self, results)
        agent_outputs = tuple(sorted((item.agent_id, item.summary or "") for item in results))
        composed.append((self._merge_strategy, answer, agent_outputs))
        return answer

    monkeypatch.setattr(FinalResponseComposer, "compose_summary", recording_compose)
    port = _RecordingPort()
    db_path = tmp_path / "graph.sqlite3"
    result, objective = await _run(SQLiteAgentDesignArchive(db_path), port=port)

    assert result.selection_outcome is SearchSelectionOutcome.SELECT_CANDIDATE
    # Each final answer is the one the composer produced, under that arm's configuration, from both graph agents.
    both_agents = ("adas_lab_agent_a", "adas_lab_agent_b")
    for outcome, request in zip(port.outcomes, port.requests, strict=True):
        agent_outputs = [
            outputs
            for strategy, answer, outputs in composed
            if strategy is request.merge_strategy and answer == outcome.final_response
        ]
        assert agent_outputs
        assert tuple(agent_id for agent_id, _ in agent_outputs[-1]) == both_agents
        assert "ADAS_MARKER_A" in agent_outputs[-1][0][1] and "ADAS_MARKER_B" in agent_outputs[-1][1][1]
    assert [item.merge_strategy for item in port.requests] == [MergeStrategy.LAST_WINS, MergeStrategy.CONCAT]
    first, second = port.requests
    assert replace(first, merge_strategy=second.merge_strategy, label="candidate") == second
    # Same dataset and evaluators on both arms.
    bundle = _reload(db_path, objective)
    baseline_run, candidate_run = bundle.baseline_eval_run, bundle.candidate_eval_run
    assert baseline_run is not None and candidate_run is not None
    assert baseline_run.dataset_digest == candidate_run.dataset_digest
    assert {item.evaluator_id for item in baseline_run.outcomes} == {
        item.evaluator_id for item in candidate_run.outcomes
    }
    assert validate_execution_id(port.execution_ids[0]) != validate_execution_id(port.execution_ids[1])


@pytest.mark.asyncio
async def test_archived_outputs_alone_reproduce_the_evaluation_that_distinguishes_the_arms(tmp_path: Path) -> None:
    db_path = tmp_path / "replay.sqlite3"
    result, objective = await _run(SQLiteAgentDesignArchive(db_path), port=_RecordingPort())
    assert result.selection_outcome is SearchSelectionOutcome.SELECT_CANDIDATE
    bundle = _reload(db_path, objective)
    assert result.baseline_execution_ref is not None and result.candidate_execution_ref is not None
    assert bundle.baseline_scenario_outputs and bundle.candidate_scenario_outputs

    arms = [
        AdasArmOutput(
            execution_id=ref,
            final_response=outputs[0].output_text,
            configuration_digest=digest,
            tokens_consumed=None,
        )
        for ref, outputs, digest in (
            (result.baseline_execution_ref, bundle.baseline_scenario_outputs, bundle.baseline_configuration_digest),
            (result.candidate_execution_ref, bundle.candidate_scenario_outputs, bundle.candidate_configuration_digest),
        )
    ]
    replay = lab_evaluator().evaluate(
        tenant_id=bundle.tenant_id, candidate_id=bundle.candidate_id, baseline=arms[0], candidate=arms[1]
    )

    assert bundle.baseline_eval_run is not None and bundle.candidate_eval_run is not None
    assert replay.baseline_run.outcomes == bundle.baseline_eval_run.outcomes
    assert replay.candidate_run.outcomes == bundle.candidate_eval_run.outcomes
    assert replay.candidate_result.utility_score is not None and replay.baseline_result.utility_score is not None
    assert replay.candidate_result.utility_score > replay.baseline_result.utility_score


@pytest.mark.asyncio
async def test_positive_and_negative_loops_open_no_external_connection(monkeypatch: pytest.MonkeyPatch) -> None:
    external: list[object] = []
    connect = socket.socket.connect

    def guarded_connect(self, address):
        if not (isinstance(address, tuple) and address[0] in ("127.0.0.1", "::1")):
            external.append(address)
            raise OSError("external connection blocked")
        return connect(self, address)

    def guarded_resolve(host, *args, **kwargs):
        external.append(host)
        raise OSError("name resolution blocked")

    monkeypatch.setattr(socket.socket, "connect", guarded_connect)
    monkeypatch.setattr(socket, "getaddrinfo", guarded_resolve)
    selected, _ = await _run(InMemoryAgentDesignArchive(), port=_RecordingPort())
    assert selected.selection_outcome is SearchSelectionOutcome.SELECT_CANDIDATE
    assert external == []


@pytest.mark.asyncio
@pytest.mark.parametrize("field", ["tenant_id", "workspace_id"])
async def test_foreign_objective_scope_dispatches_nothing_on_the_canonical_root(field: str) -> None:
    port = _RecordingPort()
    archive = InMemoryAgentDesignArchive()
    result, _ = await _run(archive, port=port, objective_scope={field: "foreign"})
    assert result.status == "failed"
    assert port.requests == []
    assert port.execution_ids == []


@pytest.mark.asyncio
async def test_missing_mandatory_evaluation_evidence_prevents_selection_on_the_canonical_root() -> None:
    port = _RecordingPort()
    result, _ = await _run(
        InMemoryAgentDesignArchive(), port=port, evaluator=lab_evaluator(rule=SilentOnSecondScenarioEvaluator())
    )
    assert len(port.execution_ids) == 2
    assert result.selection_outcome is not SearchSelectionOutcome.SELECT_CANDIDATE


@pytest.mark.asyncio
async def test_missing_baseline_accounting_prevents_the_candidate_root() -> None:
    port = _UnmeasuredBaselinePort()
    result, _ = await _run(InMemoryAgentDesignArchive(), port=port)
    assert [item.label for item in port.requests] == ["baseline"]
    assert result.selection_outcome is not SearchSelectionOutcome.SELECT_CANDIDATE


@pytest.mark.asyncio
async def test_archive_evidence_is_readable_and_verifiable_in_a_new_process(tmp_path: Path) -> None:
    db_path = tmp_path / "restart.sqlite3"
    result, objective = await _run(SQLiteAgentDesignArchive(db_path), port=_RecordingPort())
    assert result.selection_outcome is SearchSelectionOutcome.SELECT_CANDIDATE
    script = (
        "import json, sys\n"
        "from intergrax.runtime.adaptive.agent_design_search.contracts import compute_evidence_bundle_digest\n"
        "from intergrax.runtime.adaptive.agent_design_search.sqlite_archive import SQLiteAgentDesignArchive\n"
        "bundle = SQLiteAgentDesignArchive(sys.argv[1]).get_sealed_evidence_bundle(\n"
        "    sys.argv[2], tenant_id=sys.argv[3], workspace_id=sys.argv[4])\n"
        "print(json.dumps([bundle.sealed, bundle.selection_outcome.value,\n"
        "    compute_evidence_bundle_digest(bundle) == bundle.bundle_digest, bundle.objective.objective_id]))\n"
    )
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            script,
            str(db_path),
            _only_bundle_id(db_path),
            objective.tenant_id,
            objective.workspace_id,
        ],
        capture_output=True,
        text=True,
        check=True,
        timeout=120,
    )
    assert json.loads(completed.stdout.strip().splitlines()[-1]) == [
        True,
        SearchSelectionOutcome.SELECT_CANDIDATE.value,
        True,
        objective.objective_id,
    ]


@pytest.mark.asyncio
async def test_arm_configuration_composed_by_the_product_profile_resolver_reaches_the_composer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """AUD-13: the strategy comes from a stored profile version through the product bridge, not from the test env."""
    build_environment = minimum_loop._adas_lab_environment
    compose = FinalResponseComposer.compose_summary
    composed: list[MergeStrategy] = []

    def product_composed_environment(*, merge_strategy: MergeStrategy):
        other = MergeStrategy.CONCAT if merge_strategy is MergeStrategy.LAST_WINS else MergeStrategy.LAST_WINS
        env = build_environment(merge_strategy=other)
        version = InMemoryProfileVersionStore().create_from_draft(
            ProfileVersionDraft(
                version_id=f"arm-{merge_strategy.value}",
                artifact_type=ProfileArtifactType.ORCHESTRATION,
                artifact_payload={"merge_strategy": merge_strategy.value},
                status=ProfileVersionStatus.ACTIVE,
                created_by="operator",
            ),
            tenant_id="tenant-a",
            task_class="merge-lab",
        )
        apply_resolved_profile_versions_to_runtime_config(
            cast(Any, SimpleNamespace(rag_profile=None, policy_bundle=None)),
            env=env,
            resolved=ResolvedProfileVersions(
                tenant_id="tenant-a", task_class="merge-lab", active={ProfileArtifactType.ORCHESTRATION.value: version}
            ),
        )
        return env

    def recording_compose(self, results):
        composed.append(self._merge_strategy)
        return compose(self, results)

    monkeypatch.setattr(minimum_loop, "_adas_lab_environment", product_composed_environment)
    monkeypatch.setattr(FinalResponseComposer, "compose_summary", recording_compose)
    result, _ = await _run(InMemoryAgentDesignArchive(), port=_RecordingPort())

    assert result.selection_outcome is SearchSelectionOutcome.SELECT_CANDIDATE
    assert set(composed) == {MergeStrategy.LAST_WINS, MergeStrategy.CONCAT}
    assert composed[0] is MergeStrategy.LAST_WINS and composed[-1] is MergeStrategy.CONCAT


def test_controller_imports_no_agent_provider_or_tool_module() -> None:
    """§5.29: the controller dispatches only through the injected bridge port."""
    tree = ast.parse(Path(search_controller.__file__).read_text(encoding="utf-8"))
    modules = [node.module or "" for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)]
    modules += [alias.name for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names]
    forbidden = ("intergrax.llm", "intergrax.agents", "intergrax.tools", "intergrax.runtime.nexus", "agents.")
    assert modules
    assert [name for name in modules if name.startswith(forbidden)] == []
