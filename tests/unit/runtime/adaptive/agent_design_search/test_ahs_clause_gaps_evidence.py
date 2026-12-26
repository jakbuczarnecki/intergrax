# © Artur Czarnecki. All rights reserved.

"""AHS-W2-09 clause gaps: evidence references, baseline reporting and publication of incomplete searches."""

from __future__ import annotations

from pathlib import Path

import pytest
from intergrax.memory.stores.sqlite_trusted_experience_store import SQLiteTrustedExperienceService
from intergrax.runtime.adaptive.agent_design_search.archive import InMemoryAgentDesignArchive
from intergrax.runtime.adaptive.agent_design_search.contracts import (
    AdasEvalRunReference,
    AdasExecutionReference,
    AgentCandidateEvidenceBundle,
    SearchSelectionOutcome,
    W1TerminalEvidenceOutcome,
    compute_evidence_bundle_digest,
)
from intergrax.runtime.adaptive.agent_design_search.experience_contracts import ExperienceQualificationError
from intergrax.runtime.adaptive.agent_design_search.lab_experience_composition import build_default_experience_memory
from intergrax.runtime.adaptive.agent_design_search.multi_criteria import (
    CriterionPreference,
    SelectionCriterion,
    SelectionPolicy,
)
from intergrax.runtime.adaptive.agent_design_search.search_controller import AdasSelectionSettings
from intergrax.runtime.adaptive.agent_design_search.search_evaluator import CriterionEstimate, IntervalBasis
from intergrax.runtime.adaptive.agent_design_search.selection_robustness import RobustnessPolicy
from intergrax.runtime.adaptive.agent_design_search.shared_selection import (
    SelectionCandidate,
    SelectionRunScope,
    select_search_run,
)
from pydantic import ValidationError
from tests.unit.memory.test_trusted_experience_port import _grant_ops

from .test_ahs_w3_04_selection_robustness import SALT, TENANT, TUNING, VALIDATION, WEAK, _arm
from .test_experience import _IDENTITY, _RETENTION, _search
from .test_experience_port_integration import _SCOPE, _lab

pytestmark = pytest.mark.unit


def _estimate(**references: object) -> CriterionEstimate:
    return CriterionEstimate(
        criterion=SelectionCriterion.QUALITY,
        value=0.9,
        lower=0.8,
        upper=1.0,
        sample_size=5,
        basis=IntervalBasis.WILSON_95,
        **references,
    )


def test_a_known_score_without_execution_references_is_refused() -> None:
    evaluation = {"eval_run_ref": AdasEvalRunReference(eval_run_id="eval-1"), "result_digest": "digest-1"}
    accepted = _estimate(execution_refs=(AdasExecutionReference(execution_id="execution-1"),), **evaluation)
    assert accepted.value == 0.9

    with pytest.raises(ValidationError, match="references its canonical"):
        _estimate(execution_refs=(), **evaluation)


def test_the_shared_path_reports_the_baseline_and_its_scenario_results() -> None:
    scope = SelectionRunScope(tenant_id=TENANT, workspace_id="ws-a", search_run_id="run-1", objective_id="obj")
    gated = AdasSelectionSettings(
        policy=SelectionPolicy(priority=(CriterionPreference(criterion=SelectionCriterion.QUALITY),)),
        blinding_salt=SALT,
        robustness=RobustnessPolicy(validation_dataset=VALIDATION),
    )
    for settings in (None, gated):
        result = select_search_run(
            scope=scope,
            dataset=TUNING,
            baseline=_arm("base", tuning=WEAK, validation=WEAK, repeats=(WEAK,)),
            candidates=(
                SelectionCandidate(
                    arm=_arm("one"),
                    comparison_outcome=SearchSelectionOutcome.SELECT_CANDIDATE,
                    utility_delta=0.4,
                    composite=False,
                ),
            ),
            unevaluated=(),
            settings=settings,
        )
        entry = next(item for item in result.report.entries if item.arm_id == "base")
        assert {item.scenario_class for item in entry.scenario_results} == {"negative", "adversarial"}


class _IncompleteEvidenceArchive(InMemoryAgentDesignArchive):
    """Returns the sealed bundle, correctly digested, with an execution that did not complete."""

    def get_sealed_evidence_bundle(
        self, bundle_id: str, *, tenant_id: str, workspace_id: str
    ) -> AgentCandidateEvidenceBundle | None:
        bundle = super().get_sealed_evidence_bundle(bundle_id, tenant_id=tenant_id, workspace_id=workspace_id)
        if bundle is None:
            return None
        incomplete = bundle.model_copy(
            update={"terminal_evidence_outcome": W1TerminalEvidenceOutcome.EXECUTION_FAILED_OR_CANCELLED}
        )
        return incomplete.model_copy(update={"bundle_digest": compute_evidence_bundle_digest(incomplete)})


async def test_an_incomplete_search_is_not_published(tmp_path: Path) -> None:
    archive = _IncompleteEvidenceArchive()
    objective, run, _ = await _search(archive)
    (candidate_id,) = run.generated_candidate_ids
    port = SQLiteTrustedExperienceService(str(tmp_path / "experience.db"), environment=_lab)
    port.grant_publisher(_SCOPE, str(_IDENTITY.user_id))
    _grant_ops(port, _SCOPE, principal=str(_IDENTITY.user_id))
    memory = build_default_experience_memory(port=port, archive=archive)

    with pytest.raises(ExperienceQualificationError, match="evaluation did not complete"):
        memory.publish(_IDENTITY, objective=objective, candidate_id=candidate_id, retention=_RETENTION)
