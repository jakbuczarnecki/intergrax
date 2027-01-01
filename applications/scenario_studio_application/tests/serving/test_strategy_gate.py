# © Artur Czarnecki. All rights reserved.

"""SFP-S8-06: no blueprint of a compared scenario without another person's decision.

The comparison and the decision are made through the service layer (doors are SFP-S13-01); the
blueprint is asked for through the composed door, over the platform decision and binding stores.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from agents.scenario_factory.blueprint.errors import ApprovalError
from agents.scenario_factory.contracts.base import PrincipalRef
from agents.scenario_factory.resolution.strategy import (
    Judgement,
    SolutionStrategyComparison,
    StrategyCriterion,
    StrategyOption,
    StrategyService,
)
from agents.scenario_factory.resolution.strategy_decision import StrategyDecision, StrategyDecisionService
from agents.scenario_factory.services.errors import SfxError
from intergrax.contracts.agent_run_enums import PrincipalType
from intergrax.contracts.collaborative_work import CollaborativePrincipal, PrincipalKind
from intergrax.contracts.human_approver import HumanApproverAuthMode, HumanApproverEvidence

from scenario_studio_application.tests.serving.lifecycle_support import (
    APPROVER,
    OPERATOR,
    SCENARIO,
    SCOPE,
    TENANT,
    WORK_ITEM,
    Studio,
)

_T0 = datetime(2026, 2, 1, tzinfo=UTC)


@pytest.fixture
def studio(tmp_path: Path) -> Studio:
    built = Studio(tmp_path)
    built.walk_to("SPECIFIED")
    return built


def compare(
    studio: Studio, summary: str = "rules", minute: int = 1, criteria_by: str = OPERATOR
) -> SolutionStrategyComparison:
    service = StrategyService(records=studio.records)
    author = PrincipalRef(principal_id=OPERATOR, actor_kind="HUMAN")
    criteria = service.declare_criteria(
        SCOPE,
        scenario_id=SCENARIO,
        work_item_id=WORK_ITEM,
        criteria=(StrategyCriterion(criterion_id="fit", statement="Solves the cause"),),
        created_by=PrincipalRef(principal_id=criteria_by, actor_kind="HUMAN"),
        created_at=_T0,
    )
    judged = (Judgement(criterion_id="fit", verdict="MEETS", basis="workshop"),)
    return service.compare(
        SCOPE,
        scenario_id=SCENARIO,
        work_item_id=WORK_ITEM,
        criteria_ref=criteria.artifact_ref(),
        opportunity_refs=(),
        options=(
            StrategyOption(solution_class="RULES", summary=summary, judgements=judged),
            StrategyOption(solution_class="NO_BUILD", summary="stay", judgements=judged),
        ),
        created_by=author,
        created_at=_T0 + timedelta(minutes=minute),
    )


def decide(
    studio: Studio,
    comparison: SolutionStrategyComparison,
    chosen: str = "RULES",
    user: str = APPROVER,
    reason: str = "Cheapest fit",
) -> StrategyDecision:
    approvals = studio.ports.approvals
    assert approvals is not None
    return StrategyDecisionService(records=studio.records, approvals=approvals).decide(
        SCOPE,
        scenario_id=SCENARIO,
        comparison_ref=comparison.artifact_ref(),
        chosen_class=chosen,  # type: ignore[arg-type]
        reason=reason,
        approver=HumanApproverEvidence(
            tenant_id=TENANT,
            user_id=user,
            principal_type=PrincipalType.USER,
            auth_subject=user,
            auth_mode=HumanApproverAuthMode.IDENTITY_PROVIDER,
        ),
        principal=CollaborativePrincipal(principal_id=user, principal_kind=PrincipalKind.HUMAN, tenant_id=TENANT),
        decided_at=_T0 + timedelta(hours=1),
    )


def design_code(studio: Studio) -> str:
    return studio.refused("sfx.store_blueprint", scenario_id=SCENARIO, **studio.design_body())


def test_no_blueprint_exists_without_the_decision(studio: Studio) -> None:
    comparison = compare(studio)
    assert design_code(studio) == "sfx.strategy.undecided"
    assert studio.state() == "SPECIFIED"

    decision = decide(studio, comparison)

    assert decision.comparison_ref == comparison.artifact_ref()
    assert decide(studio, comparison) == decision
    assert studio.design()["version"] == 1
    studio.approve()


def test_the_writer_of_the_comparison_does_not_decide_on_it(studio: Studio) -> None:
    comparison = compare(studio)
    with pytest.raises(ApprovalError) as refused:
        decide(studio, comparison, user=OPERATOR)
    assert refused.value.code == "sfx.approval.self_approval"
    assert design_code(studio) == "sfx.strategy.undecided"


def test_the_writer_of_the_criteria_does_not_decide_either(studio: Studio) -> None:
    comparison = compare(studio, criteria_by=APPROVER)
    with pytest.raises(ApprovalError) as refused:
        decide(studio, comparison)
    assert refused.value.code == "sfx.approval.self_approval"


def test_no_build_decided_gives_no_blueprint(studio: Studio) -> None:
    decide(studio, compare(studio), chosen="NO_BUILD")
    assert design_code(studio) == "sfx.strategy.no_build"


def test_a_newer_comparison_voids_the_decision_also_for_approval(studio: Studio) -> None:
    decide(studio, compare(studio))
    studio.design()
    newer = compare(studio, summary="rules and a check", minute=2)

    code = studio.refused("sfx.approve_blueprint", APPROVER, scenario_id=SCENARIO, **studio.approval_body())

    assert code == "sfx.strategy.undecided"
    assert newer.version == 2


def test_a_record_that_the_binding_does_not_cover_is_no_decision(studio: Studio) -> None:
    decision = decide(studio, compare(studio), chosen="NO_BUILD")
    forged = StrategyDecision.sealed(
        **{
            **decision.model_dump(exclude={"canonical_digest"}),
            "version": decision.version + 1,
            "chosen_class": "RULES",
        }
    )
    studio.records.append_envelope(SCOPE, forged)
    assert design_code(studio) == "sfx.approval.no_binding"


@pytest.mark.parametrize("chosen,reason,code", [("AGENT", "x", "not_compared"), ("RULES", "  ", "no_reason")])
def test_a_decision_names_a_compared_class_and_a_reason(studio: Studio, chosen: str, reason: str, code: str) -> None:
    with pytest.raises(SfxError) as refused:
        decide(studio, compare(studio), chosen=chosen, reason=reason)
    assert refused.value.code == f"sfx.strategy.{code}"


def test_a_decision_on_an_older_comparison_is_refused(studio: Studio) -> None:
    older = compare(studio)
    compare(studio, summary="other", minute=2)
    with pytest.raises(SfxError) as refused:
        decide(studio, older)
    assert refused.value.code == "sfx.strategy.stale_comparison"
