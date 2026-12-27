# © Artur Czarnecki. All rights reserved.

"""Bindings of a plan to the platform runners; execution belongs to SFS-W2-06.

Business cases run through ``intergrax.eval.EvalRunner``. Architecture conformance and
proofs stay with their platform owners, named here by entry point.
"""

from __future__ import annotations

from typing import Protocol

from intergrax.eval.eval_case import EvalCase
from intergrax.runtime.execution.agent_runtime_io import RuntimeRequest

from agents.scenario_factory.contracts import ScenarioTestPlan, TestCase
from agents.scenario_factory.discovery.errors import ScopeMismatchError

CONFORMANCE_ENTRY_POINT = "scripts.proof.scenario_architecture_conformance:assert_scenario_application_architecture"
PROOF_SUITE_ENTRY_POINT = "scripts.proof.intergrax_proof_runner:run_suite"


class RuntimeRequestFactory(Protocol):
    """Turns a test case and its fixture into the request the candidate receives."""

    def build(self, plan: ScenarioTestPlan, case: TestCase) -> RuntimeRequest: ...


def to_eval_cases(plan: ScenarioTestPlan, factory: RuntimeRequestFactory) -> tuple[EvalCase, ...]:
    """Eval cases of every exact-outcome test; ``PERFORMANCE`` cases are measured, not matched."""
    plan.verify_digest()
    cases: list[EvalCase] = []
    for case in plan.test_cases:
        if case.kind == "PERFORMANCE":
            continue
        request = factory.build(plan, case)
        if (request.tenant_id, request.workspace_id) != (plan.tenant_id, plan.workspace_id):
            raise ScopeMismatchError(f"request of {case.test_id} leaves the plan's tenant scope")
        cases.append(
            EvalCase(
                case_id=case.test_id,
                runtime_request=request,
                expected_output=case.expected_outcome,
                description=case.description,
                tags=(case.kind, *case.acceptance_criterion_ids),
            )
        )
    return tuple(cases)
