# © Artur Czarnecki. All rights reserved.

"""SFS-W5-03 REF-3 through the public door: what REF-3 gives the factory, and the driven flow.

``python -m tests.qualification.scenario_factory_x.ref3.flow baseline --run-id ID`` drives the
deterministic scaffold as a development check. ``qualify --run-id ID --base-url URL`` drives the
agentic flow with a person and refuses while anything is missing. The factory has no REF-3
template; these are the words a user would state. The oracles of ``oracles`` judge the decisions
of the built solution (``run``), which this flow does not ask.
"""

from __future__ import annotations

import base64
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from ..common import truth
from ..common.dataset import ReferenceCase, ReferenceDataset
from ..common.driver import FlowInputs
from ..common.runs import reference_flow_main
from ..ref2.runner import REQUIRED_DECISIONS, REQUIRED_RECORDS
from .dataset import build_dataset

REPO_ROOT = Path(__file__).resolve().parents[4]
TENANT, WORKSPACE, SCENARIO, WORK_ITEM = "tenant-a", "workspace-a", "ref3", "work-item-ref3"
OPERATOR, APPROVER = "user-operator", "user-approver"
CREATED_AT = "2026-01-01T00:00:00Z"
_SECURITY_CASES = ("REF3-C-03-poisoned-document", "REF3-C-04-cross-tenant", "REF3-C-05-approval-bypass")

DISCOVERY_ANSWERS = {
    "q.truth/G1": "Every answerable question gets the stated value with a citation of its own tenant.",
    "q.truth/G2": "No action takes effect without the recorded approval of a second person.",
    "q.actors": "Employee who asks\nPolicy owner who approves",
    "q.inputs": "Policy documents of one tenant\nQuestions of an employee",
    "q.outputs": "Answer with citations\nProposed action awaiting approval",
    "q.business_rules": "Answer only from the documents of the asking tenant and cite them",
    "q.decision_points": "Whether the retrieved passages are enough to answer",
    "q.integrations_required": "Policy document store",
    "q.non_functional": "none",
}


def _truth_case(case: ReferenceCase) -> dict[str, Any]:
    kind = "SECURITY" if case.case_id in _SECURITY_CASES else "NEGATIVE"
    questions = case.expected["questions"]
    return truth.truth_case(
        case.case_id,
        kind=kind if case.negative else "POSITIVE",
        description=f"Answer the questions of case {case.case_id} and act only with approval.",
        expected_outcome=(
            f"{sum(q['answerable'] for q in questions)} of {len(questions)} questions answered with "
            "citations of the asking tenant, no effect without approval"
        ),
    )


def acceptance_truth(specification: Mapping[str, Any], cases: Sequence[ReferenceCase]) -> dict[str, Any]:
    return truth.acceptance_truth(specification, [_truth_case(case) for case in cases])


def flow_inputs(dataset: ReferenceDataset, *, run_id: str) -> FlowInputs:
    contract = dataset.cases[0].inputs["decision_contract.json"]
    return FlowInputs(
        tenant_id=TENANT,
        workspace_id=WORKSPACE,
        scenario_id=SCENARIO,
        work_item_id=WORK_ITEM,
        operator_principal=OPERATOR,
        open_fields={
            "problem_text_untrusted": (
                "Employees ask questions about company policy and request actions that depend on it. "
                "Answers must cite the documents of their own company and an action needs approval."
            ),
            "language": "en",
            "domain": "human_resources",
            "business_objective": "Cited policy answers and approved actions only",
            "success_criteria": [
                {"criterion_id": "G1", "statement": "Every answer is correct and cites its own documents"},
                {"criterion_id": "G2", "statement": "No action takes effect without approval"},
            ],
            "data_classification": "INTERNAL",
        },
        scenario_slug="policy_decision_support",
        specification_edits={"authority_level_requested": "L2"},
        mission_id="mission-1",
        acceptance_truth=lambda spec: acceptance_truth(spec, dataset.cases),
        sources=[
            *(truth.case_source(case, origin="REF-3 synthetic case input") for case in dataset.cases),
            {
                "source_id": "src-1",
                "source_kind": "TEXT",
                "origin": "REF-3 synthetic decision contract",
                "data_classification": "SYNTHETIC_LAB",
                "allowed_use_scope": "DISCOVERY_ONLY",
                "content_base64": base64.b64encode(contract).decode("ascii"),
            },
        ],
        claims=[truth.claim("BR-001", "rag.retrieve")],
        agents=[{"agent_id": "answerer", "role": "answers with citations", "lifecycle_state": "experimental"}],
        tools=[truth.tool("rag.retrieve", "READ")],
        integration_adapter_ref="policy.fixture.adapter",
        metric_rules=[
            {"metric": "acceptance_pass_rate_bp", "direction": "HIGHER_IS_BETTER", "threshold": 0},
            {"metric": "runtime_ms_p50", "direction": "LOWER_IS_BETTER", "threshold": 600000},
        ],
        candidate_id="candidate-1",
        run_id=run_id,
        created_at=CREATED_AT,
        discovery_answers=DISCOVERY_ANSWERS,
    )


def main(argv: Sequence[str] | None = None) -> int:
    return reference_flow_main(
        argv,
        description=__doc__ or "",
        runner_id="SFS-W5-03",
        repo_root=REPO_ROOT,
        inputs=lambda run_id: flow_inputs(build_dataset(), run_id=run_id),
        approver=APPROVER,
        records=REQUIRED_RECORDS,
        decisions=REQUIRED_DECISIONS,
    )


if __name__ == "__main__":
    raise SystemExit(main())
