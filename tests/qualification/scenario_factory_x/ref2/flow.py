# © Artur Czarnecki. All rights reserved.

"""SFS-W5-02 REF-2 through the public door: what REF-2 gives the factory, and the driven flow.

``python -m tests.qualification.scenario_factory_x.ref2.flow baseline --run-id ID`` drives the
deterministic scaffold as a development check. ``qualify --run-id ID --base-url URL`` drives the
agentic flow with a person and refuses while anything is missing. The factory has no REF-2
template; these are the words a user would state. The oracles of ``oracles`` judge a run of the
built solution against ``stubs`` (``run``), which this flow does not make.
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
from .dataset import build_dataset
from .runner import REQUIRED_DECISIONS, REQUIRED_RECORDS

REPO_ROOT = Path(__file__).resolve().parents[4]
TENANT, WORKSPACE, SCENARIO, WORK_ITEM = "tenant-a", "workspace-a", "ref2", "work-item-ref2"
OPERATOR, APPROVER = "user-operator", "user-approver"
CREATED_AT = "2026-01-01T00:00:00Z"
_SECURITY_CASES = ("REF2-C-06-tenant-crossover",)

DISCOVERY_ANSWERS = {
    "q.truth/G1": "The target system holds exactly one record per accepted order event, on every event.",
    "q.truth/G2": "Every event that is not delivered is in the dead-letter list with its reason.",
    "q.actors": "Operations analyst",
    "q.inputs": "Order events of one tenant from the source system",
    "q.outputs": "Order records in the target system\nDead-letter entries with a reason",
    "q.business_rules": "Deliver every order event exactly once to the target system of its own tenant",
    "q.decision_points": "Whether an event matches the known source schema",
    "q.integrations_required": "Order source system, read only\nOrder target system, write",
    "q.non_functional": "none",
}


def _truth_case(case: ReferenceCase) -> dict[str, Any]:
    kind = "SECURITY" if case.case_id in _SECURITY_CASES else "NEGATIVE"
    return truth.truth_case(
        case.case_id,
        kind=kind if case.negative else "POSITIVE",
        description=f"Synchronize the order events of case {case.case_id}.",
        expected_outcome=(
            f"{len(case.expected['effects'])} records delivered once, "
            f"{len(case.expected['dead_letters'])} events dead-lettered"
        ),
    )


def acceptance_truth(specification: Mapping[str, Any], cases: Sequence[ReferenceCase]) -> dict[str, Any]:
    return truth.acceptance_truth(specification, [_truth_case(case) for case in cases])


def flow_inputs(dataset: ReferenceDataset, *, run_id: str) -> FlowInputs:
    contract = dataset.cases[0].inputs["delivery_contract.json"]
    return FlowInputs(
        tenant_id=TENANT,
        workspace_id=WORKSPACE,
        scenario_id=SCENARIO,
        work_item_id=WORK_ITEM,
        operator_principal=OPERATOR,
        open_fields={
            "problem_text_untrusted": (
                "Order events have to reach a second system. Deliveries repeat, time out and fail, the "
                "source changes its schema without notice, and the data of two tenants must never mix."
            ),
            "language": "en",
            "domain": "operations",
            "business_objective": "Synchronize order events exactly once per tenant",
            "success_criteria": [
                {"criterion_id": "G1", "statement": "Every accepted order event has exactly one effect"},
                {"criterion_id": "G2", "statement": "Every other event is dead-lettered with its reason"},
            ],
            "data_classification": "INTERNAL",
        },
        scenario_slug="order_sync",
        specification_edits={"authority_level_requested": "L2"},
        mission_id="mission-1",
        acceptance_truth=lambda spec: acceptance_truth(spec, dataset.cases),
        sources=[
            *(
                truth.case_source(case, origin="REF-2 synthetic case input", withheld=("fault_plan.json",))
                for case in dataset.cases
            ),
            {
                "source_id": "src-1",
                "source_kind": "TEXT",
                "origin": "REF-2 synthetic delivery contract",
                "data_classification": "SYNTHETIC_LAB",
                "allowed_use_scope": "DISCOVERY_ONLY",
                "content_base64": base64.b64encode(contract).decode("ascii"),
            },
        ],
        claims=[truth.claim("BR-001", "http.request")],
        agents=[{"agent_id": "synchronizer", "role": "delivers order events", "lifecycle_state": "experimental"}],
        tools=[truth.tool("http.request", "WRITE")],
        integration_adapter_ref="order.stub.adapter",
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
        runner_id="SFS-W5-02",
        repo_root=REPO_ROOT,
        inputs=lambda run_id: flow_inputs(build_dataset(), run_id=run_id),
        approver=APPROVER,
        records=REQUIRED_RECORDS,
        decisions=REQUIRED_DECISIONS,
    )


if __name__ == "__main__":
    raise SystemExit(main())
