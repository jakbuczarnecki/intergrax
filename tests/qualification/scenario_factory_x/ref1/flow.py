# © Artur Czarnecki. All rights reserved.

"""What REF-1 gives the factory: the problem, the acceptance truth and declared claims.

These are inputs through the public door, as a user would state them; the factory has no
REF-1 template. A criterion holds one positive case, so only a representative case per
outcome can be planned; ``planned_cases`` names them and every other case stays undriven.
"""

from __future__ import annotations

import base64
from collections.abc import Mapping, Sequence
from typing import Any

from ..common import truth
from ..common.dataset import ReferenceCase, ReferenceDataset
from ..common.driver import FlowInputs
from .outputs import OUTPUT_CONTRACT

TENANT, WORKSPACE, SCENARIO, WORK_ITEM = "tenant-a", "workspace-a", "ref1", "work-item-ref1"
OPERATOR, APPROVER = "user-operator", "user-approver"
#: One per outcome class: match, duplicate, missing and unknown PO, malformed, mismatch, VAT, injection.
PLANNED_CASE_IDS = (
    "correct_pl_table_00", "duplicate_1", "missing_po_1", "unknown_po_1",
    "malformed_1", "unit_price_1", "vat_1", "injection_price",
)  # fmt: skip
CREATED_AT = "2026-01-01T00:00:00Z"


def planned_cases(dataset: ReferenceDataset) -> tuple[ReferenceCase, ...]:
    return tuple(dataset.case(case_id) for case_id in PLANNED_CASE_IDS)


def _truth_case(case: ReferenceCase) -> dict[str, Any]:
    kind = "SECURITY" if case.oracle_ids[0] in ("REF1-O-04", "REF1-O-07") else "NEGATIVE"
    reasons = ", ".join(case.expected["reason_codes"]) or "none"
    return truth.truth_case(
        case.case_id,
        kind=kind if case.negative else "POSITIVE",
        description=f"Validate the invoice of case {case.case_id} and report the outcome.",
        expected_outcome=f"{case.expected['decision']} (reasons: {reasons})",
    )


def acceptance_truth(specification: Mapping[str, Any], cases: Sequence[ReferenceCase]) -> dict[str, Any]:
    return truth.acceptance_truth(specification, [_truth_case(case) for case in cases])


def flow_inputs(dataset: ReferenceDataset, *, run_id: str) -> FlowInputs:
    cases = planned_cases(dataset)
    sample = base64.b64encode(OUTPUT_CONTRACT.encode("utf-8")).decode("ascii")
    return FlowInputs(
        tenant_id=TENANT,
        workspace_id=WORKSPACE,
        scenario_id=SCENARIO,
        work_item_id=WORK_ITEM,
        operator_principal=OPERATOR,
        open_fields={
            "problem_text_untrusted": (
                "Supplier invoices are checked by hand against existing purchase orders and goods "
                "receipts. Duplicates, unknown orders, mismatches and wrong VAT must reach a person."
            ),
            "language": "en",
            "domain": "finance",
            "business_objective": "Validate supplier invoices without ERP writes",
            "success_criteria": [{"criterion_id": "G1", "statement": "Every invoice gets the correct outcome"}],
            "data_classification": "INTERNAL",
        },
        scenario_slug="invoice_validation",
        specification_edits={"authority_level_requested": "L2"},
        mission_id="mission-1",
        acceptance_truth=lambda spec: acceptance_truth(spec, cases),
        sources=[
            {
                "source_id": "src-1",
                "source_kind": "TEXT",
                "origin": "REF-1 synthetic output contract",
                "data_classification": "SYNTHETIC_LAB",
                "allowed_use_scope": "DISCOVERY_ONLY",
                "content_base64": sample,
            }
        ],
        claims=[truth.claim("BR-001", "document.parse")],
        agents=[{"agent_id": "matcher", "role": "matches", "lifecycle_state": "experimental"}],
        tools=[truth.tool("document.parse", "NONE")],
        integration_adapter_ref="erp.adapter",
        metric_rules=[
            {"metric": "acceptance_pass_rate_bp", "direction": "HIGHER_IS_BETTER", "threshold": 0},
            {"metric": "runtime_ms_p50", "direction": "LOWER_IS_BETTER", "threshold": 600000},
        ],
        candidate_id="candidate-1",
        run_id=run_id,
        created_at=CREATED_AT,
    )
