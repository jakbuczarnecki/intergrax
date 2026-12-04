# T-IGX-105-A — AHE W2 Propose-Probe-Compose: plan and ticket preparation

## Scope

Preparation only, under **OD-AHE-W2 option A (staged)** with D-1..D-4 as accepted by the Operator: register the AHE W2 plan and this ticket. Write set: `governance/tickets/T-IGX-105-A.md` and `governance/tickets/plans/PLAN_T-IGX-105-A.md`.

Canonical plan: [`plans/PLAN_T-IGX-105-A.md`](plans/PLAN_T-IGX-105-A.md).

W2 status is **PLANNED**; execution is **NOT started**. Staging: W2-B01 execution only after AHE-0004 is accepted; W2-B02 and W2-B03 additionally after W1 formal acceptance. W2-B01 is also **BLOCKED** until the Operator re-decides D-1: the described governed prompt/instruction reference field was not found (plan, section 2).

## Plan digest

Plan digest: 34ca6faf71e0c23ed89bebc76e86da3557a2e1f7c79c45b196855bc462dfd3e1

Plan: governance/tickets/plans/PLAN_T-IGX-105-A.md

## Test contract

- `uv run --no-sync python scripts/governance/plan_digest.py governance/tickets/plans/PLAN_T-IGX-105-A.md`
- `uv run python -m scripts.governance.igx_gov ticket`

Batch execution gates are listed in the plan, section 9; none of them is run or claimed by this ticket.

## Out of scope

Product or test code; File Exchange SPEC or sequence reservation; delivery-method enrollment or changes to delivery mechanisms; execution of W2-B01..B03; AHE-0004 work; roadmap or ADAS register updates; production activation, promotion, trusted memory publication or external effects; W3 and later waves; F-AHE-08 settlement; `96079e545` disposition; any G6/IIAC verdict.

## Approved

Pending - reserved for the Operator.

## Lifecycle state

plan_pending
