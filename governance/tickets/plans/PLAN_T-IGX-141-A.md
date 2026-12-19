# PLAN T-IGX-141-A - TENANT-X R1: restore the lost sandbox tenant mechanism registration

Base: `development` @ b800d72c684097ecb7ae8259395b0e8efc7d158f. Branch: `sdd/t-igx-141` (worktree `_wt/intergrax/t-igx-141`).

## Goal

Turn these four nodes green with test-support changes only:

1. `tests/qualification/tenant_x/test_tenant_x_r1_current_head.py::test_tx_r1_head_q01_inventory_reconciles_twenty_two_mechanisms` (TEN-IDENTITY)
2. `tests/qualification/tenant_x/test_tenant_x_final_current_head.py::test_tx_final_head_q01_final_ready_for_audit` (TEN-FINAL)
3. `tests/qualification/tenant_x/test_tenant_x_final_fast.py::test_tx_final_q06_report_ready_for_audit`
4. `tests/qualification/tenant_x/test_tenant_x_final_r1_integrity.py::test_tx_final_r1_q21_post_acceptance_head_drift_does_not_block_current_head_readiness`

## Root cause (static git evidence)

- `5af2dea8d` (T-IGX-051-A) added the hosted sandbox session tenant binding in `wire_application_environment`.
- `f3106110a` (T-IGX-051-A) added the AST rule that classifies that binding as mint-positive and registered the mechanism
  in `_r1_authority_resolutions.py` (frozen id and resolution branch).
- Merge `4d339bc21` (`af-w3/tenant-a` into `development`) dropped the registration: the id is present in its first parent
  and absent from the result. The AST rule survived. Inventory therefore yields 22 mechanisms against 21 frozen, and the
  unregistered mechanism falls through to the `No R1 overlay` blocker resolution.

Nodes 1 and 2 were observed red at `938d71c66`; no later commit up to `8cc514cbb` touched
`tests/qualification/tenant_x` or `environment_wiring.py`. Nodes 3 and 4 are recorded red in T-IGX-051-A and were not
re-run for this plan. That nodes 2-4 follow from the missing registration is an inference until the run after
implementation.

## Write set

- `tests/qualification/tenant_x/_r1_authority_resolutions.py`
- `governance/tickets/T-IGX-141-A.md`
- `governance/tickets/plans/PLAN_T-IGX-141-A.md`

Zero product code. Read-only: `intergrax/`, `agents/`, `applications/` and all other files under `tests/`.

## Change

1. Add to `R1_FROZEN_P0_AUTHORITY_MECHANISM_IDS`, immediately before the first
   `decision_finalization_conformance.py` entry (inventory order):
   `EXECUTION|ROOT_TENANT_SELECTION|domain:runtime_request_execution|intergrax/applications/_shared/environment_wiring.py::mint_positive::wire_application_environment`.
   The count constant is derived and becomes 22.
2. Restore in `_resolution_for` the branch for `environment_wiring.py` + `mint_positive` as in `f3106110a`:
   owner `APPLICATION_BOUNDARY`, scope `host_composition_sandbox_tenant`, scope evidence `STRUCTURAL_CURRENT_HEAD`,
   owner disposition `OWNER_CONFIRMED`, class `APPLICATION_LOCAL_INGRESS`, canonical contract `environment_wiring.py`.
3. Before keeping the restored evidence strings, check them against current `wire_application_environment`: the tenant is
   host-normalized, passed to `resolve_hosted_sandbox_session`, a production wiring with a sandbox host and no tenant
   fails closed, and the lab-only fallback is reachable only when wiring does not fail closed. Correct the wording if the
   code differs; if the class `APPLICATION_LOCAL_INGRESS` is not supported by the code, stop.
4. The retired `literal_rewrite::wire_application_environment` id stays retired. No classifier or AST rule change.

## Tests (sequential, one process each)

1. `uv run pytest` with the four nodes above.
2. `uv run pytest tests/qualification/tenant_x`.
3. `uv run ruff check tests/qualification/tenant_x/_r1_authority_resolutions.py` and `ruff format --check` on the same file.
4. `uv run python -m scripts.governance.igx_gov ticket`.

## Stop conditions

Escalate, without widening the write set, if: any of the four nodes stays red after the change; another node under
`tests/qualification/tenant_x` that passes at base turns red; a green result needs a change to a test assertion, a
classifier, an AST rule or product code.

## Delivery

One commit on `sdd/t-igx-141` with the `Ref:` trailer, then push and PR after `igx_gov ticket` passes. Merge, integration,
independent review and any TENANT-X or II-W0-05 acceptance stay outside this ticket. Green tests are not G6 and not a
control PASS for II-W0-05.
