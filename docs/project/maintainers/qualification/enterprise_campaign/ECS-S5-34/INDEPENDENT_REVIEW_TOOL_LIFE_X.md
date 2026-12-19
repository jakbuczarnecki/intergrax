# ECS-S5-34: independent exact-revision review of TOOL-LIFE-X

| Field | Value |
| --- | --- |
| Specification | `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md`, block ECS-S5-34 |
| Authority | Operator approval of 2026-12-11: independent review for decision B1 (findings `EQOA-A2-001`, `EQOA-A2-002`), acceptance criteria unchanged |
| Reviewer identity | Claude Code session `3e8c8356-915e-4df3-afd5-02720ab5a2a4` (model `claude-sonnet-5-5`) |
| Reviewed revision | `889c64e6e51f48f4c2c48d5eea7b5c506b8df691` |
| Earlier acceptance baseline | `1548640708c850b3fbfca3f2db0e5ecfee4274dd` (ancestor of the reviewed revision, `git merge-base --is-ancestor` exit 0) |
| Scope | Roadmap section 3.0.5, TL1-TL15, as recorded in `TOOL_LIFE_X_PARENT_FORMAL_CLOSURE_RECONCILIATION.md` |
| Date | 2026-12-11 |
| **Verdict** | **NOT ACCEPTED** |

## Verdict basis

The pinned 67-test F8 inventory passes at the reviewed revision. The program is nevertheless not accepted:
D-1 shows a tool call that the caller was told had timed out and that executed afterwards, which
contradicts the bounded, deadline-controlled lifecycle of TL1, TL2 and TL9. TL15 (zero unresolved
mandatory blockers) therefore does not hold at this revision. D-2 and D-3 are further open items.

The earlier acceptance at `1548640708c8` cannot stand in for this revision: `git diff --shortstat`
over `intergrax/` between the two shows 982 changed files, including the invoker.

## Defects

Paths are relative to the repository root. `invoker.py` is `intergrax/runtime/nexus/tools/invoker.py`.

| ID | Severity | Location | Defect |
| --- | --- | --- | --- |
| D-1 | HIGH | `invoker.py:1939-1941`, `invoker.py:2006-2009` | On `FuturesTimeoutError` the submitted future is never cancelled. A call still queued in `_execution_pool` (`invoker.py:239`) is reported as timed out and runs later, when a worker frees up, including after the parent deadline. Reproduced for the path without a dependency boundary (probe below). The boundary path has the same missing cancel by code reading (`detach_if_still_running` only marks the attempt detached, `dependency_attempt_execution_boundary.py:461-472`); it was not probed. |
| D-2 | MEDIUM | `invoker.py:2189` | `invoke_sanctioned_physical_redrive`: output validation runs after the physical effect, outside the `try` blocks and before `coordinator.after_external_effect`. A validation error leaves the idempotency claim with neither `on_post_claim_exception` nor `after_external_effect`. The normal path validates inside its `try` (`invoker.py:1314`). By code reading; no test or probe. |
| D-3 | MEDIUM | `tests/unit/runtime/architecture/test_ee_final_arch_tool_side_effect_boundary.py:16-23,43-50` | The gate `test_ee_final_arch_approved_runtime_tool_invoker_construction_sites_exist` is red: it still lists `intergrax/runtime/nexus/engine/runtime_context.py`, now a re-export shim; construction is in `intergrax/runtime/execution/agent_runtime_context.py:402`. No product bypass was found from this, but a TL14 architecture gate does not pass. |
| D-4 | LOW | `invoker.py:1934-1935`, `invoker.py:1992-1999` | `bind_future` runs after a successful `submit`. In the first path it is outside the `try`, so a failure leaves the external-operation record `RUNNING`. In the boundary path a failure marks the operation failed and releases the permit while the worker runs. By code reading; triggering it needs an invalid operation id. |
| D-5 | LOW | `invoker.py:1488-1493` | `effect_started` is derived from the idempotency boundary, which exists only for side-effect calls with an idempotency key. A keyless side-effect call that fails after submit is returned as a plain tool error, never `ABANDONED` (certainty stays `UNCERTAIN`; `NOT_RETRY_SAFE` still limits it to one attempt). |
| D-6 | LOW | `invoker.py:254` | `close()` uses `shutdown(wait=True)` with no bound; a hung tool worker blocks shutdown indefinitely. |

### D-1 probe

A throwaway script outside the repository built a `RuntimeToolInvoker` with a 150 ms tool timeout,
set `_execution_pool` to one worker to saturate it deterministically, blocked call 1 and issued
call 2. Output:

```text
1 False timeout effects now: []
2 False timeout effects now: []
effects after release: [1, 2]
```

Call 2 was reported as `timeout` while it had not started, and then executed. With the default pool
size the same needs as many hung calls as there are workers.

## Claims checked against code

| Claim | Result at the reviewed revision |
| --- | --- |
| Attempt timeout is the minimum of contract timeout and remaining parent budget (TL1, TL2) | Confirmed (`invoker.py`, `_physical_attempt_timeout_after_admission_seconds`); defeated for queued work by D-1 |
| Dependency admission wait is bounded (TL1) | Confirmed: reject or `wait_timeout_seconds` in `local_dependency_concurrency_admission.py` |
| Automatic retry is bounded; non-retry-safe and keyless idempotent writes get one attempt (TL4, TL6) | Confirmed (`tool_operation_retry_classification.py`, `effective_max_retry_attempts`) |
| Uncertain non-idempotent outcome becomes `ABANDONED` (TL5) | Confirmed for timeout; see D-5 for exceptions |
| `H01-F015` submit-failure guard | Present (`invoker.py:1930-1933`); see D-4 for the following line |
| Cancellation (TL3) | Checked before each attempt and after a failed one; the termination port only cancels a not-yet-started future and is not called by the timeout path |

TL7, TL8, TL11, TL12 and TL13 were checked by tests only. TL10 was not verified (see limits).

## Commands and results

All runs in the foreground on Windows, `uv`, Python 3.12, no `-n`, explicit test files only.
`N` = `tests/unit/runtime/nexus/tools`, `E` = `tests/unit/runtime/external_operations`,
`P` = `tests/unit/tools/providers`, `A` = `tests/unit/runtime/architecture`.

1. F8 inventory, the 12 files of section 5 of `TOOL_LIFE_X_R4_FINAL_ROOT_CAUSE_AND_PARENT_ACCEPTANCE_EVIDENCE.md`,
   `uv run pytest <files> -q -p no:xdist`: **67 passed**.
2. Waves A-E, L3 and wiring, `uv run --extra mcp pytest <files> -q -p no:xdist`: `N/test_tool_life_x_batch_a_deadline_hierarchy.py`,
   `N/test_tool_life_x_batch_b_real_governance_authorization.py`, `N/test_tool_life_x_batch_b_retry_idempotency_unknown_outcome.py`,
   `N/test_tool_life_x_batch_c_stalled_abandoned_recovery.py`, `N/test_tool_life_x_c0_no_boundary_submit_failure_terminal.py`,
   `P/test_tool_life_x_batch_d_provider_resource_lifecycle.py`, `P/test_tool_life_x_batch_e_real_infrastructure_adversarial.py`,
   `P/test_tool_life_x_l3_r1_consolidated_qualification.py`, `P/test_tool_life_x_l3_r2_mcp_host_lifecycle_qualification.py`,
   `E/test_tool_life_x_l3_r10_commit_authority_loss_decision.py`, `E/test_tool_life_x_l3_r6_tenant_safe_external_operation_foundation.py`,
   `E/test_tool_life_x_l3_r7_certified_owner_loss_issuer.py`, `E/test_tool_life_x_l3_r8_sqlite_durable_revocation_shared_store.py`,
   `E/test_tool_life_x_l3_r9_authenticated_revocation_supervision.py`,
   `tests/unit/applications/test_tool_life_host_bootstrap_wiring.py`: **191 passed**.
3. An earlier run of command 2 that also included `P/test_tool_life_x_l3_physical_postgresql_qualification.py`:
   190 passed, 1 failed, 19 errors. The errors are `psycopg` not installed (the fixture fails closed by design).
   The failure was `test_l3_http_4xx_response_differs_from_lost_ack_uncertainty` (result `ABANDONED` instead of success).
   It then passed three times alone, once with its file, and in command 2. The cause was not established;
   the machine was running other pytest processes.
4. Gates, `uv run pytest <files> -q -p no:xdist`: `A/test_platform_execution_unification_u5_final_zero_bypass.py`,
   `A/test_platform_execution_unification_u2_tool_integration_side_effect_closure.py`,
   `A/test_ee_final_arch_tool_side_effect_boundary.py`, `A/test_harness_w4_r1_production_tool_boundedness_gate.py`:
   **20 passed, 1 failed** (D-3).

## Not verified

- TL10 and the PostgreSQL part of TL13: not run (no Docker under the Operator freeze, `psycopg` not installed).
- `P/test_tool_life_x_l3_physical_postgresql_qualification.py` has no passing result at this revision.
- G-A07 production activation is outside scope and was not examined.
- The tool-dispatch bypass check was a text search plus the gates above, not an exhaustive call-graph audit.

## Limits of independence

- The reviewer did not write the TOOL-LIFE-X code or its evidence in this session and had no prior
  session context about it. It is an AI model session; sessions of the same model family may have
  taken part in implementing the program, which the repository does not allow to be ruled out.
- The review was started by a campaign orchestrator session, which supplied the task, the starting
  documents and the revision. It did not supply an expected verdict.
- The earlier external review ("ChatGPT") was not available as a report and was not relied on.
- The tests run are the program's own; apart from the D-1 probe no new test was written.

## Effect on records

No product code, test, requirement or qualification status was changed. This file does not close
`EQOA-A2-001` or `EQOA-A2-002`; it records that the review for blocker B1 was performed and did not
accept the program. Currency blocker B3 is not discharged here: its runs belong to the joint
qualification revision (ECS-S6-01).
