# AFS-W7-17 D2-01 - owner fields (R12, ruling 7), R10 StepRetryBudget owner record (ruling 5), REL-01 condition

Item: AFS-W7-17 (package D2). Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md`.
Code reference: M3'''' = `62568be1ca2cd33e0d5365ce842372a41a72ce04`. Docs written on `development` at `2f641205cc`.
Rulings cited: `OD-AF-28-W7-RULINGS-VARIANT-A-2026-12-19.md` (R10, R12) and `OD-AF-38-W7-ROW-AUDIT-RULINGS-M3P5-2026-12-20.md` (rulings 5 and 7; published in a separate PR).
Status: record of facts and rulings. No row is marked PASS here; no qualification status is claimed; no acceptance criterion changes.
Sources of the gaps: audit reports `a44362b8` (REL/SEC) and `a2e91ac5` (PRD/REG), `.tmp/session/w7/audit_reports/`.

## 1. Owner fields written into the matrix (R12, ruling 7)

OD-AF-28 R12 ruled: A part = ARCH-FREEZE (`T-B7-PROMOTE-SEC` / `-REL`); B part = PROD-Q (as mapped); chain consumer PRD-11 owned by the PRD family (W7-15).
OD-AF-38 ruling 7 ruled: FRZ-PRD-12 part A = ARCH-FREEZE, part B = PROD-Q (checklist l.95 vehicle).
`ARCH_FREEZE_FRZ_ACCEPTANCE_MATRIX.md` (column `semantic_owner`) carried `UNASSIGNED (EQOA-A7-033[, A7-023])` on these rows. This package replaces that text:

| Row | matrix line | owner now written | ruling |
| --- | --- | --- | --- |
| FRZ-SEC-09 | 459 | A part ARCH-FREEZE `T-B7-PROMOTE-SEC`; B part PROD-Q | R12 |
| FRZ-REL-08 | 473 | A part ARCH-FREEZE `T-B7-PROMOTE-REL`; B part PROD-Q; chain consumer FRZ-PRD-11 | R12 |
| FRZ-REL-09 | 474 | as REL-08 | R12 |
| FRZ-REL-10 | 475 | as REL-08 | R12 |
| FRZ-REL-11 | 476 | as REL-08 | R12 |
| FRZ-PRD-11 | 509 | owner: PRD family (W7-15) as the A7-033 chain consumer; A part ARCH-FREEZE `T-B7-PROMOTE-PRD`; B part PROD-Q | R12 (consumer) |
| FRZ-PRD-12 | 510 | A part ARCH-FREEZE `T-B7-PROMOTE-PRD`; B part PROD-Q | ruling 7 |

What this does not do: the B parts stay OPEN under X-1 (OD-AF-27, DP-34/35). The `PASS_condition` columns are unchanged (they still require independent PASS). The audit class for PRD-12 was "D, or O if the Operator rejects the checklist l.95 vehicle"; ruling 7 is that Operator ruling, so the remaining gap on the owner field is closed by text; the row's other deltas stay as the audit recorded them.

## 2. R10: StepRetryBudget is an independent mechanism (ruling 5; FRZ-REL-02, FRZ-REL-07)

Background. R10 designated `intergrax/contracts/retry_budget.py` the single owner and asked the auditor to confirm by import graph that the other budgets derive from it. The audit at M3'''' found the import check fails for `StepRetryBudget` (fallback (b) of the plan). OD-AF-38 ruling 5 rules fallback (b): `StepRetryBudget` is an independent mechanism; this record is its owner record.

Facts (read in the tree at `2f641205cc`; `git diff 62568be1..2f641205cc -- intergrax tests scripts` is empty, so the code read is the M3'''' code):

| Mechanism | Path | Relation to `contracts/retry_budget.py` |
| --- | --- | --- |
| Provider retry budget contract (owner) | `intergrax/contracts/retry_budget.py` ("Answers only whether another physical provider attempt may begin for a logical call", module docstring) | owner |
| Provider budget port adapter | `intergrax/llm_adapters/_shared/provider_retry_budget.py:8` imports `RetryBudgetPort` | derives |
| Local provider budget | `intergrax/runtime/resilience/local_provider_retry_budget.py:11` imports from `contracts.retry_budget` | derives |
| Per-step retry budget | `intergrax/runtime/reliability/step_retry_budget.py` ("Per-step retry budget enforcement (IDEAL-22.6)"): a frozen dataclass `StepRetryBudget(max_retries, retries_used)` with `can_retry()` and `consume()`; imports only `dataclasses` | independent, no import relation |

- Scope of `StepRetryBudget`: one step or node. `docs/project/maintainers/architecture/NPSC_5E_RECOVERY_CHECKPOINT_RETRY_ARCHITECTURE.md:66` lists "Step/node retry: Nexus step policy (`StepRetryBudget`, graph node `RetryPolicy`)" as a separate row from provider retry, and l.98 states "Separate budgets (not collapsed): `StepRetryBudget.max_retries`, `RetryPolicy.max_retries` (agent), `RetryCoordinator.max_run_retries`, worker `RetryPolicy.max_retries`".
- It does not mint attempts: `tests/unit/runtime/architecture/test_npsc5e_r1_execution_retry_attempt_semantics.py:222-230` (`test_r1_step_retry_budget_does_not_mint_attempt`) asserts `AttemptId` is absent from `step_retry_budget.py`.
- Production importers: a text search of `intergrax/` finds no module that imports `step_retry_budget` other than the file itself; the importers are tests (`tests/unit/runtime/architecture/test_ideal_harness_l3_w2_depth_gate.py:37`, `test_npsc5e_r1_execution_retry_attempt_semantics.py:53`, `test_npsc5e_r1_final_retry_attempt_qualification.py:53`).

Owner record (ruled, OD-AF-38 ruling 5):
- Owner of provider retry budgets: `intergrax/contracts/retry_budget.py` (R10); the two provider budgets above are implementations of that contract.
- Owner of per-step retry budget: `intergrax/runtime/reliability/step_retry_budget.py`, an independent mechanism with a different scope (step, not provider attempt). It is not consolidated; no code changes.
- Register entry: this record is the register entry for R10 fallback (b). EQOA-A4-034 (LOW, owner HARNESS-W4 / PROD-Q, `ENTERPRISE_CAMPAIGN_REQUIREMENT_TRACE.md:375`) is the originating finding.

Remaining on the rows (not closed here):
- FRZ-REL-02: `OPEN - D` closes with this record being accepted by the next independent row audit; the audit's other required items on REL-02 are none beyond the R10 import check and the owner-doc record.
- FRZ-REL-07: `OPEN - E`: the A4-032 negative tests (OTLP empty endpoint, STRICT without sandbox manager, guardrail downgrade) were not found in any M3'''' run, and the D3-R004 f08 node is ENV-red (P4_ci, provider SDK extras absent). Closing needs those runs with the provider extras at the freeze SHA (for example in CI).

## 3. FRZ-REL-01: MCP R-P7-04 carried as an explicit condition

The audit found the PASS condition (matrix `PASS_condition`, l.466: "MCP R-P7-04 (no server-side deadline) carried as an explicit condition") has no counterpart in the checklist l.235 evidence cell.
Fact: the condition is already in the matrix row (l.466, `PASS_condition`). The checklist row (`PLATFORM_ENTERPRISE_FREEZE_ACCEPTANCE_CHECKLIST.md` l.235) is owned by package D1 and is not edited here.
Condition as recorded for the row: the REL-01 timeout-ownership claim covers the platform tool deadline hierarchy (TOOL-LIFE-X, `15486407...`, section 3.0.5); the MCP server-side path has no server-side deadline (R-P7-04), so the claim does not extend to a deadline enforced on the MCP server side.
Cross-package edit list entry (for D1): checklist l.235, append "Condition: MCP R-P7-04 (no server-side deadline) is carried as an explicit condition of this row; see `w7_records/AFS_W7_D2_01_OWNER_FIELDS_R10_REL01_RECORD.md` section 3."
Row state: `OPEN - D` until that checklist text lands and the independent audit re-grades the row.

## 4. Open items on these rows that no document edit closes

| Row | Item | Class | What closes it |
| --- | --- | --- | --- |
| REL-03, REL-05, SEC-01, SEC-09 | R9 A-part statements (single-node claim, strict-host artifact-store responsibility statement and fail-closed gate, legacy CREATE inventory, per-provider cancellation statement); GCA restart/recovery qualification (checklist l.225) | D+E | statements plus a qualification run at the freeze SHA; not part of D2 |
| REL-06, REL-07, REL-11 | provider-SDK nodes ENV-red at M3'''' (`test_d3_f01_stream_guard`, `test_d3_f02_refusal_paths`, `test_d3_f08_langchain_ollama_stream`) | E | run with the provider-SDK extras at the freeze SHA |
| SEC-05 | AW-7C PHYSQ replay (R11) | E | a qualified Linux substrate; stays OPEN |
