# AHS-W2-06 and per-scenario root execution: acceptance record (LAB scope)

Specification: [`ADAPTIVE_HARNESS_DELIVERY_SPECIFICATION.md`](../../delivery-specifications/ADAPTIVE_HARNESS_DELIVERY_SPECIFICATION.md) (AHS-W2-06, AHS-XP-01).

This record edits no register, roadmap status, specification or qualification report, and it turns no reviewer verdict into PASS.

## Authority, date, binding

- **Authority:** delegation by the Operator. On 2026-12-27 the Operator wrote in chat, in Polish; English rendering: "I give consent - run the roadmap autonomously to the end without asking me questions".
- **Who decided:** the campaign orchestrator session took both decisions below under that delegation, choosing the recommended option. **The Operator was not asked about these two items and did not name them.** This is not an Operator approval of either item.
- **Date:** 2026-12-27.
- **Code reviewed:** `4e214013a6013044603645621e7c1021796646b0`.
- **Scope:** LAB scope. Nothing here is a STRICT or PRODUCT qualification.

## Review

On 2026-12-27 a separate read-only agent (`igx-reviewer`) read the code at `4e214013a6`. It ran no tests. It was started by the same orchestrator, so there is no organizational independence.

| Item | Reviewer verdict |
|---|---|
| AHS-W2-06 | PASS_WITH_FINDINGS |
| Per-scenario root execution | PASS_WITH_FINDINGS; the reviewer's condition: B-1 and B-2 are repaired before owner acceptance |

## Decisions

1. **AHS-W2-06: accepted (LAB)** with the findings listed below.
2. **Per-scenario root execution design ([`AHS_XP_01_ROOT_EXECUTION_RECORD.md`](../ahe_w0/AHS_XP_01_ROOT_EXECUTION_RECORD.md), remaining item 3): accepted (LAB) on a condition.** The condition: the B-1 and B-2 repairs, with passing tests, are merged into `ahe-integration`. **Until then this acceptance is not in force.** Fulfilment is shown by the merge commit and its test results, not by another record.

## Findings

| Id | Severity | Finding | Disposition |
|---|---|---|---|
| B-1 | MAJOR | A failed search was sealed as "keep the baseline" | Being repaired on `ahe-w7-path-fixes`; condition of decision 2 |
| B-2 | MAJOR | The deadline was not enforced between the scenarios of an arm | Being repaired on `ahe-w7-path-fixes`; condition of decision 2 |
| A-2 | MAJOR (D-W2-3 residual) | Effective model settings are not attested by Execution | Being repaired on `ahe-w7-path-fixes`. The repair shows what this process passes to the adapter, not what the vendor applied, so the attestation by the Execution owner **stays open** |
| A-1 | MAJOR | The W7 lab host runs with `production_mode=False` and without the W3 selection and validation (`scripts/qualification/ahe_w7/lab_host.py:309`, `:322-325`); selection is the canonical comparison | Not repaired. Production mode needs at least three runs per arm and does not fit the cap of 120 root executions per search. Stated as a limit in the [W7 protocol](../ahe_w7/AHS_W7_01_MEASUREMENT_PROTOCOL.md), section 5.1a |
| A-3 | MINOR | Parallel probing is not asserted | Test to be added on `ahe-w7-path-fixes` |
| A-4 | MINOR | The skipped-stage negative exists for retrieval only | Test to be added on `ahe-w7-path-fixes` |
| B-5 | MINOR | No test for a scenario that raises or is cancelled | Test to be added on `ahe-w7-path-fixes` |
| A-5 | MINOR | Production mode does not check the ledger type | Accepted LAB residual |
| B-3 | MINOR | Cancelling an arm loses the partial amounts, which settle as unknown (conservative) | Accepted LAB residual |
| B-4 | MINOR | The arm id looks like an execution id but has no Execution record; the real ids are in `execution_ids` | Accepted LAB residual |
| B-6 | MINOR | Stale text in the XP-01 record | Corrected in the XP-01 record with this record |

## Limits

- The owner accounting gives no cross-process admission guarantee. Never run two campaign processes on one state directory.
- No test was run for the review or for this record.
- The reviewer was an automated agent started by the deciding orchestrator. This is no organizational independence.
- This record does not authorize a measurement run, model call or spend, does not give the live Memory consent, and does not freeze the W7 protocol.
