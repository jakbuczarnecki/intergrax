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

1. **AHS-W2-06: accepted (LAB)** with the findings listed below. The reviewer's repair condition concerned decision 2; B-1 and B-2 sit in the measurement path, and decision 1 was taken with them known.
2. **Per-scenario root execution design ([`AHS_XP_01_ROOT_EXECUTION_RECORD.md`](../ahe_w0/AHS_XP_01_ROOT_EXECUTION_RECORD.md), remaining item 3): accepted (LAB) on a condition.** The condition: the B-1 and B-2 repairs, with passing tests, are merged into `ahe-integration`. **Until then this acceptance is not in force.** The merge is `e774774a3643242629571d870e4cabd5a44ca794` (repairs `75a425e7e5` and `b1fa2644ab`); the decision is in force from the moment `ahe-integration` contains it. Fulfilment is shown by the merge commit and its test results, not by another record.

## Findings

| Id | Severity | Finding | Disposition |
|---|---|---|---|
| B-1 | MAJOR | A failed search was sealed as "keep the baseline" | Repaired: the campaign seals a search only when `ended_normally` holds and halts otherwise (`campaign.py`); condition of decision 2 |
| B-2 | MAJOR | The deadline was not enforced between the scenarios of an arm | Repaired: `CanonicalAdasRootExecutionAdapter` recomputes the time left before each scenario and dispatches none after the deadline; `W2TrialRunner` releases the reservation of an undispatched one; condition of decision 2 |
| A-2 | MAJOR (D-W2-3 residual) | Effective model settings are not attested by Execution | Repaired on the sending side: `LabW7Host` records the settings of each call and refuses a call that differs from the pinned ones. This shows what this process passes to the adapter, not what the vendor applied, so the attestation by the Execution owner **stays open** |
| A-1 | MAJOR | The W7 lab host runs with `production_mode=False` and without the W3 selection and validation (`LabW7Host.wiring` in `scripts/qualification/ahe_w7/lab_host.py`: `W2SearchSettings.production_mode`, `selection`, `validation_evaluator`); selection is the canonical comparison | Not repaired. Production mode needs at least three runs per arm and does not fit the cap of 120 root executions per search. Stated as a limit in the [W7 protocol](../ahe_w7/AHS_W7_01_MEASUREMENT_PROTOCOL.md), section 5.1a |
| A-3 | MINOR | Parallel probing is not asserted | Test added (`test_ahs_w2_06_full_lifecycle.py`: peak parallel runs) |
| A-4 | MINOR | The skipped-stage negative exists for retrieval only | Test added (`test_the_lifecycle_check_fails_for_each_required_stage`) |
| B-5 | MINOR | No test for a scenario that raises or is cancelled | Tests added (`test_ahs_w7_scenario_dispatch.py`) |
| A-5 | MINOR | Production mode does not check the ledger type | Accepted LAB residual |
| B-3 | MINOR | Cancelling an arm loses the partial amounts, which settle as unknown (conservative) | Accepted LAB residual |
| B-4 | MINOR | The arm id looks like an execution id but has no Execution record; the real ids are in `execution_ids` | Accepted LAB residual |
| B-6 | MINOR | Stale text in the XP-01 record | Corrected in the XP-01 record with this record |

## Evidence of the repairs

These are logs and diffs read by the orchestrator. **No second independent review was made of the repairs.** The writer of this record checked in the merged code that each repair and test named above is there; it ran no tests.

- Commits `75a425e7e5` and `b1fa2644ab`, both diffs read by the orchestrator; merged by `e774774a3643242629571d870e4cabd5a44ca794`.
- Red before the repair, first commit: 37 failed, 46 passed, 1 skipped (`test_ahe_w7_campaign.py`, `test_ahs_w7_lab_host_path.py`).
- Red before the repair, second commit: 4 failed, 18 passed, 1 skipped. This run covers only `test_ahs_w7_lab_host_path.py`. `test_ahe_w7_campaign.py` failed at import then (`CallEvidence` missing), so it gives no behavioural red for the second commit.
- Ten-file run during the first commit: 333 passed, 1 failed, 1 skipped. The failure was a wrong call in a newly written assertion of `test_ahs_w2_06_full_lifecycle.py`; after its fix that file gave 15 passed.
- Final run at `b1fa2644ab`: 111 passed, 1 skipped, exit 0, for `test_ahe_w7_campaign.py`, `test_ahs_w7_lab_host_path.py`, `test_ahs_w7_scenario_dispatch.py`, `test_ahs_w2_06_full_lifecycle.py`. The skip (`test_ahs_w7_lab_host_path.py:388`) needs the `anthropic` package and must run with the `llm-anthropic` extra before the freeze. The other files of the ten-file run were not rerun at `b1fa2644ab`.
- The code changed after the qualification SHA `8fb79b51f5`, so the affected checks are repeated selectively in Phase C (specification 1.8a rule 3).

## Limits

- The owner accounting gives no cross-process admission guarantee. Never run two campaign processes on one state directory.
- No test was run for the review or for this record.
- A search that raises any exception other than `InfrastructureLost` journals no call evidence.
- The reviewer was an automated agent started by the deciding orchestrator. This is no organizational independence.
- This record does not authorize a measurement run, model call or spend, does not give the live Memory consent, and does not freeze the W7 protocol.
