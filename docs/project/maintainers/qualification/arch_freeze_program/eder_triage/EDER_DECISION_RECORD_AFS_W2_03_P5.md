# EDER decision record and pre-G2 product fix list (AFS-W2-03-P5)

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md`
Tree: `25c18d302` (development after #1776). Implementer session: `local_a107a227-4b62-4408-a894-686a2b04748a`.
Author is the implementer; this is not an independent read. No product file is changed by this PR.

## Basis

On 2026-12-13 the Operator ordered, relayed by the orchestrator: take the recommended answer for every decision and continue the roadmap to the end. This record does not sign for the Operator. The order accepts each row's written recommendation; it does not replace the evidence a closure needs. The decision register is recorded by another worker.

## What the merge guard accepts

The guard accepts agent-recorded closures with evidence, evidence notes and owner assignment. `EXCEPTION_ACCEPTED`, `ACCEPTED_*`, `DEFERRED_*` and unlisted fields are Operator tier. So the many "accept as residual" rows of the 258-row operator list stay open here; the missing step is one Operator-tier PR that sets `EXCEPTION_ACCEPTED` with its acceptance record. No row is closed by this PR: rows with evidence carry an evidence note and keep their state, because the reader that closes them must not be the author.

## Part B result

| Change | Rows |
|---|---|
| `owner_ref` PROD-Q -> OPERATOR (orchestrator's choice under the delegation) | EDER-D-0296, D-0325, D-0327, D-0380 |
| evidence submitted, state unchanged (the register test allows only INGESTED, TRIAGED, CLOSED; no VERIFYING) | EDER-F-0112, F-0114, F-0115, D-0085 |
| evidence note only (state unchanged) | F-0111, F-0113, F-0118, F-0126, F-0127, F-0136, F-0140, F-0141, F-0144, F-0145, D-0072 |
| open, named missing step (13 rows) | EDER-D-0477, 0481, 0486, 0488, 0491, 0492, 0494, 0496, 0499, 0500, 0501, 0535, 0562 |

Gate transcript: `EDER_P5_GATE_RUNS.txt` (four gate scripts exit 0; 16 tests passed).

### Named rows

Each closure_condition asks for a tracked audit or acceptance record, a requalification (AFS-W7-05 / AFS-W7-09), or an Operator `EXCEPTION_ACCEPTED`. A roadmap ledger line is not a tracked record. Name search over `docs/` finds none for these stages. Closure_conditions are untouched.

| Row | Stage | Missing step |
|---|---|---|
| D-0477 | EBH-2E | tracked record, or AFS-W7-09, or Operator `EXCEPTION_ACCEPTED` |
| D-0481 | ADR3-IMP-03-R1 | tracked record, or AFS-W7-05, or Operator `EXCEPTION_ACCEPTED` |
| D-0486 | ADR3-IMP-05 | same (RM:2018 says audited, RM:396 says no artefact: contradiction to resolve) |
| D-0488 | HARNESS-01-R5-W3-R1-Q2 | W3-specific record (the SHA cited is the ADR3-IMP-05 SHA), or AFS-W7-05, or Operator acceptance |
| D-0491, D-0492 | EBH-2F | child closures with SHA, audit record link, or Operator acceptance |
| D-0494 | EBH-2G | same |
| D-0496 | EBH-2H | audit record link, or Operator acceptance |
| D-0499, D-0500 | EBH-2I | audit record link; D-0500 ends with its four predecessors |
| D-0501 | HARNESS-QINF-01 | the facts for a decision do not exist (no acceptance record at an exact SHA); Operator-tier `EXCEPTION_ACCEPTED` after one is written |
| D-0535 | TRACE-X cert | review of the other 40 of 48 descendants, or Operator acceptance |
| D-0562 | EBH-6 | Operator acceptance (scoped to f27bfaf2) |

## Part A: pre-G2 product fix list

Disjoint files. Sizes: S under 100 lines, M under 400.

| Package | Rows | Files | Size | State at `25c18d302` |
|---|---|---|---|---|
| P-A1 | EDER-F-0140, F-0141 | `intergrax/runtime/nexus/uaep/uaep_executor.py` | S | F-0140 present: `:380` skips context assembly when engine or adapter is None, no refusal (ctor `:194-214`). F-0141: `:206` `sandbox_manager or SandboxSessionManager()` still present; the OTLP leg fails closed (`runtime_event_delivery_wiring.py:111-115`). Another worker owns F-0140 (branch `origin/af-w3-23-od031-uaep`). |
| P-A2 | EDER-D-0072 | `intergrax/runtime/nexus/tools/invoker.py` + new test | S-M | Present: `_execute_once` (`:1937`) late-completion path (`:2084-2098`) lacks the cooperative-cancel check that the other branch has (`:1980-2012`) and that its own outer handler has (`:2107`). Needs red-first test and independent audit. |
| P-A3 | EDER-F-0149 | `applications/{attestation_demo,intergrax_assistant_application,lab_application,poc_template_application}/host/main.py` (`uvicorn.run` at `:19/:19/:22/:19`); `intergrax/applications/harness/app.py:217`, `intergrax/applications/harness/external_project/app.py:31`, `intergrax/cli/run.py:43`, `intergrax/scaffold/new_application.py:694` | S | Present. Per recommendation only strict-production paths adopt `run_hosted_application`; dev and example paths get a scoped-limitation note and a count gate. Another worker is fixing it. |
| none | EDER-F-0136 | - | - | Product defect fixed (`local_workspace_application/serving/schemas.py:11`, `attestation_demo/serving/fastapi_router.py:20`, `dispute_sim_application/serving/fastapi_router.py:56-81`; commits 3278568fd, 44f5573f4, 6c6ca0b2a, a7982d375). Needs the tenant_x run and a reviewer only. |

Already fixed at HEAD, verify and close only (no product change): F-0111, D-0085, F-0112 (b7b6dce70), F-0113, F-0114, F-0115, F-0118, F-0126, F-0127, F-0128, F-0144, F-0145, F-0157, F-0178, F-0179 (mitigated). F-0139 looks mostly fixed, not fully verified.

Not product code: F-0067, F-0172, F-0173, F-0176, F-0177 (scripts, tests, tooling); F-0088, F-0098, F-0120 (docs); D-0040 needs `git rm` of a tracked generated report.

Not examined here (listed so the list is not read as complete): F-0024, F-0129, F-0164, F-0174, D-0073, D-0074, D-0084 (no `import_module` found in `product_manifest_registry`, possibly fixed), D-0165, and the 39 capability-gap rows D-0099, D-0104, D-0109, D-0113..D-0151. The gap rows are feature work, not in the decision table.

## What the non-author reviewer must check

1. The four evidence-submitted rows: F-0112, F-0114, F-0115 need an independent audit (`needs_independent_audit=yes`) before CLOSED; D-0085 needs a read that the tests show a non-durable backend reporting False. Re-run the gates in `EDER_P5_GATE_RUNS.txt` at the reviewed SHA.
2. The 13 named rows: confirm no tracked audit or acceptance record exists that this search missed (D-0488 and D-0535 have the closest candidates).
3. The code citations of the "present" findings (F-0140, F-0141, D-0072), since fixes depend on them.
4. That the four owner changes carry the orchestrator-choice wording and no Operator signature.

## Rows left open and why

All rows of the 258-row operator list whose recommendation is "accept as residual" or "accept individually": open, missing step = Operator-tier `EXCEPTION_ACCEPTED` PR with acceptance record (guard class not recognised for agents). Rows whose recommendation needs a fix: open until P-A1..P-A3 land.

## Counts (lifecycle state), 1073 rows

Unchanged by this PR: INGESTED 502, TRIAGED 499, CLOSED 72, VERIFYING 0. Dispositions are unchanged too. Changes are 4 owner_ref values and evidence notes on 28 rows.
