# DECISION - OD-AF-47 (AFS-W7-05) W7 closure scope and limitation rulings (option A on all seven points)

| Field | Value |
| --- | --- |
| **Record ID** | OD-AF-47-W7-CLOSURE-SCOPE-AND-LIMITATION-RULINGS-2026-12-22 |
| **Stage** | ARCH-FREEZE AFS-W7-05 (closure scope after the M3 row audit) |
| **Basis** | Decision source: Operator chat 2026-12-22T05:37:23Z. Question put to the Operator (Polish, verbatim): "Czy zatwierdzasz wariant A we wszystkich siedmiu punktach?" (the same message listed the seven points; an earlier wording of the same question named "łącznie z ograniczeniem EX-D1-03, 10 wierszami C jako ograniczeniami i resztą INV-27"). Answer (verbatim, Polish): "Zatwierdzam wariant A". English translation (by the transcriber, not the Operator's words): "I approve option A." Precedent: [`OD-AF-45-W7-ECS-TESTS-OUT-AND-ENV-PROOF-ROUTE-2026-12-21.md`](./OD-AF-45-W7-ECS-TESTS-OUT-AND-ENV-PROOF-ROUTE-2026-12-21.md), [`OD-AF-42-W7-HARNESS-SCOPE-AND-SECRET-RULINGS-2026-12-21.md`](./OD-AF-42-W7-HARNESS-SCOPE-AND-SECRET-RULINGS-2026-12-21.md). |
| **Date** | 2026-12-22, Operator chat |
| **Transcribed by** | AFS-W7-05 implementer, on the orchestrator's instruction |

## Status

RATIFIED (option A on all seven points): Operator chat decision 2026-12-22T05:37:23Z, answer verbatim: "Zatwierdzam wariant A". Publication of this record is not evidence.

## Rulings

1. **FRZ-DEBT-04, partially met PDC items (option A)**: the 15 partially met PDC items listed under "PDC items of ruling 1" are out of the ARCH-FREEZE scope. Their return conditions stay.
2. **FRZ-SEC-09 part A (option A)**: automatic retention works only in the Legal and Local Workspace hosts; memory cleanup is wired nowhere. This is accepted as an explicit limitation. It is guarded by the test that no STRICT production host composes an artifact store without retention: `tests/unit/architecture/test_afs_w3_23_serving_classification.py::test_no_strict_production_host_composes_an_artifact_store_without_retention`.
3. **Evidence for the 22 service-dependent nodes, KR-52 to KR-56 (option A)**: the proof workflow runs once from a separate branch that is never merged. The freeze guard stays unchanged and the Operator merges nothing. This replaces the part of [OD-AF-45](./OD-AF-45-W7-ECS-TESTS-OUT-AND-ENV-PROOF-ROUTE-2026-12-21.md) ruling 2 that said the Operator merges the workflow file. The rest of that ruling stands: no secrets; the exception to the "no Docker" rule covers this workflow only; the rows stay unproven until the run passes; a node that fails with its service up goes to repair and M3 is repeated.
4. **FRZ-DEBT-05, 37 exceptions whose reopen condition fired (option A)**: the repaired ones are closed only after independent confirmation by tests at M3. The remaining gaps are out of scope with return conditions. The gaps named in the question:
   - recurring tasks have no protection against two overlapping runs; a one-shot task can end without executing when the authority service fails; no shipped host enables recurring tasks;
   - no host wires the additional governance check for artifact retention;
   - the worker stop test XD-05 uses its own controller, not the product one (the product one has separate tests);
   - the Local Workspace deployment model stays in a shared module;
   - EX-D1-03: emergency revocation exists only as a Python method and nothing calls it.
5. **B6 independent audit, the EBH-7 rerun at this M3 (option A)**: an AI auditor may be the independent auditor, as for the earlier M3 pins.
6. **EDER register (option A)**: 40 rows get text corrections citing this ruling. 10 rows that would need code are accepted as explicit limitations with return conditions. All 50 rows are listed under "Ruled rows". Rows that need evidence are closed only with evidence at M3.
7. **INV-27, rows HRN-01 and HRN-02 (option A)**: three no-answer paths (a request without a time limit; an abandoned or cancelled request; paths outside the UAEP tool and the scheduler) have no test in `tests/`, only probes run at M3 (35 passed, none showed a defect). This is accepted as residual risk on the basis of the probes, as [OD-AF-42](./OD-AF-42-W7-HARNESS-SCOPE-AND-SECRET-RULINGS-2026-12-21.md) ruling 9 did for INV-30. The probes are local and are not committed to the repository.

## PDC items of ruling 1

The 13 rows left earlier as documented debt are those of [`PDC_DEBT_REGISTER.md`](../../platform_domain_completeness/PDC_DEBT_REGISTER.md) section 13; the other two are PDC-D1-R018 and PDC-D2-R005. The return conditions below are the recorded ones.

| PDC item | Where recorded | Return condition |
| --- | --- | --- |
| PDC-D1-R009 | debt register section 13 | a doc status fix |
| PDC-D1-R015 | debt register section 13 | a cross-host reuse test |
| PDC-D1-R017 | debt register section 13 | a production consumer of the lifecycle evidence sink |
| PDC-D1-R018 (skill lifecycle not called in the product) | EX-D1-06 | a host wiring of the skill lifecycle verbs |
| PDC-D2-R004 | debt register section 13 | see EX-L-05 (root cause under the extras profile) |
| PDC-D2-R005 (memory cleanup and freshness: code exists, not wired) | EX-D2-03 | the composition accepted as a feature (a host or worker root registers the sweep task and a recurrence, the RAG composition root passes `source_observer`) and a composition test that fails when the task is not registered |
| PDC-D3-R005 | debt register section 13 | F-D3-10 served-model attribution |
| PDC-D3-R018 | debt register section 13 | T-IGX-041-I and F-D3-12 |
| PDC-D3-R019 | debt register section 13 | F-D3-09 VBN classification |
| PDC-D5-R002 | debt register section 13 | F-D5-09 |
| PDC-D6-R007 | debt register section 13 | F-D6-14 and F-D6-03 |
| PDC-D6-R010 | debt register section 13 | an isolation-gate strength check |
| PDC-D6-R015 | debt register section 13 | F-D6-20 (model-provider tenant data) |
| PDC-D7-R015 | debt register section 13 | an UNCERTAIN reconciler and the double-execution check of plan G |
| PDC-D7-R022 | debt register section 13 | F-D7-16 documentation fix |

The exception records are in [`PDC_EXCEPTION_REGISTER.md`](../../platform_domain_completeness/PDC_EXCEPTION_REGISTER.md). EX-D2-03 also names PDC-D2-R015, which this ruling does not cover.

## Ruled rows

Rows of [`register.jsonl`](../../enterprise_debt_register/register.jsonl). Operator reply for every row (2026-12-22, verbatim, Polish): "Zatwierdzam wariant A".

| Row | Ruling |
| --- | --- |
| EDER-D-0327 | Ruling 6: text correction citing this ruling |
| EDER-D-0633 | Ruling 6: text correction citing this ruling |
| EDER-D-0634 | Ruling 6: text correction citing this ruling |
| EDER-D-0635 | Ruling 6: text correction citing this ruling |
| EDER-D-0636 | Ruling 6: text correction citing this ruling |
| EDER-D-0637 | Ruling 6: text correction citing this ruling |
| EDER-D-0638 | Ruling 6: text correction citing this ruling |
| EDER-D-0639 | Ruling 6: text correction citing this ruling |
| EDER-D-0640 | Ruling 6: text correction citing this ruling |
| EDER-F-0069 | Ruling 6: text correction citing this ruling |
| EDER-F-0096 | Ruling 6: text correction citing this ruling |
| EDER-F-0220 | Ruling 6: text correction citing this ruling |
| EDER-F-0229 | Ruling 6: text correction citing this ruling |
| EDER-D-0011 | Ruling 6: text correction citing this ruling |
| EDER-D-0012 | Ruling 6: text correction citing this ruling |
| EDER-D-0231 | Ruling 6: text correction citing this ruling |
| EDER-F-0007 | Ruling 6: text correction citing this ruling |
| EDER-F-0163 | Ruling 6: text correction citing this ruling |
| EDER-D-0103 | Ruling 6: text correction citing this ruling |
| EDER-D-0469 | Ruling 6: text correction citing this ruling |
| EDER-D-0047 | Ruling 6: text correction citing this ruling |
| EDER-D-0100 | Ruling 6: text correction citing this ruling |
| EDER-D-0108 | Ruling 6: text correction citing this ruling |
| EDER-D-0650 | Ruling 6: text correction citing this ruling |
| EDER-D-0720 | Ruling 6: text correction citing this ruling |
| EDER-D-0721 | Ruling 6: text correction citing this ruling |
| EDER-D-0743 | Ruling 6: text correction citing this ruling |
| EDER-D-0758 | Ruling 6: text correction citing this ruling |
| EDER-D-0783 | Ruling 6: text correction citing this ruling |
| EDER-F-0097 | Ruling 6: text correction citing this ruling |
| EDER-D-0750 | Ruling 6: text correction citing this ruling |
| EDER-D-0527 | Ruling 6: text correction citing this ruling |
| EDER-F-0075 | Ruling 6: text correction citing this ruling |
| EDER-D-0746 | Ruling 6: text correction citing this ruling |
| EDER-D-0764 | Ruling 6: text correction citing this ruling |
| EDER-D-0765 | Ruling 6: text correction citing this ruling |
| EDER-D-0318 | Ruling 6: text correction citing this ruling |
| EDER-D-0658 | Ruling 6: text correction citing this ruling |
| EDER-D-0659 | Ruling 6: text correction citing this ruling |
| EDER-D-0040 | Ruling 6: text correction citing this ruling |
| EDER-D-0296 | Ruling 6: accepted as an explicit limitation with a return condition |
| EDER-D-0325 | Ruling 6: accepted as an explicit limitation with a return condition |
| EDER-D-0289 | Ruling 6: accepted as an explicit limitation with a return condition |
| EDER-D-0287 | Ruling 6: accepted as an explicit limitation with a return condition |
| EDER-D-0282 | Ruling 6: accepted as an explicit limitation with a return condition |
| EDER-D-0297 | Ruling 6: accepted as an explicit limitation with a return condition |
| EDER-D-0342 | Ruling 6: accepted as an explicit limitation with a return condition |
| EDER-D-0349 | Ruling 6: accepted as an explicit limitation with a return condition |
| EDER-D-0747 | Ruling 6: accepted as an explicit limitation with a return condition |
| EDER-F-0128 | Ruling 6: accepted as an explicit limitation with a return condition |

## Conditions

- Acceptance criteria are unchanged. Publication of this record is not evidence and no row becomes PASS, closed or PROVEN-ENV by it.
- No product, test, G2 or M3 change follows from this record.
- Ruling 3 proves nothing by itself: a node is proven only after the workflow run has passed it.

## Not decided here

ENTRY, CLOSED, any PASS claim, any qualification status, the binding fields and `reopen_condition` of EDER-D-0010, and the `residual_risk` of EDER-D-0070.
