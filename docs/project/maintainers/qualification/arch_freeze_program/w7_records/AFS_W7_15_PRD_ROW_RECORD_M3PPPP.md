# AFS-W7-15 FRZ-PRD independent row audit at M3''''

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (AFS-W7-15).

## Subject

M3'''' = `62568be1ca2cd33e0d5365ce842372a41a72ce04` (FCS = M3'''', Operator addendum, PR #2249). Family FRZ-PRD, 12 rows: FRZ-PRD-01 .. FRZ-PRD-12.

## Evidence used

CI runs at 62568be1:

- ci full 50658054834 (covers every `tests/unit` node; cited at run level, no local JUnit exists for these).
- pt_b01 50658058501, pt_b02 50658062121, pt_v03 50658065644.
- ENT-AUDIT FULL 50658069016 and ENT-AUDIT FREEZE 50658072582 (certifying, 91/91). ENT-A-PRD-01..03 are exit 0 in both; they map only to whole families (`frz_coverage.v1.json:385-465`) and prove no single row alone.
- Section 1.8 gates: 50657969259, 50657969292, 50657969205, 50657969218, 50657969225.

Local runs at tree 2299d6c0, which differs from 62568be1 only in `tests/unit/governance/test_claude_surface_unchanged.py`: JUnit files P5 (496 tests, 2 skipped, both POSIX-only P0 integrity nodes), P6 (91 tests, 0 failures), P10a, P10b and P11_ci in `.tmp/proof/w7-05/m3pppp-evidence/`.

## Auditor

Independent read-only audit agent (not the producer), 2026-12-20.

## Verdict table

| FRZ_ID | verdict | evidence at M3'''' | gap class + note |
|---|---|---|---|
| PRD-01 | EXCLUDED | X-1, whole row: spec l.60, checklist l.97/l.103, matrix l.499 (no A part) | none |
| PRD-02 | EXCLUDED | X-1: checklist l.90 (no A part; EBH-5/6 replaceability is tracked on the RPL rows) | none |
| PRD-03 | PASS (A); B X-1 | `test_nt_prd_red_first_probes.py:29-39`; `test_fc2_capacity_fail_closed.py:94-158` (A4-035); `test_fc3_inbound_verifier_fail_closed.py` (A4-026); `test_fc2_queue_worker_fail_closed.py` (A4-036); all run in ci full. P8c_fc1 35 passed; ENT. A/B split is in checklist l.91. | none |
| PRD-04 | PASS (A); B X-1 | P5: `test_c_dim9_05_failed_strict_startup_cleans_process_slot_after_physical_unit`, `test_c_dim14_03_strict_startup_fails_after_physical_loss`, `test_pv1_h01/h03/h09`, `test_life_01/04/05`, `test_sfc_07`, `test_p2_n02_reuse_d4_negative_matrix[...startup_only_after_preconditions]`. DR-9 re-signed in OD-AF-28 R17. A4-040 is gated by `test_g01_direct_serving_count.py` (ci full). | none |
| PRD-05 | PASS | P5: dim16_01..08 and the f02/f03 shutdown nodes, plus `test_afs_prd05_s2b_*` (S2b). `test_hook_runtime_guard_error_timeout_durable.py` and the NT-PRD-05 probes run in ci full. | none |
| PRD-06 | GAP | No degraded-state node found in the M3'''' runs. Checklist l.263 cites PROD-Q-P3 @19a3b9a05, not APP-HOST-8B @aacf7f0. | D+E: cite APP-HOST-8B in l.263; name and run the degraded-state nodes at M3''''. |
| PRD-07 | GAP | The P2-N02/D4 replay is green in P5 | D: no record found that settles EQOA-A4-002 (skill pin reports `is_durable=True`) or decides HIST03-F-015. |
| PRD-08 | PASS (A); B X-1 | `test_rw_gates_production_only_bypass.py` (NT-PRD-08-1/2) and the PT-G01 gates run in ci full. P10a dup_x 44/0, P10b ebh_6 280/0, P11_ci ebh_5 248/0; P5 strict HTTP identity nodes. | Risk: the six ratified 2026-10-18 decisions (ADR-01, F02, R2, GCA SQLite durability, stable CREATE identity, legacy CREATE provenance) were checked only through these nodes, not one by one. |
| PRD-09 | PASS | OD-AF-28 R17 (closes on census). `test_afs_w3_23_serving_classification.py` and `test_g01_direct_serving_count.py` (ci full); P5 dim9 and P0 readiness nodes. | none |
| PRD-10 | PASS | Coverage reaches beyond the D4 launcher: P5 `test_pb_s10_*`, `test_c_dim16_05_*`, `test_r12/r13_asgi_lifespan_*`. Vehicle is named in checklist l.108. | none |
| PRD-11 | PASS (A); B X-1 | `test_unqualified_capacity_refuses_scale_mutation_through_application_scaling` (ci full). Owner set by OD-AF-28 R12. P3 is cited at checklist l.268. | Doc note: matrix l.509 still shows the owner as UNASSIGNED. |
| PRD-12 | GAP; B X-1 | P5 dim13_01/02-03/05 recovery nodes are green | D: matrix l.510 owner is still UNASSIGNED and no ruling names it. Only the checklist l.95 vehicle implies an owner. If that does not count as an owner, this becomes class O. |

## Gap status and closing actions

- PRD-06: `OPEN - D+E`. Update checklist l.263 to cite APP-HOST-8B @aacf7f0, then run the named degraded-state nodes at 62568be1.
- PRD-07: `OPEN - D`. A record that settles EQOA-A4-002 and decides HIST03-F-015, citing the green P5 P2-N02 replay.
- PRD-12: `OPEN - D` (or O if the Operator rejects the checklist vehicle). Set the matrix l.510 owner to A = ARCH-FREEZE T-B7-PROMOTE-PRD and B = PROD-Q, based on checklist l.95 and DP-34/OD-AF-27.
- Optional doc fix (not a GAP): matrix l.509 owner for PRD-11.

## Family totals

FRZ-PRD: 7 PASS (03, 04, 05, 08, 09, 10, 11), 2 EXCLUDED (01, 02), 3 GAP (06, 07, 12). Five rows carry an X-1 sub-row B (03, 04, 08, 11, 12); all stay OPEN under OD-AF-27 and DP-34/35.

ROW AUDIT W7-15: 7/12 PASS, 2 EXCLUDED, 3 GAP at 62568be1ca2cd33e0d5365ce842372a41a72ce04

## Acceptance status

NOT MET while PRD-06, PRD-07 and PRD-12 are open. Pending Operator decision (escalation 2026-12-20) item 7: the PRD-12 owner. A ruling that accepts the checklist l.95 vehicle and the owner split above turns PRD-12 into a class D recording fix; a rejection makes it class O.
