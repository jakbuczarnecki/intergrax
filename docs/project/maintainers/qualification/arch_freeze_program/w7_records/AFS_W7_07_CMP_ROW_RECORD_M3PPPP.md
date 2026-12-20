# AFS-W7-07 FRZ-CMP row record at M3''''

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (AFS-W7-07).

## Subject

M3'''' = `62568be1ca2cd33e0d5365ce842372a41a72ce04` (FCS = M3'''', Operator addendum, PR #2249). Family: FRZ-CMP (compatibility and versioning), rows FRZ-CMP-01..08, plus the item-level G-24 analysis.

## Evidence used

- CI runs at `62568be1`: ci full 50658054834, pt_b01 50658058501, pt_b02 50658062121, pt_v03 50658065644, ENT-AUDIT FULL 50658069016, ENT-AUDIT FREEZE 50658072582 (certifying, 91/91).
- Section 1.8 gates: 50657969259, 50657969292, 50657969205, 50657969218, 50657969225.
- Local runs at tree `2299d6c0`, which differs from `62568be1` only in `tests/unit/governance/test_claude_surface_unchanged.py`.

## Independent audit

Auditor: independent read-only audit agent (not the producer of the evidence), 2026-12-20. Report: `.tmp/session/w7/audit_reports/a613e0525fab258f7.md` (FRZ-CMP section and G-24 paragraph).

## Verdict table

| FRZ_ID | Verdict | Evidence | Gap class and note |
|---|---|---|---|
| FRZ-CMP-01 | PASS | P3a compat_x 434 passed (incl. `test_cx_r3_p0_closed_world_inventory_gate` and the `test_cx_r3_r1_probe_q/r/s` negatives); ENT-A-CMP-01/02/03 exit 0 in FREEZE 50658072582 | Note: PDC-D4-R014 ABSENT is tracked on CTR-04 and DOC-05 |
| FRZ-CMP-02 | PASS | Content read of `docs/project/capabilities/architecture/COMPAT_X_CONTRACT_SCHEMA_EVOLUTION.md:9-66` (owners, evolution rules 1-6, obligation vs compliance); `test_cx_p0_frz_cmp_02_versioning_policy_r1_defined` | — |
| FRZ-CMP-03 | GAP (OPEN - D) | compat_x 434/0, so the 47 failures of A2-051 are gone; ENT-A-CMP-03 green; A1-011 is out of scope by OD-AF-28 R2 | **D**: R2 needs E+D, and the D part is missing. `PDC_DOMAIN_REQUIREMENTS_MATRIX.md:175` lists D8-R003 as PARTIAL, but `PDC_P7_D8_AUDIT_REPORT.md:39` says PASS. D5-R002 is PARTIAL as debt (`PDC_DEBT_REGISTER.md:84,220`) and no disposition against CMP-03 is recorded. |
| FRZ-CMP-04 | PASS | Content read of the same doc, l.68-107 (envelope/payload/extension rules, fail closed); compat_x q4/q9/probe_f/probe_i | — |
| FRZ-CMP-05 | PASS | Policy section at doc l.134-191 (owner rule 1, rule 5 "no second mechanism"); `test_r5_probe_j/k/u/ad`, `test_cx_p0_r2_parallel_authority_provider_selection_probe`; R011 is out of scope by OD-AF-28 R3 and stays tracked on PLG-08/EVOL-07 | — |
| FRZ-CMP-06 | PASS | Doc l.40-44 (rule 2 bump, rule 4 explicit migration only) and the registry it names, `intergrax/contracts/migrations/registry.py`; `test_cx_p0_r1_adversarial_06_unsanctioned_migration_mechanism_detected`, `..._migration_mechanism_mechanically_discovered` | Note: there is no dedicated migration section; the policy is the rules plus the registry |
| FRZ-CMP-07 | PASS | Full COMPAT suite executed (P3a 434 passed), which closes A1-012; doc l.193-247 rules A-J; `test_r5_p0_owner_matrix_deprecation_policy_confirmed` | — |
| FRZ-CMP-08 | PASS | Prohibition negatives: `test_r5_probe_aa/ab/ac`, `test_r5_shim_delta_*_fails`, `test_each_new_shim_path_reproduces_as_a_heuristic_hit...`. `intergrax/applications/contracts/application_artifacts.py:3,12` is a re-export shim of `contracts/task_artifacts.py` (single definition) | Note: the fixture `tests/fixtures/compat_x/accepted_shim_delta_replay_x_05549f9.json:2` still says "PENDING OPERATOR DECISION", but `enterprise_campaign/ECS-S2-01/EVIDENCE.md:83` records it as accepted |

## Family totals

FRZ-CMP totals: 7 PASS, 0 EXCLUDED, 1 GAP.

`ROW AUDIT W7-07: 7/8 PASS, 0 EXCLUDED, 1 GAP at 62568be1ca2cd33e0d5365ce842372a41a72ce04 (G-24 also open, class E)`

## Open gaps and closing actions

- FRZ-CMP-03: OPEN - D. Closing action: reconcile `PDC_DOMAIN_REQUIREMENTS_MATRIX.md:175` (D8-R003 PARTIAL) with `PDC_P7_D8_AUDIT_REPORT.md:39` (PASS); record whether D5-R002 (GoldenDatasetAsset, not on a production path) is inside or outside CMP-03. If outside, the Operator line is: "D5-R002 dataset-version debt is outside FRZ-CMP-03 (schema-versioning property)".
- G-24 (item-level for W7-07): OPEN - E. Closing action: run compat_x and tests/contract/core (plus the KR-15 set, for example `test_harness_evaluation_wiring`) in a single pytest process at M3''''. This needs Operator heavy mode or a CI dispatch. Then update `KNOWN_RED_REGISTER.md:34` with the run id.

## G-24 audit finding

Running compat_x and tests/contract/core in separate processes only shows that each passes alone, which was already KR-15's starting point. It cannot show whether one breaks the other when they share a run. CI full does not collect `tests/qualification/compat_x` either: `.github/workflows/unit-tests.yml` has no compat_x path. `KNOWN_RED_REGISTER.md:34` (KR-15) marks the row resolved but cites only the 26dcea239 rerun, and the polluter is still unidentified.

## Acceptance status

NOT MET: FRZ-CMP-03 (GAP, D) and the G-24 analysis (GAP, E) are open. No GAP is upgraded in this record.

Pending Operator decisions (escalation 2026-12-20): the CMP-03 D5-R002 disposition (the Operator line above, if the row is ruled outside scope) and Operator heavy mode or a CI dispatch for the single-process G-24 run.
