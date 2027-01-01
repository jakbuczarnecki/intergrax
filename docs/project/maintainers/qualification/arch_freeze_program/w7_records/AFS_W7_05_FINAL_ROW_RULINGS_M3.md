# AFS-W7-05: independent row rulings after the final certification run at M3 (AFS-W7-05-P431)

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (AFS-W7-05).

## Nature and basis

- Advisory ruling on recorded evidence by an independent reviewer: a reviewer sub-session whose independence is recognised by [OD-AF-109](../operator_decisions/OD-AF-109-M3-PACKAGE-EIGHT-POINTS-AF686CD4-2026-12-30.md) point 2. It is not a G6 pass.
- Date 2026-12-30, at M3 `af686cd497310f2133eae49caac86428a2a77546`.
- Based on final run `52758776104` ([results record](AFS_W7_05_FINAL_CERT_RUN_RESULTS_M3.md)) and earlier M3-identical segment runs.
- This record is a transcription. The transcriber rules nothing and upgrades nothing.
- Basis limit: the [carry record](AFS_W7_05_M3_G9_ROW_CARRY_RECORD.md) cites tests per row only as area counts; rows were matched to the run by area; file identity was confirmed only for SEC-03, SEC-04, SEC-05, SEC-09, AUD-07.
- Row ids below carry the prefix `FRZ-`.

## The 124 PENDING rows

### CLOSED (46)

REG-01, 04, 08, 09, 10; CFG-01, 03, 04, 08; OBS-01, 02, 03, 05, 06; CTL-01, 02, 03, 07, 08, 09, 10, 12; HRN-01, 03, 04, 06, 07; SEC-03, 04, 09; REL-09; PRD-03, 06, 08; OWN-02, 03, 04, 05; PLG-01, 03, 04, 05, 06, 07, 08; DOC-05.

Caveats:

- OWN-02..05, PLG-01, 03..08, DOC-05: lkw and unit files green in the final run; their 4-6 `pdc_x` files rest on Seg F and were not identified; if any is one of the three impact-map files the row is OD-AF-107 residual instead.
- PLG-08: T4 RESIDUAL on the UPGRADE part carried unchanged.
- SEC-03, SEC-09: their `pdc_x` files have results only in Seg F (local, green).

### CLOSED-WITH-DECLARED-RESIDUAL under OD-AF-107 (12)

SEC-02, 06, 08; REL-01, 03, 04, 05, 06, 07, 11; CTR-01, 04.

Not a PASS.

- The `pdc_x` rows cite the whole suite: Seg F at an M3-identical tree 1510 passed, 4 failed, 0 skipped. Three reds are the OD-AF-107 impact-map nodes. The fourth, `d2_repair/test_d2r_test_tree_syntax_gate.py::test_f_d2_09_the_gate_detects_an_indentation_error`, is green only in an isolated rerun (DF-280, no decision).
- REL-03: all 46 `prod_q` files in the final run; the single red is the OD-AF-107 ext4 probe node.

### REFUSED (66)

#### DF-292 / `compat_x` (26)

TYP-01; OBS-04, 07; CMP-01..08; REG-02, 03, 05; EVOL-01..10; DEBT-05; FRZ-03.

They cite all 22 `compat_x` files, one of which has the red node `test_ec04_fixture_matches_ec03_exact_accepted_membership`. Additional reasons:

- REG-05: its ruled evidence changed, so OD-AF-85 point 6 does not carry and no renewed ruling exists.
- EVOL-01..10 and FRZ-03: `evol_x` absent from the final run, only local Seg D2 (292 passed).
- FRZ-03: cites 46 `ebh_7` files; the final run executed 3 with 9 skips; run `52577791260` is judged at replay head `5f0d22e1`, not M3, and has no per-file split.
- TYP-01: cites 17 `ebh_6` files, the run has 15; `test_ebh_6_architecture_family_matrix_integrity.py` and `test_ebh_6_config_x_head_reconciliation.py` have no located result.
- DEBT-05: "integration 6" can include `tests/integration/rag/vectorstore/test_chroma_live_qualification.py` (1/1 skipped) and the egress file (11/12 skipped).

#### Unresolved `state_x` skips (34)

EXE-01, 02, 04, 05, 06, 07; GOV-01, 02, 04, 05, 06, 07, 08, 09; STA-01..08; REC-01..10; HRN-02, 05.

All 13 `state_x` files completed with 0 failed, but 6 nodes skipped: five Redis-unavailable (R3-R2) nodes in `test_state_x_r3_auxiliary_durable_state.py` and `test_r1r1_q29_baseline_reproduction_performed` in `test_state_x_final_r1_r1_soundness.py`. No named Operator decision covers these skips and no record shows the skipped nodes lie outside each row's claim. A record mapping the six skipped nodes outside the rows' claims, or a run with Redis, would clear this class.

#### Other (6)

- SEC-05: rests on `tests/integration/runtime/sandbox/reference_substrate/test_reference_physical_egress_qualification.py`, 11 of 12 skipped at M3 (network namespace, CAP_NET_ADMIN).
- AUD-07: cited `tests/qualification/ent_audit_x/unit/test_drift_regressed.py` is not in the final run digest; only nightly `52499075405` for the whole directory without per-file split; NEW and UNCHANGED have no repository test.
- PRD-04, 05, 10, 12: procedure rows citing "local run L (`prod_q`)", which resolves to no recorded file set. If the set is the 46 `prod_q` files the verdict would be OD-AF-107 residual, but that mapping is not recorded.

## W6-13 row 6 (ROADMAP-REPLAY-X)

CLOSED-with-residual, giving 10/10.

- The run supplies the completed result: 357 + 8 + 16 + 16 = 397/397 passed, 0 failed, 0 skipped, both suite exits 0, at M3 checkout. Counters 0 already recorded (run `52265229407`).
- Rows 12, 52, 53 stay RESIDUAL under OD-AF-109 point 3.
- Limits: DF-285 stays open (315 p233 dispositions PENDING VERIFICATION); the result is hosted CI, not the certifying machine named in DF-287; raw JUnit is not in git, only the digest sha256.

## Six OPERATOR rows

OD-AF-109 point 8 answers all eight questions one to one:

| Row or subject | Answer |
|---|---|
| DOC-06 and DEBT-02 | item 1 (X-1 exclusion) |
| HRN-08 | item 2 (RESIDUAL) |
| DEBT-04 | item 3 (RESIDUAL; its unrun tests are a separate matter, not verified which files) |
| FRZ-08 | item 4 (EX-L-04, EX-L-14) |
| PLG-02 | item 5 (N/A WITH EVIDENCE) |
| W8 rows, reviewer independence, W7-23 SHAs | items 6-8 |

Limit: the Operator reply names neither a SHA nor the points. None of the six becomes a PASS.

## W7-21 counters from these rulings (225 rows)

| Counter | Rows |
|---|---|
| Closed (83 STANDS + 5 RE-PASS + 46) | 134 |
| Closed with declared residual | 12 |
| Refused / open | 66 |
| FAIL (REG-07, DOC-01) | 2 |
| Operator answered (0 questions open) | 6 |
| W8 | 5 |

Acceptance (OPEN = 0) is NOT met.

## Not verified by the reviewer

- Row-to-file identity for most rows.
- The 340-file selection (on the unmerged PR 2407 branch).
- Digest against raw JUnit.
- The bearing of the five Redis nodes on each row.
- "Non-docs diff empty" statements for trees `924360fe`, `6c0f71a0` and Seg F, taken from records.
- Records bound to old M3 `026479a8` were not used.

Factual material for the next ruling on the refused rows: [evidence map](AFS_W7_05_REFUSED_ROWS_EVIDENCE_MAP_M3.md). That map is not part of the reviewer's ruling.

## Correction note (2026-12-30)

The [second independent ruling](AFS_W7_05_SECOND_ROW_RULINGS_M3.md) finds two statements above wrong; the text above is left as written.

- "No named Operator decision covers these skips": OD-AF-29 R21h covers five of the six `state_x` skips (not the baseline node).
- PRD-04, 05, 10, 12 "resolves to no recorded file set": Run L is recorded as 21 files at `WP_L_ROW_VERDICTS.md:11`.
