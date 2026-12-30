# AFS-W7-05 second independent row ruling at M3 (transcription)

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (AFS-W7-05).

Transcribed by the AFS-W7-05-P433 recorder, who rules on nothing. The ruling is dated 2026-12-30, was made by a reviewer sub-session (item AFS-W7-05-P432) and is an advisory pre-review from reads only. The transcriber did not re-verify its statements. The later runs and mappings in [`AFS_W7_05_SECOND_RULING_EVIDENCE_M3.md`](AFS_W7_05_SECOND_RULING_EVIDENCE_M3.md) were not seen by the reviewer and change no verdict here.

M3 = `af686cd497310f2133eae49caac86428a2a77546`. First ruling: [`AFS_W7_05_FINAL_ROW_RULINGS_M3.md`](AFS_W7_05_FINAL_ROW_RULINGS_M3.md).

## Method

A row is judged on the nodes and files its own verdict file names, not on the area count in the carry record.

## Result for the 66 rows the first ruling REFUSED

44 CLOSED, 15 CLOSED-WITH-DECLARED-RESIDUAL, 7 REFUSED.

### CLOSED (44)

| Rows | Basis |
| --- | --- |
| OBS-04, OBS-07, REG-02, REG-03 | Their verdict file `WP_K_ROW_VERDICTS.md` names no `compat_x` node. |
| EVOL-01..10 | `evol_x` 292/292 in Seg D2 with JUnit committed; `qual_x` green in the final run. |
| EXE-01, 02, 04, 05, 06, 07; GOV-01, 02, 04, 05, 06, 07, 08, 09 | `WP_D1_ROW_VERDICTS.md` cites no `state_x` node. |
| REC-01..10 | They name non-Redis nodes; all 13 `state_x` files have 0 failed; the only skips are the six identified nodes, none named. |
| STA-01, 02, 06 | `WP_D2_ROW_VERDICTS.md:60`. |
| PRD-05, 10, 12 | Every cited Run L file checked is green with 0 skipped at M3. |

### CLOSED-WITH-DECLARED-RESIDUAL (15; not PASS)

| Rows | Authority and note |
| --- | --- |
| CMP-01..08, DEBT-05 | OD-AF-107 with OD-AF-109 point 4 for `pdc_x` in the import closure. CMP-03's d8 file passes only by Seg F arithmetic (1514 tests, 1510 passed, 4 known failures, 0 skipped). DEBT-05's five non-live integration files are green in the final run; the chroma skip and `test_compat_x_rp4_pin_negatives.py` are not relied on, per `WP_I_ROW_VERDICTS.md`. |
| PRD-04 | OD-AF-107 for the ext4 node. File: 34 tests, 33 passed, 1 failed, 0 skipped; the red is `profile_02`, which the row does not cite. |
| STA-03, 04, 05, 07, 08 | OD-AF-29 R21h: five Redis nodes q25..q29, class ENV, provisional. |

### REFUSED (7), with the smallest closing step

| Row | Why | Smallest closing step |
| --- | --- | --- |
| TYP-01 | The ratchet file has no M3-identical result. | T3; then residual under OD-AF-107. |
| FRZ-03 | No record maps the 36 modules / 57 nodes to M3 results; `ebh_7` has 9 skips at M3. | The Part B record, and a test only if a mandatory node is among the skips. |
| REG-05 | OD-AF-85 point 6 does not carry; DF-292 touches the row's own criterion; the TENANT-X pinning files and the S5-27 builder check are not shown at M3. | Operator question O1 plus T5. |
| HRN-05 | The baseline q29 node was skipped; R21h ordered it run. | T2; then residual under OD-AF-29 R21h. |
| HRN-02 | Same as HRN-05. | T2; then residual under OD-AF-29 R21h and OD-AF-107. |
| SEC-05 | 11 of 12 skipped at M3; the T4 pass was a sudo run on ubuntu-24.04; OD-AF-85 point 5 is T4-bound. | An identity record, else a Linux root run. |
| AUD-07 | `test_drift_regressed.py` is not in the digest. | T4. |

## Answers

1. The ec04 green at `2da23656` is accepted as valid repair evidence for DF-292 under spec 1.8a rules 2 and 4, but it is not a result at M3, and M3 stays red. Limits: a self-reported local run without JUnit, identity from the record. No closing `compat_x` row names the ec04 file. It matters for REG-05 and REG-07, which need T1 and an Operator answer. A green at a successor is not tolerance of a red at the pin.
2. The six `state_x` skips do not bar rows that cite no skipped node. The first ruling's statement that no Operator decision covers the skips is wrong for five of them (OD-AF-29 R21h). That decision does not cover the baseline node.
3. Run L is recorded as 21 files at `WP_L_ROW_VERDICTS.md:11`, contradicting the first ruling. TYP-01's two `ebh_6` files are accepted by arithmetic from run `52577791260` (executed at `af686cd4`, 0 failures, 9 named skips, none in those files). A completed local result at an M3-identical tree with committed JUnit is acceptable, as for Seg F.

## Counters after this ruling

closed 178, declared residual 27, refused 7, FAIL 2, Operator-answered 6, W8 5, total 225. OPEN = 0 needs the 7 REFUSED and the 2 FAIL rows settled.

- DOC-01 FAIL (LOW): the OD-AF-85 point 3 RESIDUAL carries (carry record row 311). It settles by a ruling record moving it to declared residual, or by repair of four documents (DF-240).
- REG-07 FAIL (LOW): OD-AF-85 point 2 classes the one T4 red as OUT (carry record row 290); at M3 the ec04 red is a fifth red with no authority. It settles with Operator question O2, then a re-ruling.

## Operator questions (reserved; not answered here)

- O1: "At af686cd4, are the three impact-map nodes classed OUT by OD-AF-107 outside FRZ-REG-05, and is the stale ECS-S2-01 later_membership record (DF-292), repaired docs-only after the pin, accepted as RESIDUAL for REG-05?"
- O2: "Is the ec04 red at af686cd4, green after the docs-only repair, tolerated for REG-07 on run 52758776104 together with OD-AF-85 point 2, or is a run at the repaired head required?"

## Findings against the first ruling

- MEDIUM: PRD rows were refused as having no recorded file set, contradicted by `WP_L_ROW_VERDICTS.md:11`.
- MEDIUM: the statement that no Operator decision covers the `state_x` skips; OD-AF-29 R21h covers five of six.
- LOW: the ec04 result has no JUnit and no sha256.

## Not verified by the reviewer

Git identity claims (`2da23656`, the Seg D2/E/F trees, `5f0d22e1`) are taken from records; per-node passes are inferred from file totals; other cited areas of OBS-04/07, REG-02/03, EXE and GOV rows were not checked; whether the freeze selection includes the ec04 file; the structure of the run `52577791260` manifest; whether OD-AF-29 R21h has a SHA binding; several files were not read (`WP_J_RERULING_T4.md`, the HRN-02 T4 confirmation, the checklist row texts, the exact T5 names).
