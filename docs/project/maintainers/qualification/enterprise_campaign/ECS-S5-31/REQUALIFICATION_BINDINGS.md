# ECS-S5-31 part 2: requalification bindings (Campaign C)

- Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md`
  (ECS-S5-31; contract C-RUN; R16).
- Part 1 revision: `cee8531e6b5f5fafca20ce15b47c2d618cd861a4` (14 surfaces, DUP-X, ROADMAP-REPLAY-X and PDC-X as TARGETED_REPLAY).
  Part 2 revision: `3b6cfd043e6c9dada58194223d0c5883e45b07fe`.
- Classification used: the corrected `ECS-S5-30/SURFACE_CLASSIFICATION.json` (17 FULL_REQUAL_REQUIRED, 1 NO_PRODUCT_DELTA,
  0 UNKNOWN), verified in `ECS-S5-30/INDEPENDENT_VERDICT_V2.md`. Classes are unchanged by this record.
- Machine-readable form: `REQUALIFICATION_BINDINGS.json`; checked by
  `tests/qualification/enterprise_campaign/s5_31/test_ecs_s5_31_requalification_bindings.py`.
- Replay record of this part: `REPLAY_2.md`; part 1: `REPLAY_1.md`.
- Meaning: this record **binds** surfaces to owner tasks or exact blockers. It is not a requalification, changes no
  qualification status and reruns no PT-Q gate. PT-Q gates stay with their ARCH-FREEZE owner. It was produced by the
  implementer and is not an independent verification.

## Why every owner task is open or planned

`ARCH_FREEZE_SHA_LADDER.md` lines 26-29: G2, R, FCS and M3 are all `NOT SET` (re-read at `3b6cfd043`). `KNOWN_RED_REGISTER.md`
line 80 holds KR-08 EXPECTED-RED-UNTIL AFS-W4-02. `git log` since `cee8531e6` shows no merge for AFS-W4-01..04, W5-01, W6-03..13
or W7-* (`git log -E --grep="AFS-W[4-7]-"` matches only #1634 and #1537). The many AFS-W2 and AFS-W3 merges since then are not
owner tasks of any surface below. The goal state outside Git was not available to this session.

## Binding table (17 FULL_REQUAL_REQUIRED surfaces)

Spec lines are in `ARCH_FREEZE_DELIVERY_SPECIFICATION.md`. "Surface blocked" means the owner tasks accept FRZ rows by family and no
task accepts the surface verdict.

| Surface | Binding | Owner task(s) | Proof (file:line) |
|---|---|---|---|
| TOOL-LIFE-X | BOUND | AFS-W6-03, W6-13, W7-17 | spec 1004 "TOOL-LIFE-X RA-1 independent re-audit at a pinned SHA"; FRZ-REL-01 spec 1489 |
| SKILL-X | **BLOCKED** | none (AFS-W6-13 is a candidate for the closure row only) | spec 1095 names it only as a legacy ref of AFS-W6-13 |
| DIST-SCALE-X | BOUND | AFS-W6-03, W6-13 | spec 1004 "DIST-SCALE-X independent audit at the scoped ceiling (no 14400 s soak)" |
| TENANT-X | BOUND | AFS-W6-06, W5-01, W7-06 | spec 1031, 859; WBS line 56 |
| CONFIG-X | rows bound, surface blocked | W6-05, W6-07, W7-02, W7-05 | FRZ-CFG-01 spec 1471 |
| GOV-X | rows bound, surface blocked | W6-05, W6-07, W7-02, W7-05 | FRZ-EXE-01 spec 1409, FRZ-EXE-02 spec 1410 |
| CTRL-X | rows bound, surface blocked | W6-05, W6-07, W7-02, W7-05, W7-12, W7-17 | spec 1489 (FRZ-REL-01) |
| TRACE-X | BOUND | AFS-W6-05, W5-01, W7-12 | spec 1022 "STATE-X and TRACE-X requalified"; 1426 |
| STATE-X | BOUND | AFS-W6-05, W5-01, W7-05 | spec 1022; 859 |
| DUP-X | BOUND | AFS-W5-01 (gate), W6-04 (verdict), W6-13 (closure row) | spec 859 "DUP-X gate"; 1016 "DUP-X CLOSED"; 1099 |
| COMPAT-X | rows bound, surface blocked | AFS-W2-05, W7-07, W7-05 | WBS line 58 T-B7-CMP-REVAL (PLANNED) |
| EBH-5/6/7 | EBH-7 bound; EBH-5, EBH-6 blocked | AFS-W6-11 (EBH-7, this pin is M3), W6-13 | spec 1076; FRZ-RPL-01 spec 1405; EBH-5/6 only in FRZ rows (1386, 1390, 1397-1404, 1519) |
| ROADMAP-REPLAY-X | BOUND, with exact blocker (gate red) | AFS-W5-01, W6-04, W5-02 (PT-PB, Operator), W6-13 | spec 859, 1013, 867 |
| ENT-AUDIT-X | BOUND | AFS-W6-08, W6-07, W7-02 | spec 1052 "ENT-AUDIT-X CLOSED per N3"; 1040 |
| IIAC | BOUND | AFS-W4-01, AFS-W4-02 | spec 775 "IIAC IN_FORCE bound to G2"; KR-08 line 80 |
| MCP-SERVER-X | BOUND | AFS-W6-06, W6-13 | spec 1031 "MCP-SERVER-X delta qualified" |
| PDC-X | **BLOCKED** | none | spec 1095, 1341 name it only as a legacy ref and in N3; AFS-W7-02 does not name it |

A gate id in the classification was not taken as proof; each row above was re-found in the ARCH-FREEZE sources (specification,
FRZ matrix, WBS, `ARCH_FREEZE_NODE_AFS_DISPOSITION.md` lines 54-65 for the PT-Q to AFS mapping). The DUP-X and
ROADMAP-REPLAY-X owners follow the AFS-W5-01 scope ("ROADMAP-REPLAY-X dispositions or re-pin ... DUP-X gate", spec 859) and AFS-W6-04
(Goal "ROADMAP-REPLAY-X counter = 0 and DUP-X verdict", Acceptance "counter 0, independent; DUP-X CLOSED", spec 1013-1016). No owner
was invented: where no task names a surface, the row is an exact blocker.

### What AFS-W6-13 really accepts (SKILL-X)

AFS-W6-13 (spec 1094-1100) "Predecessor closure verification (N3)": Results "predecessor closure table", Acceptance "10/10 CLOSED",
Evidence "V-AUD references per predecessor", Depends W6-03, 04, 06, 08, 11. It records and verifies a closure table; it audits
nothing itself. SKILL-X is one of its 10 legacy refs, so the task can hold the SKILL-X row but needs a V-AUD reference that no
dependency produces. The only independent SKILL-X record is `ECS-S5-34/INDEPENDENT_REVIEW_SKILL_X_RECHECK_2.md` (ACCEPTED with
residuals, reviewed revision `91a3b0bad36b7a6f447063d165788cf335e8cca4`, same-vendor AI reviewer; `git diff --stat 91a3b0bad HEAD --
intergrax/skills` is empty). Whether it counts as that reference is a decision (below).

## Consolidated blocker table (every surface without an owner task or with a blocked surface verdict)

Addressed to ECS-S5-31 per `ECS-S5-30/INDEPENDENT_VERDICT_V2.md` V2-4. Owners are roles named in the sources; "Operator" decides
requirement changes (an added task is a requirement change).

| Surface | Missing input | Owner (decides or supplies) | Revision | Unblocking input |
|---|---|---|---|---|
| SKILL-X | no ARCH-FREEZE task audits it; no V-AUD reference for the AFS-W6-13 row except RECHECK_2 (ACCEPTED with residuals R7, R8) whose standing as that reference is undecided | ARCH-FREEZE program owner (Operator) | evidence at `91a3b0bad`; M3 NOT SET | statement or task naming RECHECK_2 as the SKILL-X reference for AFS-W6-13, or the auditing task at M3 (G-SKILL scoped limitation, roadmap line 412) |
| CONFIG-X | surface verdict task; FRZ-CFG rows accepted by family only | ARCH-FREEZE program owner (Operator) | M3 NOT SET | decision "accepted rows equal surface" or a surface task; then AFS-W7-05 result with a CONFIG-X row |
| GOV-X | surface verdict task; FRZ-EXE rows by family | ARCH-FREEZE program owner (Operator) | M3 NOT SET | same decision or task; then AFS-W7-05 / W7-02 records naming GOV-X; first gates `tests/qualification/governance/test_governance_e2e_*.py` |
| CTRL-X | surface verdict task; FRZ rows by family | ARCH-FREEZE program owner (Operator) | M3 NOT SET | same decision or task; then AFS-W7-05 / W7-17 records naming CTRL-X; first gate `tests/qualification/control_planes/ctrl_x/test_ctrl_x_proof_replay_gates.py`, original Windows, no Docker |
| COMPAT-X | surface requalification AFS-W7-07 (planned). F1 is repaired (PR 1714, `d2e2a6797`) and the gates were re-measured and re-pinned in PR 1782 (`bee0afd05`, `ECS-S2-01/REPIN_5.md`: unclassified 0, COMPAT-X five files passed at `564af5d48`, implementer record); 6 `defect.persisted_without_version` candidates stay with COMPAT-X-R2 | AFS-W7-07 with AFS-W2-05, W7-05; candidates: COMPAT-X-R2 owner | M3 NOT SET; measured `564af5d48` | M3 set, COMPAT-X re-run at the pinned revision, AFS-W7-07 accepted |
| EBH-5, EBH-6 | no surface-level task (FRZ rows only) | ARCH-FREEZE program owner | M3 NOT SET | surface task or Operator decision |
| EBH-5/6/7 (A2-030 b, d) | lost B6 R2 audit zip and 44/480/32 logs; `tests/qualification/ebh_7` (42 files) never green recently (tracked 14 failed/365 passed, 16 failed/341 passed); not run here | Operator / CI | pinned revision at M3 | originals with digests, or a CI or Operator-mode run of `tests/qualification/ebh_7/` |
| PDC-X | no task recertifies it (legacy ref of AFS-W6-13 and N3 only; AFS-W7-02 sources do not name it); no Operator-mode run of `tests/qualification/pdc_x`; the 2026-11-16 closure (`feaa2a87d`, PASS_SCOPED at `969cbd964`) predates a 326-path behaviour delta | ARCH-FREEZE program owner (Operator); Operator / CI for the run | M3 NOT SET | statement or task naming who audits PDC-X at M3 (or accepting the closure as N3 evidence), and an Operator-mode or CI `pdc_x` run |
| ROADMAP-REPLAY-X (precondition) | replay gate red at `3b6cfd043`: 35 paths without a ledger row; counters 2 and 1 not 0; blocker register empty; PT-PB undecided | row owners (AFS-W2-08, AFS-W2-03, AFS-W2-09, AHS-XP) per path; AFS-W6-04 and the Operator for counters and PT-PB | `3b6cfd043` | rows from the owners, re-run exit 0, counters 0 at FCS, PT-PB decision, separate verifier (REPLAY_2.md) |

Rows bound to an owner task need no blocker here; their state is "planned, not started" because M3 is `NOT SET`.

## Classes I doubt (classes unchanged, texts refreshed)

1. SKILL-X: S5-30 owner "PT-Q12" is unsupported (AFS-W6-07 is family suites). RECHECK_2 ACCEPTED with residuals at `91a3b0bad`
   is not reflected in S5-30; no change under `intergrax/skills` since that revision by `git diff --stat`.
2. TOOL-LIFE-X: "review NOT ACCEPTED (D-1)" is stale; re-review ACCEPTED at `f3ae49ef4` (D-1..D-6 closed). Later product changes
   are not re-tested by that acceptance. The cancel fix `5c10fa9d4` (#1838) was judged sound in the review of open PR 1844
   (`INDEPENDENT_REVIEW_S5_34_V.md`, head `9a0fb360c`, reviewed `1fd30668f`, not merged), which also states that the acceptance at
   `f3ae49ef4` is not re-established at `1fd30668f`. Formal PT-Q08 RA-1 (AFS-W6-03) stays open.
3. DIST-SCALE-X: "WL-7 14400 s run evidence" conflicts with AFS-W6-03 (scoped ceiling, no soak). The first review was NOT ACCEPTED
   at `889c64e6e`; open PR 1844 carries a new independent verdict, ACCEPTED AT A SCOPED CEILING (outside: RabbitMQ, Celery, Docker,
   WL-7 at any duration, the 14400 s soak, the locked profile; F5 not resolved, new findings N1-N3, E1-E3). Cited as an open PR,
   not as merged; it is not PT-Q09.
4. MCP-SERVER-X: the P8 terminal verification report is on `development` (`051178472`), not only on `mcp-p8-closure`.
5. IIAC owner is AFS-W4-01/W4-02, not PT-Q11. ENT-AUDIT-X owner is AFS-W6-08, not only PT-Q13.
6. EBH-5, EBH-6: no surface-level task. GOV-X, CONFIG-X, CTRL-X: owner "PT-Q12" covers rows, not surfaces.
7. COMPAT-X: "F1 open, RP2 verdict FAIL" is stale; F1 is repaired by PR 1714 and the gates were re-measured in PR 1782.

## Carried blockers B1-B6 and A2-030 (state at `3b6cfd043`)

| Id | Carrier | State | Owner or next step |
|---|---|---|---|
| B1 | ROADMAP-REPLAY-X (also TOOL-LIFE-X, STATE-X, SKILL-X) | `sqlite_provider_invocation_store.py` has its row (`e62ffb538`) and the 10 part-1 paths are no longer unscoped; 35 other paths are unscoped now (list in the JSON) | row owners per last-change commit; EC adds no rows |
| B2 | all FULL surfaces | open (962-path window, 951 paths without evidence, part 1 figure not recomputed); nothing replayed here | ECS-S6-01 and PT-Q gate owners |
| B3 | ROADMAP-REPLAY-X | open; `all_counters()`: reopened_historical_stages 0, unresolved_replay_blockers 0, roadmap_drift 0, historical_evidence_invalidated_by_later_changes **2**, unclassified_replay_findings 0, vendor_neutrality_replay_failures **1** | ECS-S6-01 and the FCS owner (AFS-W4-04, AFS-W6-04) |
| B4 | ROADMAP-REPLAY-X | open | separate verifier after B1-B3 |
| B5 | ROADMAP-REPLAY-X | open (roadmap line 574 text; roadmap is Operator-only) | roadmap owner after B1 |
| B6 | ROADMAP-REPLAY-X | open (`unresolved_replay_blockers` 0 over `register_rows=0`, vacuous) | gate owner AFS-W6-04, PT-PB; not changed here |
| A2-030 a | DUP-X | first step done: `REPLAY_1.md` 32 passed, exit 0 at `cee8531e6`; DUP-X is now FULL, not a requalification; not rerun here | AFS-W6-04 |
| A2-030 b | EBH-5/6/7, ROADMAP-REPLAY-X | exact blocker (above), unchanged | ARCH-FREEZE / Operator |
| A2-030 c | ROADMAP-REPLAY-X | run once at `3b6cfd043`: RED, 5 failed (`REPLAY_2.md`) | row owners, then AFS-W6-04 |
| A2-030 d | EBH-5/6/7 | exact blocker (above), `ebh_7` not run here | Operator / CI |

## Replays of this item

`REPLAY_2.md` holds the commands, revision, exit codes and the clause-by-clause acceptance. The earlier "open, not run here" section
is superseded: ROADMAP-REPLAY-X (6 files) and the 3 PDC-X unit files were run once at `3b6cfd043`, exit 1.

## Not verified

Independence of the S5-30 classification; the goal state outside Git; no PT-Q gate, EBH, COMPAT-X or `tests/qualification/pdc_x`
run; the 35-path list is a recomputation of the gate's own set difference by a probe script, not a gate result; the merged state of
PR 1844 (read as open at the time of writing).
