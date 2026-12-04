# T-IGX-078-C - Nexus typed exposure payload and colocated drain (FRZ-TYP-01, FRZ-TYP-03, FRZ-RPL-04)

## Owner

AF-CLOSE, lane K1-B (WORKLIST row WL-K1-B-02). Opened by GA.2R (T-IGX-078-B) as an ownership ticket.

## Scope

Product fix and tests for three RW CODE_FIX rows that no open ticket owned:

| Row | Defect to remove | Planned negative tests |
|---|---|---|
| FRZ-TYP-01 | object-typed decision exposure payload on the Nexus path; the typing ratchet is above its frozen counts | NT-WF-B01..B06 |
| FRZ-TYP-03 | the same payload, seen as an untyped seam between runtime modules | NT-WF-B01..B06 |
| FRZ-RPL-04 | the colocated drain adapter does not satisfy the drain protocol | NT-WF-C01..C05 |

Required pytest nodes (names declared by the RW plan; the tests are not written yet):

- `tests/unit/runtime/nexus/test_wf_exposure_payload_typed_seam.py::test_nt_wf_b01_no_object_typed_exposure_annotation_remains` (FRZ-TYP-01, FRZ-TYP-03)
- `tests/unit/applications/test_wf_colocated_drain_protocol.py::test_nt_wf_c01_no_isinstance_check_on_colocated_adapter` (FRZ-RPL-04)

The ticket restores the frozen-contract typing ratchet to 357 / 11 / 10 with one baseline under `governance/` (residual of T-IGX-051-G).

The candidate write set is listed under this ticket in `docs/project/maintainers/qualification/arch_freeze_program/rw_plan.v1.json`. It is indicative. This ticket grants no write authority: a plan with an explicit write set and its approval are required first.

## Open item

Inverting the EBH-6 Q2-D2 gate, which the typed seam depends on, is reserved to the Operator (question Q-WF-04). The DW0-03 paths do not cover these Nexus files. See `docs/project/maintainers/qualification/arch_freeze_program/continuation/RED_FIRST_GA2R_OPERATOR_ITEMS.md`, item 3.

## Plan digest

Plan digest: cf39d9cf82088048cc48c8d9064f12c904b6459d032169c7ff04f6ff63c59fcc

Canonical plan: [governance/tickets/plans/PLAN_T-IGX-078-C.md](plans/PLAN_T-IGX-078-C.md) (DRAFT — no Approved: line).

## Out of scope

Every product or test edit until a plan is approved.


## Operator signing delegation (batch of 2026-12-04)

Commission date: 2026-12-04 (Europe/Warsaw), Operator chat with the ARCH-FREEZE orchestrator.

Authority: the Operator decision in the orchestrator session `0d598241-50e8-40bb-9989-9ab0901e09ba`, 2026-12-04.

Question put to the Operator (verbatim, Polish):

> "Czy udzielasz jednej delegacji na podpisanie wszystkich tych planów według rekomendacji, razem z domyślnymi odpowiedziami B1–B14?"

Operator answer (verbatim, Polish):

> "Tak, deleguję"

English rendering: "Do you grant one delegation to sign all of these plans as recommended, together with the default answers B1-B14?" - "Yes, I delegate."

The list the question referred to: T-IGX-043-M (amendment A1), 052-I, 078-C (amendment A1), 053-H, 053-I, 052-B, 115-A to 115-G, 115-M, 043-A, 043-J, 051-F, 051-G, 051-H, 052-E and 065-A. The B1-B14 defaults are recorded in `docs/project/maintainers/qualification/arch_freeze_program/OPERATOR_DECISIONS_2026-12-04.md`, Decision 3.

Plan digest covered: cf39d9cf82088048cc48c8d9064f12c904b6459d032169c7ff04f6ff63c59fcc

The canonical plan file carries Amendment A1 (typing baseline refresh). Precondition: T-IGX-051-G Amendment A1 (digest `4c27504959663521468b52eb91a13c5821c70c26620014a8ecf9028c7aa62dfa`) is signed in this same batch; if it is not signed, this digest is not signed either. The measured counts still return to the Operator before merge (A1.4).

Designated session: one fresh, independent signing session started after the commit that adds this section. Scope: record the Operator's approval of the exact plan digest above for T-IGX-078-C, in the `Approved` section of this ticket, on branch `af-deleg-batch`, for work that targets `development`. The same session signs the other tickets of this batch, each under its own section. It approves no earlier commit, and an earlier `Approved` line in this ticket covers only the digest it was recorded for. It rests on this section. Expires upon recording this decision. Assurance: `process_enforced`.

Recorded by session: local_d3594925-d829-4420-bddd-31ff6aa4ceaa (not the designated signing session).

## Approved

Earlier approval (history only): operator @ 2026-11-29

Approval source: OD-AF-W3-FINAL-01 (ChatGPT ARCH-FREEZE orchestration session, AF-W3-FINAL-IMPLEMENTATION-02).

Decision basis: plan digest `e43b4236b92db148c2f7888206f7726660abd4e48be7c895b3a42ad447839d36` verified against canonical plan file.

Approved: operator-delegate @ 2026-12-04T14:03:54+01:00
Delegation: governance/tickets/T-IGX-078-C.md@4ccb6eff9bd7c80a79d679b0daa6eca5589ea6af
Delegate session: local_a13b6670-7583-4cf1-8e05-f3022204e99b

R-2 attestation supplied by the designated session (local_a13b6670-7583-4cf1-8e05-f3022204e99b):

> I am a newly started session dedicated only to recording this approval. I continue no prior session, had no prior role in the ticket, did no implementation or audit, and my mandate ends on recording.

## Lifecycle state

plan_approved

## Owner checkpoint (2026-12-01 — TYPED-EXPOSURE-ACCEPTANCE-01)

Session: `INTEGRAX | ARCH-FREEZE | W3 | TYPED-EXPOSURE-ACCEPTANCE-01`. `BASE_SHA` `93308b083956f1b5b5843596f1bd7685ae81b70c` (ancestor PASS on `development`). Not independent PASS; OP-B / RW-PLAN row promotion not asserted by implementer.

**FRZ-TYP-01 / FRZ-TYP-03 (shared NT-WF-B01 oracle):**

| Phase | SHA | Node | Exit | Assertion / outcome |
|---|---|---|---|---|
| PRE_FIX | `db7821d4ac70d21178645e12de88072d78acec9a` | `tests/unit/runtime/nexus/test_wf_exposure_payload_typed_seam.py::test_nt_wf_b01_no_object_typed_exposure_annotation_remains` | **1** | `assert hits == []` — six paths with `[object]` erasure (`decision_exposure_mapping.py`, `nexus_decision_exposure.py`, `nexus_loop.py`, `task_finisher.py`, `graph_runner.py`, `task.py`) |
| FIX product | `2fbd21617f8271f256c0a6d1531c93a0bd747cbe` | same B01 | **0** | GREEN |
| Witness @ HEAD | `d4cfcd0b13d051c7e8f27562935455637db6c719` (`development` worktree) | same B01 | **0** | GREEN |

Red-first replay: detached worktree `D:/Projekty/_wt/intergrax/t-igx-078-c-red-first-b01` @ `db7821d4a`; overlay **only** `tests/unit/runtime/nexus/test_wf_exposure_payload_typed_seam.py` from `2fbd2161` (blob `aef3922f3bc277df47121b4f4a8042e174b57eab`). Log `.tmp/session/arch-freeze/T-IGX-078-C/red-first/FRZ-TYP-01-B01_RED_db7821d4.log` SHA-256 `6196B8EBD1186CF00E60B8560EDC5E0EA82AB7C495200CDC510AE6F5A4C8598B`. B01 oracle on `development` (`0c22d973…` blob) is behaviour-equivalent to FIX overlay for `_TYPED_PATHS`, `_OBJECT_TYPED`, and B01 assertion (diff is trailing B03..B06 only — added in `b0f10c1809a3ee777b7f391100926cfd5ac007d8`).

**Implementation chain (unchanged):** product `2fbd21617f8271f256c0a6d1531c93a0bd747cbe`; behavioural completion `b0f10c1809a3ee7777b7f391100926cfd5ac007d8` (TYPED-EXPOSURE-COMPLETION-01).

**EBH-6 Q2-D2:** `tests/qualification/ebh_6/test_ebh_6_q2d2_dual_path.py` — **7 passed**, exit **0** @ `d4cfcd0b`. Log SHA-256 `1BE6F747F48B23EA5C44A88666F97A2445DC10A8933611426FF1F7173DC0D653`. No Q2-D2 gate inversion in this session.

**Mandatory regressions (RW-PLAN lane K1-B):** `tests/qualification/ebh_6/test_ebh_6_q2d2_dual_path.py`, `tests/unit/architecture/test_nt_rpl_red_first_probes.py`, `tests/unit/architecture/test_rw_typ_ratchet_*`, `tests/unit/runtime/nexus/test_wf_exposure_payload_typed_seam.py`, `tests/unit/applications/test_wf_colocated_drain_protocol.py` — **26 passed**, exit **0**. Log SHA-256 `2296B1A9DF67515DA9B345F9D3E124929FF4B804CC9302E8DE7772B59288540D`.

**FRZ-RPL-04:** Operator disposition **RED_FIRST_OUT** unchanged (`RED_FIRST_V5_RED_CLASSES_DECISION.md`). Settlement: NT-WF-C01..C05 green in mandatory bundle; historical NT-RPL-04-P probe green in same run. No new historical red-first replay.

**Pre-G2 (`verify_rw_plan_phase_check3.py --pre-g2`):** `PRE_G2_OP_B_SETTLEMENT=FAIL`, `CHECK3_STRUCTURE_GREEN=YES`, `RED_FIRST_EVIDENCE=INCOMPLETE` (mechanical; RW-PLAN JSON not regenerated this session). Row-level blockers for this ticket until independent OP-B: `FRZ-TYP-01`, `FRZ-TYP-03` listed `EVIDENCE_MISSING` until plan record update / independent receipt. Platform blockers remain: `FRZ-BND-06`, `FRZ-DEBT-02..04`, `FRZ-EXE-02`, `FRZ-PLG-05`, `FRZ-SEC-06`, `FRZ-TEN-02`, `FRZ-TYP-05`.

**Prior package RECOVERY-FAIL-CLOSED-01 (not re-run):** T-IGX-051-E G-20 / PDC-D7-R015; commits `8e0453d40` / `89f7f0fe9`; **11/11** `tests/unit/runtime/long_running` on published ancestry (`b0f10c18` → fix).
