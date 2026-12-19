# AFS-W6-05 STATE-X and TRACE-X requalification record (PT-Q06)

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (AFS-W6-05). Legacy refs PT-Q06, T-IGX-052-G. Evidence class: executor run only. This record is not an independent verdict and publishes no PASS.

## Measured tree

Development HEAD `18f8c0f3993c1473d2ff387123200807d3988619` (merge of PR 2152; accepted ENT baseline `38db01540ecb797108ae6d9a054f23205f96f675`). Pins: G2 `bcb445293091656b47c22d6589b23398c0c23666`, FCS `65f08e048a41fc78ae0e9bc3f969b2e45c50318d`. `intergrax/`, `agents/`, `applications/` unchanged by this item. Runs used `python -m pytest -q`, explicit `test_*.py` files, no xdist, unique `--basetemp` per run.

## Results

| Family | Files | Result | Log (not committed) |
|---|---|---|---|
| STATE-X | `tests/qualification/state_x/test_*.py` (13 files) | 747 passed, 6 skipped, 415.11 s, exit 0 | `.tmp/pt/afs-w6-05/state.log` |
| TRACE-X half 1 | files 1-22 of the sorted `tests/qualification/trace_x/test_*.py` list | 514 passed, 1219.49 s, exit 0 | `.tmp/pt/afs-w6-05/trace_h1.log` |
| TRACE-X half 2 | files 23-43 of the same list | 229 passed, 124.63 s, exit 0 | `.tmp/pt/afs-w6-05/trace_h2.log` |

TRACE-X total: 743 passed, 0 failed (43 files). The 6 STATE-X skips are the `redis` importorskip (`tests/qualification/state_x/_r3_r2_support.py:286`; `redis` is not installed in this environment). The AFS-W5-01 fixture fix for STATE-X R3-R2 is in the measured tree; no red node appeared. No new defect found, so no DF row is proposed.

A first single-run attempt for TRACE-X hit the 1500 s bounded limit (exit 124) and was discarded; the split into halves replaced it.

## Reusable verdicts at G2/FCS

None. The only independent STATE-X verdict, `STATE_X_FINAL_CURRENT_HEAD_CERTIFICATION.md`, is accepted at `bd54941d933069b8bfb2819bb819c1cbdbe71576`, not at G2 or FCS. TRACE-X has no final independent verdict; its child rows stay READY FOR AUDIT (R-12 in `arch_freeze_program/AFS_W5_05_DOC_AUDIT_VERDICT.md`).

## Auditor preregistration note

Independent verdict still needed (needs-independent-auditor). The auditor must be a session distinct from planner, implementer, executor and signer.

- Scope: STATE-X and TRACE-X current-head requalification (FRZ-STA, FRZ-REC, FRZ-TRC families), EX-L-13 schema, AUDIT_EVIDENCE producer.
- Inputs: this record; the run counts above; `STATE_X_FINAL_CURRENT_HEAD_CERTIFICATION.md`; `TRACE_X_*_CERTIFICATION.md` files in this directory; `AFS_W5_01_PT_Q04_GATES_RECORD.md`.
- Expected result to preregister: STATE-X 747 passed / 6 skipped (redis importorskip) and TRACE-X 743 passed at `18f8c0f3993c` or a later development HEAD with no product delta.
- Re-run commands: `python -m pytest -q --basetemp .tmp/pt/<run>/ tests/qualification/state_x/test_*.py`; TRACE-X in two halves of the sorted `tests/qualification/trace_x/test_*.py` list (1-22, 23-43), each within a 1500 s bounded run.
- Acceptance: verdicts published PASS by the independent auditor; until then AFS-W6-05 stays open.
