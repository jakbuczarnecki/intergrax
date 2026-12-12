# ECS-S5-24 (WB10): DIS disposition record

Stage: DIS (producer). Evidence: `EVIDENCE.md`, `evidence/`; run revision `d979f9c4cf947e741d1eba34aa64b52c894df98b`. Oracles: `PREREGISTRATION.md`.

| Finding | Observation (manifest entry) | Disposition |
|---|---|---|
| EQOA-A2-019 P6 restart/resume surface changed; P6 gates failed on an unclassified path | cmd 1: `q02`, `q08`, `q11` red on the new path `applications/local_workspace_application/host/source_scope_authority.py` (`G_UNCLEAR`); `q10`, P5 `q03`, `q04`, `q13` green. Root cause: the file (added by `057c6c934`, EDER-N-0001) has no row in the P6 classifier; read in full, it only forwards `resume_checkpoint` and `restore_existing_execution` to the canonical executor. | `CONFIRMED_DEFECT` (test-side classification lag, not a product defect), corrected in COR with a negative test; DRV cmd 3 green. The correction is now delivered by #1659 (`609ff979b`, same entry plus a committed inventory snapshot); this branch uses development's file. Confirmed again on the merged revision `4ea772180`: cmd 7 22 passed (q02, q08, q11 green), cmd 8 97 passed, cmd 9 3 passed with 0 skipped. The historical red path `impact_map.py` is not red at this revision. The 159/50 counts and owner-matrix equality are asserted by the passing gates; their values were not read out here. "Pass at FCS" is closed by ECS-S6-01 / ECS-S7-*, not here. |
| EQOA-A2-030 DUP-X / ROADMAP-REPLAY-X / EBH-7 acceptance on absent artefacts | cmd 2: the zip is absent, no `exports/`; the only tracked logs are red runs at other revisions. Amendment 01: cmd 4 ran the 7 `dup_x` files at `0d71b7212`: 44 passed. | `CONFIRMED_EVIDENCE_GAP` stays for the historical zip, logs and the 44/480/32 counts (not recovered, not reconstructed; the new run is new evidence at its own revision). DUP-X part: new retained run, 44 passed at `0d71b7212` (subject to AUD). `EXACT_BLOCKER` for EBH-7: `EBH_7_PROTOCOL_03_EXECUTION_PACKAGE.md` names no test file; the profile is the full `tests/qualification/ebh_7/` directory (42 files; 625 passed / 9 skipped in the last green CI replay) with F10 regression nodes through `unit-tests.yml` `profile=ebh7_p3_l3`. CI route checked: `igx_gov ci-run` does not offer `ebh7_p3_l3`, and in the `ci full` run 48957395618 at `4cc2afcb9` the gate-tests job was cancelled, so it gives no EBH-7 result. The test files are not listed one by one to avoid the broad-run rule. Settling route: a completed CI full run on the joint revision (ECS-S6-01) whose collected tests include `tests/qualification/ebh_7`, or Operator mode (the Operator sets the heavy-test switch outside the agent session). Owner: Operator / ARCH-FREEZE. ROADMAP-REPLAY-X: not run here; owner ECS-S5-36, no result claimed. The EBH-7 certifying run and the independent acceptance are ECS-S6-01 / ECS-S7-*. |
| EQOA-A5-012 STATE-X / TRACE-X closed-world gates not run after the replay | cmd 1: STATE-X final R1 19/19, TRACE-X P4 R5 14/14, P5 closed-world 15/15 passed; P6 closed-world red on the path above, green after COR. | `REFUTED_AT_REV` for "gates not run / result unknown" (retained logs now exist at this revision, subject to AUD); the P6 part is the A2-019 defect, corrected. Whole-directory runs were not needed (the one red had a single cause, corrected). The certifying run at FCS and the independent acceptance of new durable-family classifications remain: ECS-S6-01 / ECS-S7-*, AUD. |

## Bounded re-execution for A2-030

Done (amendment 01): DUP-X, 7 files, 44 passed (cmd 4). Still to run by others: the ROADMAP-REPLAY-X mechanical exit gates (ECS-S5-36) and the EBH-7 profile (the whole `tests/qualification/ebh_7/` directory, Operator mode (the Operator sets the heavy-test switch outside the agent session) or CI), each with junit and log kept and digests recorded.

## Proposed register changes (register.jsonl not edited here)

- EDER-F-0049: disposition `REQUALIFY_PENDING` stays until the FCS run; add this item's evidence (red path found and corrected, DRV green) and pending AUD.
- EDER-F-0168: same; STATE-X and TRACE-X gate logs now exist at `d979f9c4c`.
- EDER-F-0059: keep `VERIFICATION_PENDING` (not closed): historical artefacts unrecoverable (`CONFIRMED_EVIDENCE_GAP`); DUP-X bounded run done (44 passed at `0d71b7212`); open parts: ROADMAP-REPLAY-X (ECS-S5-36) and EBH-7 (exact blocker: a completed CI full run on the joint revision (ECS-S6-01) that collects `tests/qualification/ebh_7`, or Operator mode); independent audit required (impact BLOCKS/HIGH).

## Stage state

| Stage | State |
|---|---|
| AUD | PENDING (independent verdict by another agent; none written here) |
| COR | done: `COR_DRV_CLS_RECORD.md` |
| DRV | done: cmd 3 |
| CLS | recorded as not closed: AUD is PENDING and FCS conditions remain |
