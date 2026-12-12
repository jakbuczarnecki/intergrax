# ECS-S5-24 (WB10): DIS disposition record

Stage: DIS (producer). Evidence: `EVIDENCE.md`, `evidence/`; run revision `d979f9c4cf947e741d1eba34aa64b52c894df98b`. Oracles: `PREREGISTRATION.md`.

| Finding | Observation (manifest entry) | Disposition |
|---|---|---|
| EQOA-A2-019 P6 restart/resume surface changed; P6 gates failed on an unclassified path | cmd 1: `q02`, `q08`, `q11` red on the new path `applications/local_workspace_application/host/source_scope_authority.py` (`G_UNCLEAR`); `q10`, P5 `q03`, `q04`, `q13` green. Root cause: the file (added by `057c6c934`, EDER-N-0001) has no row in the P6 classifier; read in full, it only forwards `resume_checkpoint` and `restore_existing_execution` to the canonical executor. | `CONFIRMED_DEFECT` (test-side classification lag, not a product defect), corrected in COR with a negative test; DRV cmd 3 green. The historical red path `impact_map.py` is not red at this revision. The 159/50 counts and owner-matrix equality are asserted by the passing gates; their values were not read out here. "Pass at FCS" is closed by ECS-S6-01 / ECS-S7-*, not here. |
| EQOA-A2-030 DUP-X / ROADMAP-REPLAY-X / EBH-7 acceptance on absent artefacts | cmd 2: the zip is absent, no `exports/`; the only tracked logs are red runs at other revisions. | `CONFIRMED_EVIDENCE_GAP` and `EXACT_BLOCKER`: the 44/480/32-passed logs are not recoverable and are not reconstructed. Bounded re-execution defined (below), NOT RUN here (DUP-X, ROADMAP-REPLAY-X and EBH-7 are outside this item's allowed test scope; ROADMAP-REPLAY-X gates are owned by ECS-S5-36 and the ECS-S2-03 replay window). Owner: ECS-S5-36 for the replay gates, ECS-S6-01 / ECS-S7-* for the certifying run. |
| EQOA-A5-012 STATE-X / TRACE-X closed-world gates not run after the replay | cmd 1: STATE-X final R1 19/19, TRACE-X P4 R5 14/14, P5 closed-world 15/15 passed; P6 closed-world red on the path above, green after COR. | `REFUTED_AT_REV` for "gates not run / result unknown" (retained logs now exist at this revision, subject to AUD); the P6 part is the A2-019 defect, corrected. Whole-directory runs were not needed (the one red had a single cause, corrected). The certifying run at FCS and the independent acceptance of new durable-family classifications remain: ECS-S6-01 / ECS-S7-*, AUD. |

## Bounded re-execution for A2-030 (defined, not run)

At an agreed pin, on a clean worktree, each with the junit file and log kept under the item's `evidence/` and digests recorded: `uv run pytest tests/qualification/dup_x -q --tb=line --junitxml=<run>/dup_x.xml` (44 test functions expected); the ROADMAP-REPLAY-X mechanical exit gates by ECS-S5-36; the EBH-7 profile named in `EBH_7_PROTOCOL_03_EXECUTION_PACKAGE.md`. Broad runs are Operator-mode.

## Proposed register changes (register.jsonl not edited here)

- EDER-F-0049: disposition `REQUALIFY_PENDING` stays until the FCS run; add this item's evidence (red path found and corrected, DRV green) and pending AUD.
- EDER-F-0168: same; STATE-X and TRACE-X gate logs now exist at `d979f9c4c`.
- EDER-F-0059: `VERIFICATION_PENDING` to `BLOCKED_EXACT` (artefacts unrecoverable; bounded re-execution defined; owner ECS-S5-36 / ECS-S6-01).

## Stage state

| Stage | State |
|---|---|
| AUD | PENDING (independent verdict by another agent; none written here) |
| COR | done: `COR_DRV_CLS_RECORD.md` |
| DRV | done: cmd 3 |
| CLS | recorded as not closed: AUD is PENDING and FCS conditions remain |
