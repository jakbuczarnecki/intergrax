# INTELLIGENCE-X run under M-005

Mandate: governance/mandates/M-005.yaml

Orchestrator checkpoint (uncommitted; worktree `D:/Projekty/_wt/intergrax/ix-m005`, base `33c9ce076`).

Facts established at start (2026-12-07):

- M-005 / M-006 merged by the Operator (#1061). Main checkout is behind and dirty with foreign files: do not touch it.
- Register `docs/project/capabilities/plan/INTEGRAX_INTELLIGENCE.md`: 4/69 closed (II-W0-01..04); no gate reached.
- T-IGX-150-A runs in session `local_ab7cef82-48bb-44e6-b4ab-86b0eaad0b05` (worktree `t-igx-150-a-longpaths`): never touch.
- II-W0-05 new candidate needs T-IGX-150-A merged (PLAN_T-IGX-079-E A1.2). II-W0-06 execution needs II-W0-05 closed (D5).
- W1 execution needs formal ARCH-FREEZE closure and GATE-II-ENTRY. Only the II-W1-01 read-only candidate precedes it.
- D12 (ADAS file in R and C only) is one-time; never merge R/C; any control rejecting them returns to the Operator.
- Orchestrator does not commit; `igx-implementer` commits. Merge only via review-run + `igx_gov merge`.

## Steps

- [x] P1 (Operator merged #1068 fc245b35c and #1070 ce103ffa5 on 2026-12-07; no recorded independent review) Migrate T-IGX-079-E, 079-F, 140-A..G to M-005 and reconcile the execution register (U-02, U-03, U-04, D5-D12); one PR, reviewed and merged by the guard.
- [x] P2 Diagnostic (non-evidence) @ 33c9ce076: EVOL-X P03 + TENANT-X final 53 passed; ENT-A-PRD-01 (ENT_AUDIT_X_SEMANTIC=1) 1 passed. No defect to fix. Short-path worktree: does not replace T-IGX-150-A or the A5 population.
- [x] P3 Verify the II-W1-01 read-only baseline candidate against current development (drift section; PR #1070, merge pending).
- [x] P4 Check II-W0-06 documentary preparation against MP 4.2 and fill real gaps (annex; PR #1070, merge pending).
- [!] P5 II-W0-05 qualification - waiting: Phase A agent (worktree ix-w0reh, records branch igx/ii-w0-05-records).
      Candidate frozen and verified: T=f0395e69b R=d35349186 C=0e859ff1d (igx/ii-w0-05-candidate; never merge).
      D12 spent. Preflight on T green (A5 354/354). Then Operator: manifest acceptance, ready_for_audit, G6, closure. D12 is one-time: preflight at tip
      first, freeze R/C only on green (agent in worktree ix-w0reh); then Phase A in a second agent, Phase B proposal.
      Freeze after the P8 rehearsal reports. Follow PLAN_T-IGX-079-E A1.3-A1.5; D12 once.
- [!] P6 II-W0-06 execution and closure - waiting: II-W0-05 formal closure.
- [!] P7 IX-R03..IX-R11 - waiting: formal ARCH-FREEZE closure and Operator GATE-II-ENTRY.

- [x] P8 Rehearsal (non-evidence): TEN-IDENTITY, TEN-FINAL, ENT-A-PRD-01 pass; A5 330 passed, 4 failed (from #1073),
      20 transient git-config errors. Candidate run notes: re-sync `--extra dev-ci --extra vector-qdrant` after
      every smoke (smoke drops qdrant-client); smoke ~21 min; A5 ~35 min in `@argfile` batches; run A5 when
      parallel sessions are quiet. Logs: ix-w0reh/.tmp/proof/ix-w0-rehearsal/.
- [x] P12 Repin EVOL-X VL3 manifest: PR #1117 Operator-merged 2026-12-07T18:24:58Z (b933b5605), no recorded
      independent review (review-run login expired; session local_811a404c denied review-record by classifier).
- [x] P9 Second-agent cycle check: no cycle (402/988 -> 403/1033, script ix-p4/.tmp/session/ix-dag-independent/g.py).
- [x] P11 Annex corrected: PR #1078 @ ac6cc78bb (review-run: "Not logged in"; Operator merge or CLI login): :102 misses predecessor "Independent SEF engineering work and
      authority" -> scoped SEF adoption (MP blob 03ed43dc l.203); :105 C-SEF-01..03 vs C-SEF-01 source tension;
      :120 state that counts depend on granularity and record the second-agent result.
- [x] P10 GATE-II-ENTRY = ARCH-FREEZE formally closed + every W0-06-approved Foundation criterion accepted with
      evidence + baseline and execution authority recorded (MP:121, 109, 3232, 3426); only the Operator opens it
      (MP:156). ENTRY-W1 = EXIT-W0 + that gate. Before it: only the II-W1-01 read-only candidate (RM:115, MP:3260);
      MP:74 mentions overlapping preparation but names no package and grants no authority.

## Final state (Operator stop, 2026-12-08)

- The Operator paused and then ended execution. Guard state: STOPPED, not complete.
- Register 4/69 closed. II-W0-05 not closed.
- Candidate frozen and pushed on `igx/ii-w0-05-candidate` (T `f0395e69b`, R `d35349186`, C `0e859ff1d`); never merge.
  D12 is spent.
- Phase A was interrupted without a result; no records branch exists. Restart Phase A from the beginning at C
  (PLAN_T-IGX-079-E A1.5). Preflight on T was green (A5 354/354, evol_x gates 219) and is not evidence.
- After Phase A: Operator manifest acceptance, `ready_for_audit`, G6, closure; then II-W0-06. W1 needs ARCH-FREEZE
  closure and GATE-II-ENTRY.

## Decisions log

- 2026-12-07 Operator: sole task is INTELLIGENCE-X; other programs are external entry conditions; no routine
  go-ahead questions. #1073 is open (M-006: Operator merges); P5 starts after it.

- PR #1068 @ 0595cc629 (P1) and PR #1070 @ 1feb5dd65 (P3/P4) sent to review/merge session local_811a404c: headless
  `review-run` fails here with "Not logged in". P1 is ticked once #1068 is merged.
- Diagnostic: `-p no:cacheprovider` breaks collection in this repo; rerun without it (task bny405cs3).
