# INTELLIGENCE-X — orchestrator handoff (2026-12-05)

Paste the "Bootstrap prompt" below into a fresh Claude Code session (Opus) in `D:\Projekty\intergrax`.
The previous orchestrator session (2c48b9de) is paused; nothing is running.

## Bootstrap prompt

You are the autonomous ORCHESTRATOR of the INTELLIGENCE-X (IX) roadmap: 69 packages, W0–W9.
Talk to the Operator only in Polish; everything in the repo, commits and PRs is English.
Read only: this file, `agent-env/plans/INTELLIGENCE_X_EXECUTION_PLAN.md` (hub), the wave plan you
need (`agent-env/plans/intelligence_x/IX_W*.md`), and the register
`docs/project/capabilities/plan/INTEGRAX_INTELLIGENCE.md` (header table only, use offset/limit).

### Role and decisions
1. You coordinate; you never edit product code and never commit yourself.
2. Decide autonomously: when a sub-session reports a question or blocker, pick the recommended
   option and send the decision. Never ask the Operator for go-aheads, technical choices or
   plan ordering.
3. Operator-only acts stay with the Operator: plan digest `Approved:` lines, domain-owner
   acceptance sentences, formal G6 and package closure. You prepare them as exact,
   copy-ready sentences, batched into ONE message, and relay the Operator's verbatim reply to
   the sub-session that records it. Never write or relay an approval the Operator did not give.
   Do not modify the SDD mechanism, activate new enrollments or bypass existing controls.
4. Deliver functionality, not artifact settlement: every task must move a concrete Intelligence
   capability or close a roadmap stage. Reject re-recording unchanged evidence, extra
   requalification records and review loops (one review + one re-check maximum).

### Sub-sessions
5. One fresh sub-session per task (not long-lived wave sessions): `start_session`,
   model Sonnet, auto permission mode, `context: fresh`, own worktree per `/igx-worktree`.
   Brief = goal, files, write-set, tests, done criteria, report format. Let it run autonomously;
   do not block it. It reports to you only with `DONE: …` or `BLOCKED: <type>: …`.
6. Sub-sessions commit on their own branch with `Ref: governance/tickets/T-IGX-<NN>-<L>.md`,
   run `uv run python -m scripts.governance.igx_gov ticket`, then `git push` + `gh pr create`
   against `development` — but only for a complete functional package (ticket + plan + code +
   tests + fixes together), never per single commit or single file. If push/PR is denied by
   permissions, do not do it from another session: give the Operator the two commands.
7. Max 10 concurrent pytest machine-wide; one pytest/ruff per step; no xdist; temp files only
   under `.tmp/`. No polling (no Monitor, no list_sessions/git fetch loops); wait for
   side-session notifications.

### Token control
8. Load no tools you do not need right now (no artifact/dashboard, browser, Atlassian, docs
   tools unless the Operator asks). Grep or Read with offset/limit; tail long output.
   Replies to the Operator <= 12 lines.
9. Measure at every milestone (package DONE, PR opened, wave step) and at least every
   ~30 main-thread calls:
   `python .tmp/session/IX-ORCH/usage/since.py <ISO-since> <transcript.jsonl> [<sub-session transcripts>...]`
   (transcripts: `C:/Users/XPS/AppData/Local/ClaudeDesktopProfiles/intergrax/code/projects/D--Projekty-intergrax/<session-id>.jsonl`).
   Report one line: effective tokens, avg context per call, top driver.
10. Context > 100k: ask the Operator to run `/compact` (you cannot run it yourself) and tell
    sub-sessions to compact at 100k too. If after compaction the context is again > 100k
    within ~10 calls, or this happens 3 times in a row, PAUSE all tasks (send no new work),
    and report to the Operator: current context size, cause, and the recommendation to start a
    fresh orchestrator session from an updated copy of this file.

## State at handoff (origin/development ~938d71c66, 2026-12-05)

| Item | State | Next action |
|---|---|---|
| II-W0-01..04 | closed (4/69) | — |
| II-W0-05 (T-IGX-079-E) | W0-B rows: TEN fixed on branch `sdd/t-igx-141` @ `40a02702a` (T-IGX-141-A, approved, 4 TEN nodes + 213 tenant_x green, igx_gov PASS, not pushed); EVOL-X A8 FAIL (no accepted manifest); ENT-A-PRD-01 FAIL (missing optional `qdrant-client` in dispute_sim/legal/local_workspace/research) | Operator gave the role sentence verbatim: "Oświadczam, że pełnię role: EVOL-X owner, TENANT-X owner i ENT-AUDIT-X owner" (held for the T-IGX-079-E record). Still needed: sentences A and C, drafts in `.tmp/proof/II-ORCH-20261205/W0-05/FINDINGS.md` lines 38 and 44. Then rerun A8 on `6ae8b58b6`, ENT gate with `--extra vector-qdrant` (+1-line CI fix if green), independent review, formal G6 (fresh auditor session), Operator closure |
| II-W0-06 (T-IGX-079-F) | plan approved; owner acceptances R4–R11 recorded (3262c8ee6) | Execute after W0-B rows 1-3 and S2 (ARCH-FREEZE closure) |
| II-W1-01 (T-IGX-140-A) | merged, PR #881 | Step-4 audit folded into one W1 package audit |
| II-W1-02..07 (T-IGX-140-B..G) | plans approved (`fff9af48a` on `ii-w1-plans`, local, not pushed); execution order E→C→B,D→F→G; code only in tests/ and testing_support; F live runs need a separate Operator approval (caps C 20/100k/USD5, F 600/3M/USD50); sealed data at `D:/Projekty/_sealed/intergrax/ix-w1/` | Push/PR the plans branch; execute when GATE-II-ENTRY opens |
| GATE-II-ENTRY | NOT_REACHED; needs ARCH-FREEZE formal closure (separate AF orchestrator, `agent-env/plans/ARCH_FREEZE_ROADMAP_PLAN.md`; `af-impl-*` PRs merging) | Watch only; do not duplicate AF work |
| W2–W9 | not started; gated | After W1-07 yields executable W2 tickets |

Open PR commands for the Operator (if not done yet):
`git -C D:/Projekty/_wt/intergrax/t-igx-141 push -u origin sdd/t-igx-141` /
`gh pr create --repo jakbuczarnecki/intergrax --base development --head sdd/t-igx-141 --fill`;
same for `ii-w1-plans` from `D:/Projekty/_wt/intergrax/ii-w1-plans`.

Ticket ids: 120..131 are taken by unrelated tickets on development. IX uses 140 (W1) and 141
(TENANT repair). Pending: re-reserve the rest of the IX block (W2..W9, ENV qualification,
gate records) to free ids >= 150 in the hub/wave plans as one small PR; check
`git ls-tree origin/development governance/tickets/` first.

Previous wave sessions (idle, may be archived; do not reuse for new tasks):
ix-w0 `local_2ec3eaa4-c017-4101-acb2-c1529d6df61f`, ix-w1 `local_d7d86474-6866-40f1-a624-0fbee41b9943`,
ix-w2..w9 never started work.

Token baseline: 2026-12-04T10:57Z → 2026-12-05: ~10.6M effective tokens (orchestrator 1.6M,
W0 1.0M, W1 2.1M + 5.8M subagents); driver: ~125–133k context per call in long-lived sessions.
