# T-IGX-100-A | SDD delivery recovery (lean-first)

Source design: `docs/project/maintainers/architecture/SDD_AUTONOMOUS_DELIVERY_ARCHITECTURE.md` (SDD-ARCH-001 2.0-R1) and `docs/project/maintainers/plans/SDD_AUTONOMOUS_DELIVERY_ROADMAP.md` (SDD-ROADMAP-001 2.0-R1), both on `origin/development` @ `03bfbad31` (local `development` is 1 commit behind: run `git pull --ff-only` first).

## 1. Context

Delivery through File Exchange v1.4.2 does not advance the four roadmaps (AF, EC, II, AHE). In the audited window 13 of 21 commits were SPEC/REPORT, 0/4 roadmaps gained a formal closure, and most recent REPORTs are PARTIAL. Code inspection (2026-12-02) confirms the root causes the architecture names:

| Root cause | Verified fact in the repo |
|---|---|
| RC-06 permanent red CI | `iiac_activation_gate.py:731-740` (ACT-N11) fails because 240+ product paths changed since `audit_execution_sha 6d88e7e`; `test_iiac_activation_gate.py:251` and the fresh-clone tests in `governance-fast` go red on every product change |
| RC-07 setup regressions | L0 = 8420 B > 8192 (`sync_agent_env.py:411` counts CRLF for rules, LF for CLAUDE/AGENTS); H2 expects `coordination/` in `.cursorignore` (`check_cursor_token_setup.py:14-18,185`); `CLAUDE_SURFACE_PINS` mismatch for `intergrax-core.md` and `agent-env/agents` (`test_claude_surface_unchanged.py:26-35`); `D:/` Path fixtures in `tests/unit/cursor/test_igx_worktree_layout.py:36-62`; no uv fallback (`check_environment_conformance.py:193-201`) |
| RC-01/02 invalid SPEC, divergent parsers | `check_file_exchange.py` never validates SPEC files; path regex copied 3x (checker L15, `cursor_development_push.py` L16, `.codex/hooks/igx_codex_guard.py` L35); field parsing differs (exactly-one vs first-prefix); publication modes 3 vs 2 |
| RC-03 declaration = evidence | deep receipt checks only for `COMPLETE` (`check_file_exchange.py:93`); EC-0005 COMPLETE with red CI |
| RC-04 guard holes | `.githooks/pre-push` ignores stdin ref lines; `check_range` passes when `origin/development` is missing (L162); skip env / `profile=off` bypass the File Exchange check (`run_push_gate.py:22-30`); Cursor guard routes every `HEAD:development` as REPORT without task binding; Codex product route duplicates logic (L249-279) |
| RC-05 circular CI/report | `unit-tests.yml:22-28` excludes `**/*.md`: SPEC/REPORT-only pushes run no CI; no workflow runs the checker |
| RC-11 manual handoff | only `scripts/cursor/igx_factory_supervisor.py` (`cursor-agent -p`) exists; no Claude Code / Codex launcher |

### Alignment assessment (does the roadmap reach the goal?)

The diagnosis and the invariants are correct, and fixing RC-01..07 is necessary. As written, however, the roadmap itself risks the failure it describes: 12 packages, 6 waves, 28 test groups and an F6 exit that needs full A5 plus four accepted capabilities before "normal delivery" resumes. This plan keeps every invariant but changes the execution economics:

| Roadmap element | Decision in this plan | Why |
|---|---|---|
| RCV-00 baseline/authority | KEEP, compressed into W0 (one ticket, one decision wave) | authority is the real precondition for every edit |
| RCV-01 runtime regressions | KEEP, first code wave (W1) | cheap, unblocks CI |
| RCV-02/03/04/05 core | KEEP, lean (W2): one shared contract module, guard reads real ref update, CI validates artifacts, explicit post-CI phase | removes RC-01..05 without a new engine |
| RCV-04 finalization lease | SIMPLIFY: single host = git non-fast-forward rejection + expected old SHA from pre-push stdin + local lock file | multi-host arbiter not needed for one operator host; limitation documented |
| RCV-03 E2 provenance | SIMPLIFY: acceptance-critical proof = CI (E3) + fresh-session replay; no custom attestation infra | CI is already an independent producer |
| RCV-06 IIAC/ACT-N11 | KEEP, decision-led (W3): narrow comparison + candidate qualification + Session B | the single largest blocker |
| RCV-07/08 pilot + coordinator | KEEP (W4), pilot = EC-0006 (already authorized by OD-EC-R04-LIFECYCLE-REPAIR-01) | first real accepted capability = proof the system works |
| RCV-09 debt | KEEP as research + normal SPECs (W5) | no new qualification tasks for valid evidence |
| RCV-10 A5 dispatcher | DEFER/time-box (W6, optional): Claude Code coordinator launching worktree sessions | delivery must not wait on automation |
| RCV-11 final 4/4 qualification | REPLACE by normal roadmap delivery after W4; measured, not gated | program stop condition (roadmap §15) reached earlier |

Product delivery on the four roadmaps resumes right after W4 (first accepted capability), not after F6.

## 2. Decisions D0 (approved together with this plan)

| ID | Decision | Consequence |
|---|---|---|
| D0-1 | Lean-first variant (table above) | RCV-10 full A5 and RCV-11 4/4 become optional, measured outcomes |
| D0-2 | ACT-N11: narrow to material governance/activation paths + add per-candidate product qualification, then Session B re-audit and two-phase activation | needs separate auditor session; historical certificates stay bound to their SHA |
| D0-3 | Publication: implementers commit on worktree branches; orchestrator merges a wave branch after review; Operator pushes/merges one PR per wave | no authority expansion; guarded direct push by Claude stays out of scope |
| D0-4 | New ticket `T-IGX-100-A` "SDD delivery recovery (lean)" with PLAN + digest; write set = §6; `Approved:` by Operator or operator-delegate | all commits carry `Ref: governance/tickets/T-IGX-100-A.md` |
| D0-5 | Executors = Claude Code `igx-implementer` (model `sonnet`, `isolation: worktree`); researchers = `igx-researcher` (sonnet); reviewer = `igx-reviewer` (opus, fresh context) | Claude Code is qualified only for SDD-infra work in this plan, not as File Exchange product executor until W4 pilot proves it |

Stop and escalate (`ESCALATION:`) only for: change outside §6 write set, IIAC/G2 ladder conflict, held-path restriction once G2 is set, failing test that can only be fixed by weakening an assertion.

## 3. Roles and execution protocol for sub-agents

- **Orchestrator** (this session, Opus): prepares ticket/plan, launches tasks, reviews diffs, merges task branches into `sdd/wave-<n>`, updates the progress table (§7). Never commits product code itself.
- **Task card contract** (every task below): `Agent`, `Model`, `Read scope`, `Edit scope`, `Tests` (exactly one `uv run pytest ...` command), `DoD`. The implementer must: stay inside Edit scope; run the one test command; commit with English message + `Ref:` trailer, no AI attribution; end with `DONE: <sha> <one line>` or `BLOCKED: <type>: <what, options, recommendation>`.
- **Review**: `igx-reviewer` checks each task diff against its card (scope, DoD, no weakened assertions). One review per task; findings go back to the same implementer once.
- **Parallelism**: max 3 concurrent implementers, never two on the same file (Windows memory budget, core rule "one pytest per step").
- Worktrees via `/igx-worktree` layout under `../_wt/intergrax/<slug>`.

## 4. Waves and task cards

### W0 — Authority and baseline (RCV-00) — orchestrator + researchers

| Task | Agent/Model | Content | DoD |
|---|---|---|---|
| W0.1 | orchestrator | `git pull --ff-only`; write `governance/tickets/T-IGX-100-A.md` + `governance/tickets/plans/PLAN_T-IGX-100-A.md` (write set §6, waves, D0); compute digest (`scripts/governance/plan_digest.py`) | `verify_plan_approval.py` passes after Operator `Approved:` line |
| W0.2 | igx-researcher / sonnet | Baseline inventory: current `governance-fast` and `evol-x-b4-preflight` failing test IDs on development HEAD (from latest Actions run via `gh run view --log-failed`, read-only), mapped to root cause RC-06/RC-07/other | table test → root cause → owner wave; saved to `.tmp/session/sdd-w0/baseline.md` |
| W0.3 | igx-researcher / sonnet | Acceptance-record map (F1.05): for AF/EC/II/AHE the exact register entry + role allowed to update it (RW_PLAN, PLATFORM_ENTERPRISE_COMPLETION_ROADMAP, INTEGRAX_INTELLIGENCE, ADAPTIVE_HARNESS_EVOLUTION, tickets 076-A/098-C/093-D) | `.tmp/session/sdd-w0/acceptance_map.md`, no invented IDs |
| W0.4 | Operator | Approve T-IGX-100-A (D0-1..5) | `Approved:` line present |

### W1 — Green runtime baseline (RCV-01) — 4 parallel implementers

| Task | Edit scope | Change | Tests |
|---|---|---|---|
| W1.1 L0 budget + pins | `scripts/governance/sync_agent_env.py`, `agent-env/rules/intergrax-core.md`, `.gitattributes`, `tests/unit/governance/test_claude_surface_unchanged.py`, generated adapters via `sync_agent_env.py` | count all L0 files as LF bytes; trim duplicated text in `intergrax-core.md` to ≤ 8192 total without losing a rule; `agent-env/rules/*.md eol=lf`; regenerate adapters; update the two `CLAUDE_SURFACE_PINS` with a comment naming the intentional commits | `uv run pytest tests/unit/governance/test_agent_env_sync.py tests/unit/governance/test_claude_surface_unchanged.py -q`; `sync_agent_env.py --check` twice, no diff |
| W1.2 H2 indexing | `scripts/ci/check_cursor_token_setup.py`, its test in `test_agent_env_sync.py` (coordinate: W1.2 starts after W1.1 merges if same test file is touched) | require `coordination/` in `.cursorindexingignore`, forbid it in `.cursorignore` | same test file, `-k cursor_token` |
| W1.3 cross-OS fixtures | `tests/unit/cursor/test_igx_worktree_layout.py`, `tests/unit/governance/test_cursor_integration_guard.py` | use `PureWindowsPath`/`tmp_path` parameterization; guard semantics unchanged | `uv run pytest tests/unit/cursor/test_igx_worktree_layout.py tests/unit/governance/test_cursor_integration_guard.py -q` |
| W1.4 uv fallback | `scripts/maintenance/check_environment_conformance.py` + its test | after `shutil.which`, try `~/.local/bin/uv(.exe)` and `UV` env; same error when none | its unit test |

Wave exit M1: `uv run pytest tests/unit/governance -q` shows only ACT-N11-caused failures (compare with W0.2). One PR `sdd/wave-1`.

### W2 — Integrated delivery core (RCV-02..05, File Exchange 1.5) — sequential core, then parallel

| Task | Edit scope | Change | Acceptance tests (roadmap IDs) |
|---|---|---|---|
| W2.1 shared contract | new `scripts/governance/file_exchange_contract.py`; `check_file_exchange.py` | single source: path regex, strict field parser, publication modes, SPEC validator (`spec` subcommand: Execution Directive + 5 headings, contract version, 40-hex SHAs verified with `git cat-file -t`, unique R/CP IDs with expected exit/oracle, explicit new files, phase per gate `pre`/`post`). Legacy selection by trusted activation commit (constant `CONTRACT_1_5_ACTIVATION` set at W2.6), not by header. Report checks for every status: identity always; COMPLETE requires all `pre` gates PASS, `post` gates may be PENDING; exit 125 and unexpected codes rejected | T01, T02, T03, T10, T11, T15 with fixtures copied from AF-0007, II-0004, AHE-0003, EC-0005 into `tests/unit/governance/fixtures/file_exchange/` |
| W2.2 guard parity (after W2.1) | `scripts/hooks/cursor_development_push.py`, `scripts/hooks/igx_cursor_integration_guard.py`, `.codex/hooks/igx_codex_guard.py`, `.githooks/pre-push`, `scripts/ci/run_push_gate.py` | all three import the contract module; pre-push passes stdin `<local_ref> <local_sha> <remote_ref> <remote_sha>` to the gate; range = `remote_sha..local_sha` (fail closed when unknown); File Exchange check runs before skip env/profile off for `development`; Cursor guard binds push to task (artifact type from range); Codex product route uses shared helper (incl. linked-worktree hooksPath); local finalization lock `.git/igx-finalize.lock` (owner, pid, expiry) acquired before final test, rejected if stale owner | T04, T05, T13, T14, T18 (single-host), parity test running the same fixtures through Cursor, Codex and pre-push |
| W2.3 artifact CI (parallel with W2.2) | `.github/workflows/unit-tests.yml` (or new `file-exchange.yml`) | job on push/PR touching `coordination/**`: run `check_file_exchange.py spec|report` on added files using the checker from the base commit (trusted); product paths keep the existing filters | T21 (verified on the wave PR) |
| W2.4 templates + instructions | `coordination/README.md`, `SPEC_TEMPLATE.md`, `REPORT_TEMPLATE.md`, `ARCHITECT_COORDINATOR_INSTRUCTIONS.md` | v1.5: gate `phase`, REPORT post-publication section = PENDING allowed, acceptance recorded by Coordinator in the domain register (W0.3 map), ROADMAP PROGRESS block, explicit "Executor COMPLETE ≠ task ACCEPTED"; shorter text | checker validates both templates' examples |
| W2.5 acceptance reconcile | new `scripts/governance/file_exchange_accept.py` + test | read REPORT + `gh run` result for exact candidate SHA; print ACCEPTED/OPEN/RECOVERY per architecture §9.4 table; idempotent; no register writes (Coordinator writes) | T16, T17, T20 with recorded `gh` JSON fixtures |
| W2.6 activation | orchestrator + igx-reviewer (opus, fresh) + Operator | independent review of whole wave diff against INV-01..12; Operator pushes wave PR; set `CONTRACT_1_5_ACTIVATION` to the merge commit in a follow-up commit | T26: old guard admitted the migration, new guard denies a tampered fixture |

Exit M2-core: all W2 tests green in one `uv run pytest tests/unit/governance -q`; artifact CI job green on the PR.

### W3 — IIAC / ACT-N11 (RCV-06A/B) — can start W3.1 in parallel with W1

| Task | Agent/Model | Content | DoD |
|---|---|---|---|
| W3.1 design memo | igx-researcher / sonnet → igx-architect / opus | consumers (`verify_iiac_policy_activation.py:21`, `verify_iiac_role_separation.py:37,166`, `evol_x_closure_publication_preflight.py:127,141,198-205,1632`, `iiac_common.py:118-133`, `lint_iiac_closure_regex.py:31`, `pdc_x_wbs.py` text refs); SHA ladder state (G2/RB-2/FCS unset); exact replacement protection | `docs/project/maintainers/qualification/IIAC_ACT_N11_SCOPE_CORRECTION.md` with write set; Operator confirms within D0-2 |
| W3.2 implementation | igx-implementer / sonnet | ACT-N11 compares only material governance/activation paths; new candidate-qualification check: product change since audit ⇒ "policy IN_FORCE, product NOT_CERTIFIED" (distinct state, never PASS for certification); consumers updated; all negative/tamper tests kept | `uv run pytest tests/unit/governance/test_iiac_activation_gate.py tests/unit/governance/test_evol_x_real_repo_fresh_clone.py tests/unit/qualification/test_evol_x_closure_preflight_b4.py -q` (T25) |
| W3.3 Session B | separate auditor session (delegated signing allowed) | independent re-audit + two-phase activation record per IIAC protocol | new activation record; `governance-fast` and `evol-x-b4-preflight` green on development (M1 complete) |

If W2 later changes material governance paths, W3.3 activation is repeated once at the end of W2 (RCV-06C), not per task.

### W4 — First accepted capability (RCV-07/08, pilot EC-0006)

| Task | Agent/Model | Content | DoD |
|---|---|---|---|
| W4.1 SPEC refresh | orchestrator (Coordinator) | re-issue EC-0006 as successor SPEC under v1.5 if 1.4.2 SPEC fails `spec` validation; otherwise keep | `check_file_exchange.py spec` PASS |
| W4.2 execute | igx-implementer / sonnet, worktree | RED on baseline, fix in `strict_production_serving.py` scope (T-IGX-098-C write set), GREEN, regressions; REPORT v1.5 | witnesses recorded with real exit codes |
| W4.3 verify | fresh igx-implementer / sonnet session in read-only mode (no commit) | replay witnesses on frozen candidate SHA/tree; if FAIL → back to W4.2 same session (T07) | independent PASS on exact candidate |
| W4.4 publish + accept | Operator push; orchestrator runs `file_exchange_accept.py`, updates EC register entry (W0.3) | ROADMAP PROGRESS shown (3 levels) | M3: one capability ACCEPTED with green CI (T06, T07, T22, T28) |

### W5 — Debt settlement + resume delivery (RCV-09) — 4 parallel researchers, then normal SPECs

One igx-researcher (sonnet) per domain: AF-0005..0007, EC-0004..0006, II-0003..0004, AHE-0002..0003 (+ OD-AHE-08 inventory, REPLAY-X exits). Output: disposition table (accepted / needs correction / blocked with owner+resume predicate) in `.tmp/session/sdd-w5/<domain>.md`. Orchestrator then issues at most one active SPEC per roadmap under v1.5 and runs the W4 loop per domain. From here this is normal roadmap delivery.

### W6 — Optional, time-boxed: A5 handoff (RCV-10)

Feasibility first (F1.06): the Coordinator is a Claude Code session on the same Windows host, so launch = `Agent` with `isolation: worktree` or a started session; result = `DONE:` line + REPORT on origin. Qualify two consecutive real tasks handed off without manual path transfer (T27), restart/duplicate handling via REPORT/CI reconciliation (T19). Budget: 2 working days; if not qualified, record limitation and keep path-only handoff.

## 5. Order and parallelism

```
W0 ──► W1 (4 parallel) ──► W2.1 ──► W2.2 ║ W2.3 ║ W2.4 ║ W2.5 ──► W2.6 ──► W4 ──► W5 ──► (W6 optional)
  └──► W3.1 ──► W3.2 ──────────────────────────────────────────► W3.3 ─┘ (W3.3 before W4.4 acceptance)
```

## 6. Write set for T-IGX-100-A

`scripts/governance/{check_file_exchange.py,file_exchange_contract.py,file_exchange_accept.py,sync_agent_env.py,iiac_activation_gate.py,iiac_common.py,verify_iiac_policy_activation.py,verify_iiac_role_separation.py}`, `scripts/qualification/evol_x_closure_publication_preflight.py`, `scripts/hooks/{cursor_development_push.py,igx_cursor_integration_guard.py}`, `.codex/hooks/igx_codex_guard.py`, `.githooks/pre-push`, `scripts/ci/{run_push_gate.py,check_cursor_token_setup.py}`, `scripts/maintenance/check_environment_conformance.py`, `.github/workflows/unit-tests.yml` (+ optional `file-exchange.yml`), `.gitattributes`, `agent-env/rules/intergrax-core.md` + generated adapters, `coordination/{README,SPEC_TEMPLATE,REPORT_TEMPLATE,ARCHITECT_COORDINATOR_INSTRUCTIONS}.md`, `tests/unit/governance/**`, `tests/unit/cursor/test_igx_worktree_layout.py`, `tests/unit/qualification/test_evol_x_closure_preflight_b4.py`, IIAC docs/records listed in W3, roadmap status table in `SDD_AUTONOMOUS_DELIVERY_ROADMAP.md` §3/§14. Product code only via existing domain tickets (W4/W5).

## 7. Verification and progress

- Per task: the card's single pytest command + reviewer PASS.
- Per wave: `uv run pytest tests/unit/governance -q` once; wave PR CI (`governance-fast`, `evol-x-b4-preflight`, artifact job) green before Operator merge.
- End-to-end: W4 pilot = real FAIL→fix→independent PASS→push→CI→acceptance, ROADMAP PROGRESS before/after.
- Progress table maintained by the orchestrator in roadmap §14 after each wave: packages accepted /12, regressions remaining, accepted capabilities /4, elapsed time, Operator interventions (target: one approval per wave).

## 8. Explicitly out of scope

Multi-host finalization arbiter, cryptographic attestation of verifier receipts, durable dispatcher database, Antigravity/Codex runtime qualification (kept on existing routes), any change to held paths once G2 is set, rebinding historical audit SHAs.

## 9. Execution binding (W0)

Baseline: `03bfbad31` on development. W0.2 baseline (Regression gate run 46819635326 at `2a9d934a9`): 30 failing tests; 6 RC-07 (W1: `test_agent_env_sync.py` x3 incl. `test_every_rule_has_loading_mode_and_description`, `test_claude_surface_unchanged.py` x1, `test_cursor_integration_guard.py` worktree cases x2), 24 IIAC/EVOL-X (W3: `test_evol_x_real_repo_fresh_clone.py` x13, `test_iiac_activation_gate.py` x1, `test_evol_x_closure_preflight_b4.py` x10; W3.1 classifies ACT-N11 versus evidence drift).

Worktree slugs (layout `D:/Projekty/_wt/intergrax/<slug>`, branch `sdd/<slug>`): `sdd-wave1`, `sdd-w1-l0`, `sdd-w1-h2`, `sdd-w1-xos`, `sdd-w1-uv`, `sdd-wave2`, `sdd-w2-core`, `sdd-w2-guard`, `sdd-w2-ci`, `sdd-w2-docs`, `sdd-w2-accept`, `sdd-w3-actn11`, `sdd-w4-ec6`. Task branches are integrated into the wave branch by an implementer (`may_commit`); the orchestrator does not commit.

Ticket and plan files: `governance/tickets/T-IGX-100-A.md`, `governance/tickets/plans/PLAN_T-IGX-100-A.md` (committed on `sdd/sdd-wave1`).
