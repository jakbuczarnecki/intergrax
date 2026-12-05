# T-IGX-147-A - Independent audit of PR #925

- Auditor session: a new session started by orchestrator `local_23f3eef8-e67b-47de-89e1-bd03b1c6d0e7`
  for this audit only. It did not plan, implement or sign T-IGX-147-A.
- Audited head: `72491f983e1750db4b21c754a4721b331aba3bf0` (branch `claude/orch-handoff-fix-21ec1f`), read in a
  detached worktree; the PR branch was not edited.
- Date: 2026-12-05.

## Current verdict (re-audit at `13972905f`)

**PASS with non-blocking findings.** F-1 and F-2 are fixed, and F-3 is resolved by design. The re-audit section at
the end has the details and the residual risk R-1.

## Verdict of the first audit (head `72491f983`)

**FAIL.** The guard blocks ordinary sessions started by an orchestrator (workers, signers, auditors), which would
stall parallel work. The PR also breaks the `sync_agent_env.py --check` L0 size gate.

## Checks

| # | Check | Result |
|---|-------|--------|
| 0 | Plan digest unchanged | PASS: `plan_digest.py` gives `5816f2b50562d17981d5ba580ae1cbbe78ed5ced18cc8bad43b64ffd58808b33`; `verify_plan_approval.py`: OK |
| 0 | Write set matches plan | PASS: the 15 changed files equal the plan write set |
| 1 | No false positive on ordinary `start_session` / Agent | **FAIL** (F-1) |
| 2 | Successor cannot be a fork or linked sub-session | PARTIAL (F-3, F-4) |
| 3 | Thresholds consistent with the diagnosis | PASS (note N-1) |
| 4 | Adapters in sync with `agent-env/` | **FAIL** (F-2) |
| 5 | No weakening of other hooks or permissions | PASS: `.claude/settings.json` only adds one PreToolUse group; `igx_context_budget.py` changes only the 90% text |
| 6 | English only, no AI attribution, `Ref:` trailers | PASS: both commits carry `Ref: governance/tickets/T-IGX-147-A.md`, no tool attribution |
| T | Tests | 36 passed (`test_igx_orch_handoff_guard.py`, `test_igx_context_budget.py`, `test_team_token_settings.py`); ruff check and format clean |

## Findings

### F-1 (blocking) - successor detection matches ordinary sessions

`scripts/hooks/igx_orch_handoff_guard.py:32` (`_SUCCESSOR`) and `:47` (`is_successor_orchestrator`). The pattern
matches any title or prompt where "orchestrator" is followed within 80 characters by "continue", "handoff" or
"successor", any "you are the ... orchestrator" within 80 characters, and "new/fresh ... orchestrator". Every such
call without a handoff file is denied (`:150`).

Probe with `guard.handle` on `start_session`, `context: "fresh"`:

| Call | Result |
|------|--------|
| The brief that started this audit session ("... roadmap orchestrator sessions. They handed off to successor orchestrators ...") | deny |
| Worker: "... report DONE to the orchestrator; continue with the tests afterwards." | deny |
| Worker: "You were started by the roadmap orchestrator. Continue the work in ..." | deny |
| Signer: "You are the delegate signer. The orchestrator session ... relayed the Operator approval" | deny |
| "Fix orchestrator handoff bug" (title) | deny |
| "New orchestrator API" (title) | deny |
| "Fix flaky test" | not touched |

Orchestrator briefs to workers, signers and auditors routinely mention the orchestrator, so the false-positive rate
in practice is high. `test_ordinary_sessions_are_not_touched`
(`tests/unit/governance/test_igx_orch_handoff_guard.py:100`) only covers a brief that never says "orchestrator".
The Agent tool is not matched, so subagents are not affected.

Recommendation: detect a successor from an explicit marker instead of free text. For example, the handoff file path
`.tmp/session/handoff/*.md` in the prompt, or a fixed title prefix such as `Orchestrator successor:` that the rule
requires. Add negative tests with the worker, signer and auditor briefs above.

### F-2 (blocking) - L0 size gate exceeded

`uv run python scripts/governance/sync_agent_env.py --check` at the PR head:
`L0 (CLAUDE.md + AGENTS.md + always-on rules) is 8649 bytes, max 8192`. On `development` the same check is OK
(8187 bytes). The new core section (`agent-env/rules/intergrax-core.md:43-46`, +427 bytes) and the longer
`CLAUDE.md` list push L0 over the limit. `igx_gov` runs this check (`scripts/governance/igx_gov/doctor.py`).
Recommendation: shrink the core section to one pointer line, or trim other always-on text.

### F-3 (major) - detection is easy to bypass

A successor brief that does not use the word "orchestrator" in the matched forms bypasses the guard. Examples:
"ARCH-FREEZE lead 5 / Take over the ARCH-FREEZE roadmap from the previous lead session", or the word
"orchestrator" placed more than 80 characters from "continue" or "handoff". A `start_session` that passes only
`proposal_id` has no prompt to inspect. A marker-based design (F-1) also fixes this when the rule makes the marker
mandatory.

### F-4 (minor) - the linked successor is only reminded, not prevented

An allowed start still creates a linked session; `detach_session` is a reminder in `additionalContext` (`:165`),
not enforced. This matches the plan (route A plus route B escalation), so it is not a plan deviation. The counted
limits (`Compactions`, `Post-compaction-context`, `Session-calls`, progress) are self-reported in the handoff file;
only the current context is measured, and a missing transcript skips that check (`:158`).

### N-1 (note) - thresholds

150k current context, two compactions, 120k after compaction, 150 calls and 3 results are consistent with the
diagnosis: fresh sessions start at 71-86k, auto-compaction fires at 161-168k, and 8 successors ran 7-39 calls with
0 PRs. The core bullet (`intergrax-core.md:45`) omits the 120k post-compaction condition; the rule and the guard
carry it.

### N-2 (note) - stale PR text and lifecycle

The PR body still says "approval pending (Operator)", but the ticket records the delegated approval. The ticket
lifecycle is `plan_approved`, not `quality_gate`.

## Recommendation

Do not merge #925. The implementer fixes F-1 and F-2, ideally F-3 as well, in a follow-up commit on the same branch
within the approved write set. F-1 and F-3 are a detection-design change; the step 3 wording "for a
successor-orchestrator start" allows it without re-planning. Then a new independent re-audit.

## Re-audit at `13972905f3864928dc55e9c551f2802c57103124`

The same auditor session re-audited the head after commits `8371ff649`, `a60d47e96` and `13972905f`. It read the
head in a detached worktree and did not edit the PR branch.

### Checks

| Check | Result |
|-------|--------|
| Plan digest | PASS: the plan file is unchanged since `72491f983`; `plan_digest.py` gives `5816f2b50562d17981d5ba580ae1cbbe78ed5ced18cc8bad43b64ffd58808b33`; `verify_plan_approval.py`: OK |
| Write set | PASS: 16 files, the plan write set plus `tests/unit/governance/test_claude_surface_unchanged.py`. That file is covered by the Operator scope extension recorded in the ticket (`## Operator scope extension`), and only the two pins changed |
| `.claude/settings.json` vs `origin/development` | PASS: the only change is the added PreToolUse group for `start_session` and `hand_off_to_session`; the new pin `372de51a` equals this blob |
| F-1 false positives | FIXED: the six briefs that were denied before (this audit's brief, two worker briefs, signer, "Fix orchestrator handoff bug", "New orchestrator API") now produce no hook output. Negative tests were added (`test_worker_signer_and_auditor_briefs_are_not_touched`) |
| F-2 L0 gate | FIXED: `sync_agent_env.py --check` OK (146 adapters + CLAUDE.md block) |
| F-3 bypass | RESOLVED BY DESIGN: detection is an explicit marker (title prefix `Orchestrator successor:` or a `.tmp/session/handoff/*.md` path). The rule makes the marker mandatory, and a marked call without the title, without a valid file, as a fork, or through `hand_off_to_session` is denied (probed) |
| N-1 | FIXED in substance: the core bullet now only points to the rule, which carries all limits |
| Tests | 47 passed: `test_igx_orch_handoff_guard.py`, `test_igx_context_budget.py`, `test_team_token_settings.py`, `test_claude_surface_unchanged.py` |
| Ruff | check and format clean |
| English, attribution, trailers | PASS: all 5 commits carry `Ref: governance/tickets/T-IGX-147-A.md`, with no tool attribution |

### Findings (non-blocking)

- **R-1 (residual risk, accepted by design).** A successor started without the marker is not inspected. Probed:
  `start_session` with `context: "fork"` and an unmarked "You are the ARCH-FREEZE orchestrator, continue the roadmap"
  brief, the same with `context: "fresh"`, and an unmarked `hand_off_to_session` all pass with no output. The hook
  therefore cannot stop an agent that ignores the rule. It enforces the compliant path: a marked successor is always
  fresh, top-level-intended, past the limits and backed by a valid handoff file. Free-text detection was the cause of
  F-1, so this trade-off is reasonable. The rule makes an unmarked successor illegitimate ("must not take over the
  roadmap"), but the rule is `loading: explicit`, and the core pointer no longer states the prohibitions itself.
  Optional hardening for a later ticket: one always-on sentence saying that a session without the marker never takes
  over a roadmap.
- **R-2 (minor).** To fit the L0 budget, `agent-env/rules/intergrax-core.md` also lost text outside the new section.
  The description was shortened, and the `scripts/cursor/igx_worktree_layout.py` pointer and the "10-slot semaphore"
  detail were dropped. No obligation was removed; plan step 2 only names the new section.
- **R-3 (nit).** The new pins in `test_claude_surface_unchanged.py` have no `T-IGX-147-A (intentional)` comment,
  unlike the earlier pin changes.
- **R-4 (nit).** The ticket lifecycle is still `plan_approved`. The PR body no longer says "approval pending".
- The detach of a successor is still a reminder only (F-4), as planned.

### Recommendation

PR #925 may proceed to the Operator merge after its CI is green. R-1 is worth a follow-up hardening of the core
pointer. R-2 to R-4 need no rework before the merge.
