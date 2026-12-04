# PLAN T-IGX-116-A - re-pin .claude/settings.json in the Claude surface pin test after the token economy rollout

Base: `development` @ 61f11e127. Branch: `sdd/repin-claude-surface` (worktree `_wt/intergrax/ec-0010`).

## Goal

PR 835 (`0b9c78236`, "Roll out token economy to the team settings and measure all Claude roots") intentionally changed
`.claude/settings.json` (git blob `77cac1626ad88f85095a91e5a8abab19f5292641` -> `8334806867ffc2aa38a50715b457b240fdd44a0e`)
without updating the pin, so `tests/unit/governance/test_claude_surface_unchanged.py::test_claude_autonomy_surface_matches_pinned_git_hashes`
fails and the Regression gate `governance-fast` is red on the development push run 47324919549 (and on PR 836). The
test header prescribes the procedure: replace the pin in the same PR and name the change in the ticket. This batch does
exactly that and nothing else. It unblocks a green development tip for the EC-0010 candidate.

## Operator decision

- OD-REPIN-1: "Implementer, new ticket" (Operator, 2026-12-04, relayed by the orchestrator): implement the re-pin under
  a new ticket; signing is delegated to a separate session.

## Write set

- `tests/unit/governance/test_claude_surface_unchanged.py` (the `.claude/settings.json` pin value and one comment line)
- `governance/tickets/T-IGX-116-A.md`
- `governance/tickets/plans/PLAN_T-IGX-116-A.md`

Out of scope: `.claude/` content, every other pin, the test logic and assertions (not weakened), CI, hooks, `scripts/`,
product trees, File Exchange artifacts.

## Steps

| # | Session | Action | Tests |
|---|---|---|---|
| 1 | Implementer | Replace the `.claude/settings.json` pin with the blob at HEAD; comment names the change. | the single node ID |
| 2 | Delegate (fresh) | Record the approved plan digest (strict delegate grammar). | `verify_ticket_approvals` |
| 3 | Implementer | Pull request, CI, merge with `--match-head-commit`. | `gh pr checks` |

## Success gates

1. `git rev-parse HEAD:.claude/settings.json` equals the new pin; no other pin changed.
2. `test_claude_autonomy_surface_matches_pinned_git_hashes` passes locally (one node, genuine exit code).
3. `governance-fast` is green on the PR and on the development push run after the merge.
4. The net diff contains only the write set above.

## Stop conditions

- Another pin or another test fails: ESCALATION; no assertion is relaxed.
- `.claude/settings.json` would need a content change: out of scope; ESCALATION.
