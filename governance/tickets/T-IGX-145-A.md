# T-IGX-145-A | Guarded agent merge of own PRs into development

## Scope

Let Intergrax agents (orchestrator / delivery-closure, never the implementer) squash-merge PRs into `development`
through one repo-side guard, `igx_gov merge`, that checks all of: approved ticket with digest and delegate signature,
exact head SHA equal to the pushed SHA, all required checks green on that SHA, independent review PASS from another
session, not a draft, no conflicts, squash only with the `Ref:` trailer, and no protected security surface touched.
PRs touching protected surfaces (`.claude/settings*.json`, hooks, `agent-env/rules`, `governance/agent-control-plane`,
trust pins, CI workflows, the guard itself) stay Operator-merged.

This changes a security control: Operator approval, a delegate signature from a separate session and an independent
audit are required before merge. The implementing session does not certify its own work. This ticket's own PR touches
protected surfaces and is therefore Operator-merged.

Origin: orchestrator session `local_23f3eef8-e67b-47de-89e1-bd03b1c6d0e7` commissioned this on Operator request
2026-12-05 (more agent autonomy: agents may also merge PRs into `development`).

Numbering: T-IGX-144-A is taken on `development` and also used by open PR 915 (a second collision to resolve there);
T-IGX-145-A was free on `origin/development`, in all open PRs and in all remote branches on 2026-12-05.

Write set: see the plan (`## Write set`). Until approval: this ticket and its plan only.

## Plan digest

Plan digest: e5c41bad6f66821c248d73db072ed15751753dd602fe1f785e8539cf9e5f46c1
Plan: governance/tickets/plans/PLAN_T-IGX-145-A.md

## Operator decisions needed

- **D-1** Approve the merge conditions C1-C8 and the guarded route (`igx_gov merge`, `gh pr merge` stays denied
  outside it). Supersedes OD-AF-21a ("the Operator merges READY PRs by hand; sessions never mark a PR ready").
- **D-2** Squash only for agent merges (today PRs land as merge commits).
- **D-3** Apply the GitHub ruleset changes in the plan by hand (require PR, squash only, required checks, up to date,
  no bypass). Consequence: no more direct fast-forward pushes to `development`.
- **D-4** File Exchange SPEC/REPORT PRs (coordination-only): agent-mergeable under C2/C3/C6/C7 plus the File Exchange
  workflow (recommended), or Operator-merged as today.
- **D-5** Product paths (`intergrax/`, `agents/`, `applications/`): agent-mergeable under C1-C8 (recommended), or
  Operator-merged until a later ticket.

## Test contract

- `uv run pytest tests/unit/governance/test_agent_merge_guard.py tests/unit/governance/test_claude_surface_unchanged.py -q`.
- `uv run python -m scripts.governance.igx_gov ticket`.

## Out of scope

GitHub settings (Operator applies them), the Cursor `integrator` role and OD-AF-INT A, `intergrax/`, `agents/`,
`applications/`, enabling GitHub auto-merge, merge into any branch other than `development`, File Exchange acceptance
verdicts.

## Approved

_Pending Operator approval of the plan digest above and a delegate signature recorded by a separate signing session.
No implementation before an `Approved:` line exists._

Plan author: a planning side session started by orchestrator `local_23f3eef8-e67b-47de-89e1-bd03b1c6d0e7`. The
implementation session, the signing delegate and the independent auditor must be three distinct sessions; none of
them certifies its own work.

## Lifecycle state

plan_pending
