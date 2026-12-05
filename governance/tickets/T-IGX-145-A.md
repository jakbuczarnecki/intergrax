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

## Accepted residuals (audit, D-4)

- File Exchange role match is honour-system: the SPEC PR `Architect session:` line and `igx_gov merge --session` are
  self-declared while agents share the Operator's GitHub token; the guard cannot bind a session id to a role or a PR
  author. A REPORT merge is tied to its receipt `executor_session` and excluded for its verifier, under the same
  self-declared `--session`. Acceptance stays a separate step, so the effect is publication, not acceptance.

## Approved

Approved: operator-delegate @ 2026-12-05T10:54:28+01:00
Delegation: governance/tickets/T-IGX-145-A.md@db45350e4e5c1a5a7f32799753e782cd90f5a454
Delegate session: local_69776bbd-74c4-42fc-b343-480ff019d33e

Implementer session: local_60a3293a-b9b6-4cff-9594-77a8f9a8e9e7

## Operator signing delegation

Commission date: 2026-12-05 (Europe/Warsaw), relayed by the orchestrator session
`local_23f3eef8-e67b-47de-89e1-bd03b1c6d0e7`.

Designated session: an independent signing session started by the orchestrator. Scope: record the granted approval of
the exact plan digest above in the `Approved` section. Expires upon recording this decision. Assurance:
`process_enforced`.

Operator decision (given 2026-12-05 to the orchestrator `local_23f3eef8-e67b-47de-89e1-bd03b1c6d0e7`, asked "Do you approve all three plans and decisions per the recommendations?", the question covering T-IGX-145-A (digest e5c41bad6f66821c248d73db072ed15751753dd602fe1f785e8539cf9e5f46c1), T-IGX-146-A (digest 3cfdfb43fc9f2ac542260d4dd1fae991c5d3828a46fb904765b6978bb6c89083) and T-IGX-147-A (digest 5816f2b50562d17981d5ba580ae1cbbe78ed5ced18cc8bad43b64ffd58808b33); the Operator answered (labelled English rendering: "Yes, I approve."). The designated session recomputed the plan digest of T-IGX-145-A (e5c41bad6f66821c248d73db072ed15751753dd602fe1f785e8539cf9e5f46c1) at ticket@db45350e4 (PR 922) and it matches the approved digest.

Decisions approved: D-1 yes (merge conditions C1-C8 and the guarded igx_gov merge route); D-2 yes (squash only); D-3 yes (the Operator applies the GitHub ruleset changes by hand); D-4 yes (File Exchange SPEC/REPORT PRs are agent-mergeable); D-5 yes (product paths are agent-mergeable under C1-C8).

R-2 attestation supplied by the designated session (`local_69776bbd-74c4-42fc-b343-480ff019d33e`):

> I am a newly started agent session, `local_69776bbd-74c4-42fc-b343-480ff019d33e`, dedicated solely to recording the Operator's granted approval of the T-IGX-145-A plan under this commission. I continue no prior session, have had no prior role in the ticket, and have performed no implementation or audit for it. My mandate ends upon recording this decision.

## Lifecycle state

plan_approved
