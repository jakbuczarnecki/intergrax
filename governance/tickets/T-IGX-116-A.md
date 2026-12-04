# T-IGX-116-A | Re-pin .claude/settings.json in the Claude surface pin test after the token economy rollout

## Scope

Replace one pin value in `tests/unit/governance/test_claude_surface_unchanged.py` (`.claude/settings.json`: blob
`77cac1626ad88f85095a91e5a8abab19f5292641` -> `8334806867ffc2aa38a50715b457b240fdd44a0e`), the intentional result of PR 835
(`0b9c78236`, token economy rollout). Restores a green development tip for the EC-0010 candidate. No `.claude/` change,
no assertion change.

## Plan digest

Plan digest: d965bb0d40c001b8604baaa88d3964afe69b8ed2543e49f91d6a13964448e4a7

Plan: governance/tickets/plans/PLAN_T-IGX-116-A.md

## Test contract

`tests/unit/governance/test_claude_surface_unchanged.py::test_claude_autonomy_surface_matches_pinned_git_hashes`, one
`uv run --no-sync pytest` process (genuine exit code via a `pytest.main` wrapper). No assertion is removed or relaxed.

## Out of scope

`.claude/` content, other pins, test logic, CI, hooks, `scripts/`, product trees, File Exchange artifacts.

## Approved

## Operator signing delegation

Commission date: 2026-12-04 (Europe/Warsaw), relayed by the orchestrator session
`local_23f3eef8-e67b-47de-89e1-bd03b1c6d0e7`.

Authorization relayed by the orchestrator (not a verbatim Operator reply to a question naming this digest): the Operator
chose "Implementer, new ticket" on 2026-12-04, and approval signing is delegated to a separate session that does not
implement. The orchestrator is asked to put the plan digest above to the Operator and supply the verbatim decision
before the designated session records the approval.

Designated session: a fresh, independent signing session started by the orchestrator. Scope: record the granted
approval of the exact plan digest above in the `Approved` section. Expires upon recording this decision. Assurance:
`process_enforced`.

## Lifecycle state

plan_pending
