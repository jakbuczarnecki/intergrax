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

Approved: operator-delegate @ 2026-12-04T15:00:00+01:00
Delegation: governance/tickets/T-IGX-116-A.md@602afff83e645d12aa4482cfea2464636d0f7a17
Delegate session: local_d48982c4-35f9-4715-baf2-b2737d588e07

Implementer session: local_c28a9d69-d350-41d8-b3f5-d767329eb9de

Note: this approval was recorded after PR 840 merged unsigned on 2026-12-04T13:38:56Z; the Operator chose after-the-fact signing via a separate PR.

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

Operator decision (verbatim Polish, 2026-12-04, given to the orchestrator `local_23f3eef8-e67b-47de-89e1-bd03b1c6d0e7` in answer to the question "Zatwierdzasz digest planu T-IGX-116-A: d965bb0d40c001b8604baaa88d3964afe69b8ed2543e49f91d6a13964448e4a7?"):

> Zatwierdzam ten digest

Labelled English rendering:

> I approve this digest.

After-the-fact signing: the Operator's literal choice in the orchestrator chat was "Podpis po fakcie (PR)" (labelled English rendering: "after-the-fact signing (PR)"), after being told that PR 840 merged at 2026-12-04T13:38 UTC before the approval was recorded.

Designated session `local_d48982c4-35f9-4715-baf2-b2737d588e07` records this decision; it implemented nothing in this ticket.

## Lifecycle state

plan_approved
