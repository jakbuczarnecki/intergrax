# Approval delegation record - EXEC-ENV decision wave 1, addendum A1 (T-IGX-170-A re-approval)

Transcription of an Operator chat decision by the orchestrator session (IIAC Amendment 01 section 1.2). Not an
Operator-written line. No G6, IIAC or FRZ verdict is claimed. Assurance: `process_enforced`.

## 1. Commission

On 2026-12-06, in orchestrator session `local_e5198970-57e0-4c2f-899c-ffac5ece2ba5`, the orchestrator reported that
the D-9 `role_registry.yaml` edit of T-IGX-170-A changes the `governance/agent-control-plane` tree hash pinned in
`tests/unit/governance/test_claude_surface_unchanged.py`, a file outside the T-IGX-170-A write set. It offered
option A (add that test file to the write set, re-pin it, and re-approve the ticket through this addendum record and
a new delegate session) or option B (move D-9 to a separate ticket). The Operator's words, typed in that chat on
2026-12-06:

- "A: amend plan".

This approves option A. The plan `governance/tickets/plans/PLAN_T-IGX-170-A.md` gains one write-set bullet and one
test line for that test file; its digest changes, which voids the earlier T-IGX-170-A approval.

| Field | Value |
|-------|-------|
| Tickets | T-IGX-170-A at the plan digest listed under `## Authorized tickets` |
| Delegated act | writing the strict `operator-delegate` approval block on T-IGX-170-A and setting its lifecycle state to `plan_approved`, at the listed plan digest |
| Designated session | one new session started by the orchestrator after this record's commit, dedicated solely to this act; it names itself in the delegate session line of the block |
| Implementer session | T-IGX-170-A: `local_e5198970-57e0-4c2f-899c-ffac5ece2ba5` (implementation through its `igx-implementer` subagent, role `may_commit`) |
| R-2 / R-3 statement | the designated session is new, not a continuation, and neither the implementer nor a reviewer of the listed ticket |
| Expires | when the approval block is merged into `development`, or if the plan digest changes |
| Supersedes | the T-IGX-170-A row of `DELEGATION_RECORD_EXEC_ENV_WAVE_1.md` (plan digest 545b3c0d231b3140d0c6e9542b1810675422fa7b01f42fd1055c87496b32ce6b) |

## Authorized tickets

| Ticket | Plan digest | Scope |
|---|---|---|
| T-IGX-170-A | 3492b41d305a0efec3e4fbeb9c59c9e83894dd7d96fce200232f2c24865bef88 | Wave 1 closure records incl. D-9 sentence and test re-pin |

Authorized: T-IGX-170-A

## 2. Scope

This record authorizes only T-IGX-170-A, only within the write set of its plan at the listed digest. Any change to
the plan text voids the authorization. It grants no authority over other tickets, GitHub settings or rulesets. The
write set includes protected paths (`governance/agent-control-plane/`, `docs/*decision_register*`), so the PR is
Operator-merged.
