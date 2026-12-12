# Approval delegation record - T-IGX-156-A

Transcription of an Operator chat decision by the orchestrator session (IIAC Amendment 01 section 1.2). Not an
Operator-written line. No G6, IIAC or FRZ verdict is claimed. Assurance: `process_enforced`.

## 1. Commission

The Operator's words, typed in the chat of orchestrator session `local_e5198970-57e0-4c2f-899c-ffac5ece2ba5` on
2026-12-06 (Polish original quoted, English rendering in brackets):

- After PR #951 (ticket and plan of T-IGX-156-A) was merged: "951 scalony, zatwierdziłem ticket" (951 merged, I
  approved the ticket).
- No approval line was found on the ticket at `development` @ ff3abe7bf. Asked how the approval should reach the
  ticket (Operator line or delegate route), the Operator answered: "Use the delegate route".

| Field | Value |
|-------|-------|
| Ticket | `governance/tickets/T-IGX-156-A.md` |
| Approved plan | `governance/tickets/plans/PLAN_T-IGX-156-A.md`, plan digest `245224ffaee077999203c6609a704e627fe0c795a77734201886ce78c12f8a6a` (as merged in PR #951, `ff3abe7bf`) |
| Delegated act | writing the strict `operator-delegate` approval block on the ticket and setting its lifecycle state to `plan_approved` |
| Designated session | a new session started by the orchestrator after this record is merged, dedicated solely to this act; it names itself in the `Delegate session:` line |
| Implementer session | `local_e5198970-57e0-4c2f-899c-ffac5ece2ba5` (implementation through its `igx-implementer` subagent, role `may_commit`) |
| R-2 / R-3 statement | the designated session is new, not a continuation, and neither the implementer nor a reviewer of the ticket |
| Expires | when the approval block is merged into `development`, or if the plan digest changes |

## 2. Scope

Authorized: T-IGX-156-A

This record authorizes only T-IGX-156-A, only within the write set of the approved plan digest above. Any change to
the plan text voids it. It grants no authority over other tickets, GitHub settings or rulesets. The write set
includes `.github/workflows/unit-tests.yml` (protected path `.github/`), so the implementation PR is merged by the
Operator (merge commit).
