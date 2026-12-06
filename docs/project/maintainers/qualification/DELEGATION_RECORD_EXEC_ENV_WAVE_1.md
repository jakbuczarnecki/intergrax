# Approval delegation record - EXEC-ENV decision wave 1

Transcription of an Operator chat decision by the orchestrator session (IIAC Amendment 01 section 1.2). Not an
Operator-written line. No G6, IIAC or FRZ verdict is claimed. Assurance: `process_enforced`.

## 1. Commission

The Operator's words, typed in the chat of orchestrator session `local_e5198970-57e0-4c2f-899c-ffac5ece2ba5` on
2026-12-06 (Polish original quoted, English rendering in brackets), in answer to the EXEC-ENV decision wave 1
package (decisions D-1..D-10, copied into `governance/tickets/plans/PLAN_T-IGX-170-A.md`):

- "Zatwierdzam rekomendacje" (I approve the recommendations).

This approves the recommended option A of each decision D-1..D-10. For D-2 it records the Operator's judgement that
the exact-SHA evidence list is not CI weakening. Under D-1 A this record is the wave record; under D-3 A it carries
addendum A7 for F04 (T-IGX-115-A).

| Field | Value |
|-------|-------|
| Tickets | the tickets listed under `## Authorized tickets`, each at its listed plan digest |
| Delegated act | writing the strict `operator-delegate` approval block on each listed ticket and setting its lifecycle state to `plan_approved`, at the listed plan digest |
| Designated session | one new session started by the orchestrator after this record is merged, dedicated solely to these approvals; it names itself in the delegate session line of each block |
| Implementer sessions | T-IGX-170-A, T-IGX-171-A, T-IGX-172-A: `local_e5198970-57e0-4c2f-899c-ffac5ece2ba5` (implementation through its `igx-implementer` subagent, role `may_commit`); T-IGX-169-A: `local_296b9c25-ed52-4c84-8582-a59bf58b6e5a` (the delegate writes its approval on the PR #955 branch); T-IGX-115-A: named when ARCH-FREEZE resumes (D-8) |
| R-2 / R-3 statement | the designated session is new, not a continuation, and neither the implementer nor a reviewer of any listed ticket |
| Expires | per ticket: when its approval block is merged into `development`, or if its plan digest changes |

## Authorized tickets

| Ticket | Plan digest | Scope |
|---|---|---|
| T-IGX-170-A | 545b3c0d231b3140d0c6e9542b1810675422fa7b01f42fd1055c87496b32ce6b | Wave 1 closure records: D-4, D-5, D-7, D-8, D-9, D-10 |
| T-IGX-171-A | a5868f369c8e2df6c223b55b85279fe8af7ce4c443f9705cd47bb4c9e43aab63 | Pilot guide EXEC_ENV_WAVE_FLOW.md on the agent merge route (DoD-1) |
| T-IGX-172-A | 24561cdc252f2dc9dda21eb6dd47df87810686c29b20de442fe47cdb44f84ede | D-2 A: exact six-SHA historical Ref evidence; independent audit and Operator merge |
| T-IGX-115-A | 10ffed6c603f2aad5c31ec28e4a4f7347645f48ca6a9d8d5aeb7fbce9e6700d9 | Addendum A7 for F04: re-approval when ARCH-FREEZE resumes (D-8) |
| T-IGX-169-A | 43adfe4ccd351ebf8a8b874411552b9797baa6dd582eef81d3e0207dad615139 | Two names added to `informational_checks` in `protected_paths.yaml`, plus tests (plan `governance/tickets/plans/PLAN_T-IGX-169-A.md` on branch `claude/informational-slow-checks-8b544e`, PR #955 head 49a09f7f3) |

Authorized: T-IGX-169-A
Authorized: T-IGX-170-A
Authorized: T-IGX-171-A
Authorized: T-IGX-172-A
Authorized: T-IGX-115-A

## 2. Scope

This record authorizes only the tickets above, each only within the write set of its plan at the listed digest. Any
change to a plan text voids the authorization for that ticket. It grants no authority over other tickets, GitHub
settings or rulesets. The material F04 items (BND-CLOSURE, REQUAL-HIST-PASS, ECAP-16, ROADMAP, KR class changes) are
excluded and stay decided individually. Write sets that include protected or default-deny paths (T-IGX-169-A,
T-IGX-170-A, T-IGX-172-A) are Operator-merged; T-IGX-172-A also needs an independent audit by a separate session first.
