# Approval delegation record - EXEC-ENV decision wave 1, addendum A2 (T-IGX-170-A re-approval)

Transcription of an Operator chat decision by the orchestrator session (IIAC Amendment 01 section 1.2). Not an
Operator-written line. No G6, IIAC or FRZ verdict is claimed. Assurance: `process_enforced`.

## 1. Commission

On 2026-12-06 the review of T-IGX-170-A (PR #963) returned FAIL @ f896de6d8 by reviewer session
`local_facf9ef3-de69-4aa7-b6ef-7e195d8929c0`, finding F1: the D-9 sentence changes the sha256 of
`governance/agent-control-plane/role_registry.yaml`, but `governance/TRUSTED_POLICY_PIN.yaml` (outside the
T-IGX-170-A write set) still pins the old hash, so `verify_trusted_policy_pin` and
`tests/unit/governance/test_dcp_policy_registry.py::test_verify_trusted_policy_pin_exit_zero` fail. In orchestrator
session `local_e5198970-57e0-4c2f-899c-ffac5ece2ba5` the orchestrator asked the Operator whether the T-IGX-170-A
plan should also cover re-pinning `TRUSTED_POLICY_PIN.yaml` (option A2: add that file to the write set, record this
addendum, re-approve through a new delegate session, re-pin, then re-review). The Operator's words, typed in that
chat on 2026-12-06:

- "Yes, amend A2".

This approves option A2. The plan `governance/tickets/plans/PLAN_T-IGX-170-A.md` gains one write-set bullet for
`governance/TRUSTED_POLICY_PIN.yaml` and two test lines; its digest changes, which voids the A1 approval of
T-IGX-170-A.

| Field | Value |
|-------|-------|
| Tickets | T-IGX-170-A at the plan digest listed under `## Authorized tickets` |
| Delegated act | writing the strict `operator-delegate` approval block on T-IGX-170-A and setting its lifecycle state to `plan_approved`, at the listed plan digest |
| Designated session | one new session started by the orchestrator after this record's commit, dedicated solely to this act; it names itself in the delegate session line of the block |
| Implementer session | T-IGX-170-A: `local_e5198970-57e0-4c2f-899c-ffac5ece2ba5` (implementation through its `igx-implementer` subagent, role `may_commit`) |
| R-2 / R-3 statement | the designated session is new, not a continuation, and neither the implementer nor a reviewer of the listed ticket |
| Expires | when the approval block is merged into `development`, or if the plan digest changes |
| Supersedes | the T-IGX-170-A row of `DELEGATION_RECORD_EXEC_ENV_WAVE_1_A1.md` (plan digest 3492b41d305a0efec3e4fbeb9c59c9e83894dd7d96fce200232f2c24865bef88) |

## Authorized tickets

| Ticket | Plan digest | Scope |
|---|---|---|
| T-IGX-170-A | 13db6838ac5f3af12ea74f517d6756d01dc255c3799b88639bed99b61107e8af | Wave 1 closure records incl. D-9 sentence, test re-pin and trusted policy pin re-pin |

Authorized: T-IGX-170-A

## 2. Scope

This record authorizes only T-IGX-170-A, only within the write set of its plan at the listed digest. Any change to
the plan text voids the authorization. It grants no authority over other tickets, GitHub settings or rulesets. The
write set includes protected paths (`governance/agent-control-plane/`, `governance/TRUSTED_POLICY_PIN.yaml`,
`docs/*decision_register*`), so the PR is Operator-merged.
