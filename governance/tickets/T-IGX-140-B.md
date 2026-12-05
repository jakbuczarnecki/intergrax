# T-IGX-140-B | Keep a completed Regression gate run for every development push; document the P and E rules

## Scope

`.github/workflows/unit-tests.yml` concurrency group: push runs get a per-commit group so a newer queued run no longer
cancels an older pending one. `coordination/README.md`: document the new P and E rules of T-IGX-140-A.

## Plan digest

Plan digest: ec99d80c1944df13ff48323c4dfe4c9fdf9176d2def7aeaf4e5ed7e5d4c3e41b

Plan: governance/tickets/plans/PLAN_T-IGX-140-B.md

## Test contract

The workflow parses as YAML; `pull_request` and `workflow_dispatch` group and cancel behaviour are unchanged; the diff
is exactly the group expression line plus the README text. Proof of effect: two quick successive merges to development
each get a completed push run.

## Out of scope

Jobs, triggers, `cancel-in-progress` expression, other workflows, scripts, tests, product trees.

## Approved

Approved: operator-delegate @ 2026-12-05T06:30:28+01:00
Delegation: governance/tickets/T-IGX-140-B.md@5f2bb2e91efd9f8e4c5f41c3dfe63d40cef5a372
Delegate session: local_1bfbb0d9-83ba-4aa4-aa96-f6b339d3dc86

Implementer session: local_c28a9d69-d350-41d8-b3f5-d767329eb9de

## Operator signing delegation

Commission date: 2026-12-04 (Europe/Warsaw), relayed by the orchestrator session
`local_23f3eef8-e67b-47de-89e1-bd03b1c6d0e7`.

Authorization relayed by the orchestrator (not a verbatim Operator reply to a question naming this digest): the Operator
instructed, on 2026-12-04, "Commission implementation of all recommendations so that the last autonomy blockers are
removed" (labelled English rendering), and approval signing is delegated to a separate session that does not
implement. The orchestrator is asked to put the plan digest above to the Operator and supply the verbatim decision
before the designated session records the approval.

Designated session: a fresh, independent signing session started by the orchestrator. Scope: record the granted
approval of the exact plan digest above in the `Approved` section. Expires upon recording this decision. Assurance:
`process_enforced`.

Operator decision (given 2026-12-05 to the orchestrator `local_23f3eef8-e67b-47de-89e1-bd03b1c6d0e7`, after the third independent audit returned PASS_WITH_NOTES, asked "Do you approve plans T-IGX-140-A (digest ebf0a8f15839c69c19ba549a61f5a50ed50afeb73c21c454bad26409e1e1c5eb) and T-IGX-140-B (digest ec99d80c1944df13ff48323c4dfe4c9fdf9176d2def7aeaf4e5ed7e5d4c3e41b), delegate signing to a separate session, and allow it to commit and push the approval record to sdd/t-igx-140?"): "Tak, zatwierdzam" (labelled English rendering: "Yes, I approve"). The designated session recomputed the plan digest ec99d80c1944df13ff48323c4dfe4c9fdf9176d2def7aeaf4e5ed7e5d4c3e41b of governance/tickets/plans/PLAN_T-IGX-140-B.md at ticket@5f2bb2e91 and it matches the approved digest.

R-2 attestation supplied by the designated session (`local_1bfbb0d9-83ba-4aa4-aa96-f6b339d3dc86`):

> I am a newly started agent session, `local_1bfbb0d9-83ba-4aa4-aa96-f6b339d3dc86`, dedicated solely to recording the Operator's granted approval of the T-IGX-140-A and T-IGX-140-B plans under this commission. I continue no prior session, have had no prior role in either ticket, and have performed no implementation or audit for them. My mandate ends upon recording this decision.

## Lifecycle state

plan_approved
