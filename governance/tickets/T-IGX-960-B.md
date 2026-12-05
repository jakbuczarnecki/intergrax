# T-IGX-960-B | Keep a completed Regression gate run for every development push; document the P and E rules

## Scope

`.github/workflows/unit-tests.yml` concurrency group: push runs get a per-commit group so a newer queued run no longer
cancels an older pending one. `coordination/README.md`: document the new P and E rules of T-IGX-960-A.

## Plan digest

Plan digest: 8bc7d45825e9e805e0c6d4dd698826ce1081acf353ab012bb17ff6cfb2ff50f2

Plan: governance/tickets/plans/PLAN_T-IGX-960-B.md

## Test contract

The workflow parses as YAML; `pull_request` and `workflow_dispatch` group and cancel behaviour are unchanged; the diff
is exactly the group expression line plus the README text. Proof of effect: two quick successive merges to development
each get a completed push run.

## Out of scope

Jobs, triggers, `cancel-in-progress` expression, other workflows, scripts, tests, product trees.

## Approved

Approved: operator-delegate @ 2026-12-05T06:40:00+01:00
Delegation: governance/tickets/T-IGX-960-B.md@05bcd476413a3c840e3444ae0f38ac73d07cb539
Delegate session: local_c9ffe1a9-f356-499f-8afe-3e2b0f3e064d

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

Operator decision (given 2026-12-05 to the orchestrator `local_23f3eef8-e67b-47de-89e1-bd03b1c6d0e7`, asked "Another renumbering (collision with a foreign T-IGX-140-A). Code and tests are byte-identical to the audited version (verified). Do you approve T-IGX-960-A (digest e0731b9a5c1c6b74c85017acddf6dcc42ad7f2211455660daa23bed0da241ad2) and T-IGX-960-B (digest 8bc7d45825e9e805e0c6d4dd698826ce1081acf353ab012bb17ff6cfb2ff50f2), delegate signing to a separate session and allow it to commit and push the record to sdd/t-igx-960?"; the Operator answered "Tak, zatwierdzam" (labelled English rendering: "Yes, I approve"). The designated session recomputed the plan digest of T-IGX-960-B (8bc7d45825e9e805e0c6d4dd698826ce1081acf353ab012bb17ff6cfb2ff50f2) at ticket@05bcd4764 and it matches the approved digest.

R-2 attestation supplied by the designated session (`local_c9ffe1a9-f356-499f-8afe-3e2b0f3e064d`):

> I am a newly started agent session, `local_c9ffe1a9-f356-499f-8afe-3e2b0f3e064d`, dedicated solely to recording the Operator's granted approval of the T-IGX-960-B plan under this commission. I continue no prior session, have had no prior role in the ticket, and have performed no implementation or audit for it. My mandate ends upon recording this decision.

## Lifecycle state

plan_approved
