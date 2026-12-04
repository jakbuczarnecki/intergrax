# T-IGX-123-B | Keep a completed Regression gate run for every development push; document the P and E rules

## Scope

`.github/workflows/unit-tests.yml` concurrency group: push runs get a per-commit group so a newer queued run no longer
cancels an older pending one. `coordination/README.md`: document the new P and E rules of T-IGX-123-A.

## Plan digest

Plan digest: a92e2985a91f514174f082139c4bae745c9af34a6c9636e82506e4cb3a02f1a4

Plan: governance/tickets/plans/PLAN_T-IGX-123-B.md

## Test contract

The workflow parses as YAML; `pull_request` and `workflow_dispatch` group and cancel behaviour are unchanged; the diff
is exactly the group expression line plus the README text. Proof of effect: two quick successive merges to development
each get a completed push run.

## Out of scope

Jobs, triggers, `cancel-in-progress` expression, other workflows, scripts, tests, product trees.

## Approved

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

## Lifecycle state

plan_pending
