# T-IGX-117-A | Run the Regression gate on pushes that touch governance/tickets/**

## Scope

Add `governance/tickets/**` to `push.paths` of `.github/workflows/unit-tests.yml` (after the `!**/*.md` exclusion), the
generalization of the T-IGX-099-A precedent. Md-only merges under `governance/tickets/` (PR 841, PR 843) currently get no
Regression gate push run, which makes File Exchange acceptance unreachable. Adds coverage, removes no gate. No test pins
`push.paths`.

## Plan digest

Plan digest: 054a14a3f4d116add120c14a1e4c44afd9ca1b8a1f11a5792f637e6371606c38

Plan: governance/tickets/plans/PLAN_T-IGX-117-A.md

## Test contract

The workflow file parses as YAML and its diff is exactly the two added lines. Proof of effect: the development push run
on the merge commit exists and is green (including `governance-fast`).

## Out of scope

Other workflow lines, jobs, `pull_request` and `workflow_dispatch` triggers, existing exclusions, tests, scripts, product
trees, File Exchange artifacts.

## Approved

## Operator signing delegation

Commission date: 2026-12-04 (Europe/Warsaw), relayed by the orchestrator session
`local_23f3eef8-e67b-47de-89e1-bd03b1c6d0e7`.

Authorization relayed by the orchestrator (not a verbatim Operator reply to a question naming this digest): the Operator
answered "Yes, change CI" on 2026-12-04 to a question naming the change, and approval signing is delegated to a separate session that does not
implement. The orchestrator is asked to put the plan digest above to the Operator and supply the verbatim decision
before the designated session records the approval.

Designated session: a fresh, independent signing session started by the orchestrator. Scope: record the granted
approval of the exact plan digest above in the `Approved` section. Expires upon recording this decision. Assurance:
`process_enforced`.

## Lifecycle state

plan_pending
