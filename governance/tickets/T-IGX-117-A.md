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

Approved: operator-delegate @ 2026-12-04T15:30:00+01:00
Delegation: governance/tickets/T-IGX-117-A.md@10c306ad95a1fe7221701008ee7bf9915ca9a89a
Delegate session: local_7a5add59-38e6-42ef-8449-346f73f2b372

Implementer session: local_c28a9d69-d350-41d8-b3f5-d767329eb9de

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

Operator decision (given 2026-12-04 to the orchestrator `local_23f3eef8-e67b-47de-89e1-bd03b1c6d0e7`, asked "Do you allow the CI workflow change (Regression gate on governance/tickets/**)?"; the Operator answered "Yes, change CI"). Standing instruction, labelled English rendering: "Run the full implementation to the very end; when in doubt choose the best recommended steps." In this session (local_7a5add59-38e6-42ef-8449-346f73f2b372) the Operator then confirmed, in answer to a question naming plan T-IGX-117-A, digest 054a14a3f4d116add120c14a1e4c44afd9ca1b8a1f11a5792f637e6371606c38 (ticket@10c306ad9) and delegated signing, that this decision covers the digest: "Tak, zatwierdzam digest" (labelled English rendering: "Yes, I approve the digest").

R-2 attestation supplied by the designated session (`local_7a5add59-38e6-42ef-8449-346f73f2b372`):

> I am a newly started agent session, `local_7a5add59-38e6-42ef-8449-346f73f2b372`, dedicated solely to recording the Operator's granted approval of the T-IGX-117-A plan under this commission. I continue no prior session, have had no prior role in the ticket, and have performed no implementation or audit for it. My mandate ends upon recording this decision.

## Lifecycle state

plan_approved
