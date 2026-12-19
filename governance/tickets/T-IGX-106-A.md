# T-IGX-106-A | EC-0010 acceptance of the EC-0007 R04 repair on a development candidate fixed after the ticket merge

## Scope

File Exchange only. Fix a development candidate after this ticket and plan are merged (development tip with a green
push CI run, R04 production file and R6 test unchanged from `2fecb00`), verify the EC-0007 R04 behavior on it by a fresh
independent W4.3 replay of R01-R05 and CP01-CP04, and publish the EC-0010 SPEC and REPORT touching only `coordination/`,
so that `file_exchange_accept` can evaluate the REPORT without `PRODUCT_CHANGED_BETWEEN_CANDIDATE_AND_REPORT`
(the EC-0009 OPEN cause). REPORT_ONLY; baseline equals candidate. No product path. EC-0007 is not re-implemented.

## Plan digest

Plan digest: fe159d96cb645302dadec1787128ca41b3871dcc8ef0c5f93ffd60f1755dc78f

Plan: governance/tickets/plans/PLAN_T-IGX-106-A.md

## Test contract

Witness node IDs listed in the EC-0010 SPEC, run one `uv run --no-sync pytest` process at a time (genuine exit codes
via a `pytest.main` wrapper), then the success gates of the plan. No assertion is removed or relaxed.

## Out of scope

Product trees, tests, CI, hooks, `scripts/`, EVOL-X records, the EC-0007, EC-0008 and EC-0009 SPEC and REPORT, the
roadmap acceptance register, GitHub settings.

## Approved

Approved: operator-delegate @ 2026-12-04T11:55:00+01:00
Delegation: governance/tickets/T-IGX-106-A.md@06c53030a215dfcf59aa6bf2d4e6eea17d6ed72b
Delegate session: local_ed0c439a-a5ec-4be4-af52-fb0e56b293de

Implementer session: local_c28a9d69-d350-41d8-b3f5-d767329eb9de

## Operator signing delegation

Commission date: 2026-12-04 (Europe/Warsaw), relayed by the orchestrator session
`local_23f3eef8-e67b-47de-89e1-bd03b1c6d0e7`.

Authorization relayed by the orchestrator (not a verbatim Operator reply to a question naming this digest): push,
pull request and merge of this batch are authorized, the Operator chose "EC-0010 (jeszcze cykl)" on 2026-12-04, and
approval signing is delegated to a separate session that does not implement. The orchestrator is asked to put the plan
digest above to the Operator and supply the verbatim decision before the designated session records the approval.

Designated session: a fresh, independent signing session started by the orchestrator. Scope: record the granted
approval of the exact plan digest above in the `Approved` section. Expires upon recording this decision. Assurance:
`process_enforced`.

Operator decision (verbatim Polish, 2026-12-04, given to the orchestrator `local_23f3eef8-e67b-47de-89e1-bd03b1c6d0e7` in answer to the question "Do you approve plan T-IGX-106-A (EC-0010) with digest fe159d96...dc78f (ticket@06c53030a), with signing delegated to a separate session?"):

> Zatwierdzam ten digest

Labelled English rendering:

> I approve this digest.

R-2 attestation supplied by the designated session (`local_ed0c439a-a5ec-4be4-af52-fb0e56b293de`):

> I am a newly started agent session, `local_ed0c439a-a5ec-4be4-af52-fb0e56b293de`, dedicated solely to recording the Operator's granted approval of the T-IGX-106-A plan under this commission. I continue no prior session, have had no prior role in the ticket, and have performed no implementation or audit for it. My mandate ends upon recording this decision.

## Lifecycle state

plan_approved
