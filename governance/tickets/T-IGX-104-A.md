# T-IGX-104-A | EC-0009 independent verification and acceptance of a green development candidate carrying the EC-0007 R04 repair

## Scope

File Exchange only. Accept the development candidate `6ccbef3afd911194a70c7c769299a6759b9dd867` (tree
`60a76fb7812a7cd7b9cbfa5697d02971ed4fe05e`), which contains the EC-0007 R04 repair (`2fecb00`) and the T-IGX-101-A
EVOL-X repairs and has a green push CI run, by a fresh independent W4.3 verifier replay of R01-R05 and CP01-CP04,
published as the EC-0009 SPEC and REPORT. REPORT_ONLY; baseline equals candidate. The REPORT also corrects the CI facts
of EC-0008. No product path. EC-0007 is not re-implemented.

## Plan digest

Plan digest: 015e06673750c0a6734f79a2e72220801c26d374a9cea0f045103baf57d9802b

Plan: governance/tickets/plans/PLAN_T-IGX-104-A.md

## Test contract

Witness node IDs listed in the EC-0009 SPEC, run one `uv run --no-sync pytest` process at a time (genuine exit codes
via a `pytest.main` wrapper), then the success gates of the plan. No assertion is removed or relaxed.

## Out of scope

Product trees, tests, CI, hooks, `scripts/`, EVOL-X records, the EC-0007 and EC-0008 SPEC and REPORT, the roadmap
acceptance register, GitHub settings.

## Approved

Approved: operator-delegate @ 2026-12-04T08:10:00+01:00
Delegation: governance/tickets/T-IGX-104-A.md@338ab97acfbf213e7bee90ab83810af310d4ecb0
Delegate session: local_75cd90d7-22ec-4314-b9a5-a9f53d822615

Implementer session: local_c28a9d69-d350-41d8-b3f5-d767329eb9de

## Operator signing delegation

Commission date: 2026-12-04 (Europe/Warsaw), relayed by the orchestrator session
`local_23f3eef8-e67b-47de-89e1-bd03b1c6d0e7`.

Authorization relayed by the orchestrator (not a verbatim Operator reply to a question naming this digest): push,
pull request and merge of this batch are authorized, the Operator chose "Nowy kandydat z dev" (new candidate from
development) on 2026-12-04, and approval signing is delegated to a separate session that does not implement. The
orchestrator is asked to confirm or supply the verbatim Operator decision for the plan digest above before the
designated session records the approval.

Designated session: a fresh, independent signing session started by the orchestrator. Scope: record the granted
approval of the exact plan digest above in the `Approved` section. Expires upon recording this decision. Assurance:
`process_enforced`.

Operator decision (verbatim Polish, 2026-12-04, given to the orchestrator `local_23f3eef8-e67b-47de-89e1-bd03b1c6d0e7` in answer to the question "Do you approve plan T-IGX-104-A (EC-0009, candidate 6ccbef3af, green run 47288394580) with digest 015e0667...802b, with signing delegated to a separate session?"):

> Zatwierdzam ten digest

Labelled English rendering:

> I approve this digest.

R-2 attestation supplied by the designated session (`local_75cd90d7-22ec-4314-b9a5-a9f53d822615`):

> I am a newly started agent session, `local_75cd90d7-22ec-4314-b9a5-a9f53d822615`, dedicated solely to recording the Operator's granted approval of the T-IGX-104-A plan under this commission. I continue no prior session, have had no prior role in the ticket, and have performed no implementation or audit for it. My mandate ends upon recording this decision.

## Lifecycle state

plan_approved
