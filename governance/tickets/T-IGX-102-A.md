# T-IGX-102-A | EC-0008 independent verification and acceptance of the EC-0007 R04 candidate

## Scope

File Exchange only. Accept the already published EC-0007 candidate `2fecb00a6850e67aca18b6dffa3cb973505e5892`
(tree `bdefe4cf314445553bd2054b7051caa7ef3d9261`) by a fresh independent W4.3 verifier replay of R01-R05 and
CP01-CP04, published as the EC-0008 SPEC and REPORT. REPORT_ONLY; baseline equals candidate. No product path.
EC-0007 is not re-implemented.

## Plan digest

Plan digest: 1f9a82cc440659632d514911dc8d62348ce0b1a81e55e6174a8325fc10cafbd1

Plan: governance/tickets/plans/PLAN_T-IGX-102-A.md

## Test contract

Witness node IDs listed in the EC-0008 SPEC, run one `uv run --no-sync pytest` process at a time, then the success
gates of the plan. No assertion is removed or relaxed.

## Out of scope

Product trees, tests, CI, hooks, `scripts/`, EVOL-X records, the EC-0007 SPEC and REPORT, the roadmap acceptance
register, GitHub settings.

## Approved

## Operator signing delegation

Commission date: 2026-12-04 (Europe/Warsaw), relayed by the orchestrator session
`local_23f3eef8-e67b-47de-89e1-bd03b1c6d0e7` from the Operator task brief.

Authorization relayed by the orchestrator (not a verbatim Operator reply to a question naming this digest): push,
pull request and merge of this batch are authorized, and approval signing is delegated to a separate session that
does not implement. The orchestrator is asked to confirm or supply the verbatim Operator decision for the plan digest
above before the designated session records the approval.

Designated session: a fresh, independent signing session started by the orchestrator. Scope: record the granted
approval of the exact plan digest above in the `Approved` section. Expires upon recording this decision. Assurance:
`process_enforced`.

## Lifecycle state

plan_pending
