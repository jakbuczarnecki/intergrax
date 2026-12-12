# T-IGX-960-A | File Exchange acceptance: resolve P first-parent and qualify evidence by protected paths

## Scope

`scripts/governance/file_exchange_accept.py` and `tests/unit/governance/test_file_exchange_accept.py`.
(1) Resolve the publication commit P with `--first-parent` on the target. (2) Qualify a commit of `candidate..P` as
evidence when it changes no protected path (protected set derived from the SPEC, fail-closed). (3) Keep and extend the
negative controls. Security-control change: an independent audit is mandatory before merge.

## Plan digest

Plan digest: e0731b9a5c1c6b74c85017acddf6dcc42ad7f2211455660daa23bed0da241ad2

Plan: governance/tickets/plans/PLAN_T-IGX-960-A.md

## Test contract

`uv run pytest tests/unit/governance/test_file_exchange_accept.py` passes (existing tests unchanged in meaning, new
tests listed in the plan); ruff check, ruff format --check and pyright pass on the two changed Python files.

## Out of scope

`file_exchange_contract.py`, the checker, the SPEC/REPORT templates, workflows, GitHub settings, product trees, existing
SPEC/REPORT artifacts.

## Approved

Approved: operator-delegate @ 2026-12-05T06:40:00+01:00
Delegation: governance/tickets/T-IGX-960-A.md@ab4db108d98ab8ad679e89f782e0dbe3072a4d8e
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

Operator decision (given 2026-12-05 to the orchestrator `local_23f3eef8-e67b-47de-89e1-bd03b1c6d0e7`, asked "Another renumbering (collision with a foreign T-IGX-140-A). Code and tests are byte-identical to the audited version (verified). Do you approve T-IGX-960-A (digest e0731b9a5c1c6b74c85017acddf6dcc42ad7f2211455660daa23bed0da241ad2) and T-IGX-960-B (digest 8bc7d45825e9e805e0c6d4dd698826ce1081acf353ab012bb17ff6cfb2ff50f2), delegate signing to a separate session and allow it to commit and push the record to sdd/t-igx-960?"; the Operator answered "Tak, zatwierdzam" (labelled English rendering: "Yes, I approve"). The designated session recomputed the plan digest of T-IGX-960-A (e0731b9a5c1c6b74c85017acddf6dcc42ad7f2211455660daa23bed0da241ad2) at ticket@ab4db108d and it matches the approved digest.

R-2 attestation supplied by the designated session (`local_c9ffe1a9-f356-499f-8afe-3e2b0f3e064d`):

> I am a newly started agent session, `local_c9ffe1a9-f356-499f-8afe-3e2b0f3e064d`, dedicated solely to recording the Operator's granted approval of the T-IGX-960-A plan under this commission. I continue no prior session, have had no prior role in the ticket, and have performed no implementation or audit for it. My mandate ends upon recording this decision.

## Lifecycle state

plan_approved
