# T-IGX-140-A | File Exchange acceptance: resolve P first-parent and qualify evidence by protected paths

## Scope

`scripts/governance/file_exchange_accept.py` and `tests/unit/governance/test_file_exchange_accept.py`.
(1) Resolve the publication commit P with `--first-parent` on the target. (2) Qualify a commit of `candidate..P` as
evidence when it changes no protected path (protected set derived from the SPEC, fail-closed). (3) Keep and extend the
negative controls. Security-control change: an independent audit is mandatory before merge.

## Plan digest

Plan digest: ebf0a8f15839c69c19ba549a61f5a50ed50afeb73c21c454bad26409e1e1c5eb

Plan: governance/tickets/plans/PLAN_T-IGX-140-A.md

## Test contract

`uv run pytest tests/unit/governance/test_file_exchange_accept.py` passes (existing tests unchanged in meaning, new
tests listed in the plan); ruff check, ruff format --check and pyright pass on the two changed Python files.

## Out of scope

`file_exchange_contract.py`, the checker, the SPEC/REPORT templates, workflows, GitHub settings, product trees, existing
SPEC/REPORT artifacts.

## Approved

Approved: operator-delegate @ 2026-12-05T06:30:28+01:00
Delegation: governance/tickets/T-IGX-140-A.md@180c565f65827b9148f7e688e60004a170f330aa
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

Operator decision (given 2026-12-05 to the orchestrator `local_23f3eef8-e67b-47de-89e1-bd03b1c6d0e7`, after the third independent audit returned PASS_WITH_NOTES, asked "Do you approve plans T-IGX-140-A (digest ebf0a8f15839c69c19ba549a61f5a50ed50afeb73c21c454bad26409e1e1c5eb) and T-IGX-140-B (digest ec99d80c1944df13ff48323c4dfe4c9fdf9176d2def7aeaf4e5ed7e5d4c3e41b), delegate signing to a separate session, and allow it to commit and push the approval record to sdd/t-igx-140?"): "Tak, zatwierdzam" (labelled English rendering: "Yes, I approve"). The designated session recomputed the plan digest ebf0a8f15839c69c19ba549a61f5a50ed50afeb73c21c454bad26409e1e1c5eb of governance/tickets/plans/PLAN_T-IGX-140-A.md at ticket@180c565f6 and it matches the approved digest.

R-2 attestation supplied by the designated session (`local_1bfbb0d9-83ba-4aa4-aa96-f6b339d3dc86`):

> I am a newly started agent session, `local_1bfbb0d9-83ba-4aa4-aa96-f6b339d3dc86`, dedicated solely to recording the Operator's granted approval of the T-IGX-140-A and T-IGX-140-B plans under this commission. I continue no prior session, have had no prior role in either ticket, and have performed no implementation or audit for them. My mandate ends upon recording this decision.

## Lifecycle state

plan_approved
