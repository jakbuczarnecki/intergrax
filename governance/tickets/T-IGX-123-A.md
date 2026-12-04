# T-IGX-123-A | File Exchange acceptance: resolve P first-parent and qualify evidence by protected paths

## Scope

`scripts/governance/file_exchange_accept.py` and `tests/unit/governance/test_file_exchange_accept.py`.
(1) Resolve the publication commit P with `--first-parent` on the target. (2) Qualify a commit of `candidate..P` as
evidence when it changes no protected path (protected set derived from the SPEC, fail-closed). (3) Keep and extend the
negative controls. Security-control change: an independent audit is mandatory before merge.

## Plan digest

Plan digest: f904db6a7679d93bbaef01b862d4382c324e895dd29b9e66f87a9c33cdb2e65d

Plan: governance/tickets/plans/PLAN_T-IGX-123-A.md

## Test contract

`uv run pytest tests/unit/governance/test_file_exchange_accept.py` passes (existing tests unchanged in meaning, new
tests listed in the plan); ruff check, ruff format --check and pyright pass on the two changed Python files.

## Out of scope

`file_exchange_contract.py`, the checker, the SPEC/REPORT templates, workflows, GitHub settings, product trees, existing
SPEC/REPORT artifacts.

## Approved

Approved: operator-delegate @ 2026-12-04T17:30:00+01:00
Delegation: governance/tickets/T-IGX-123-A.md@44af16c6ee45a836a0cf335c60f0bb08e7eedf40
Delegate session: local_5bef5686-35f5-48ca-9465-acba8a7d252e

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

Operator decision (given 2026-12-04 to the orchestrator `local_23f3eef8-e67b-47de-89e1-bd03b1c6d0e7`, asked "Do you approve plans T-IGX-123-A (digest f904db6a7679d93bbaef01b862d4382c324e895dd29b9e66f87a9c33cdb2e65d) and T-IGX-123-B (digest a92e2985a91f514174f082139c4bae745c9af34a6c9636e82506e4cb3a02f1a4) and delegate signing to a separate session? A: P via --first-parent; a foreign merge does not void the cycle only when the SPEC lists protected files (new field 'Verified product paths'), otherwise the current fail-closed rule stays. B: CI workflow change, a per-commit concurrency group for push (no run cancellation)."; the Operator answered "Tak, zatwierdzam" (labelled English rendering: "Yes, I approve"). The question names plan T-IGX-123-A with digest f904db6a7679d93bbaef01b862d4382c324e895dd29b9e66f87a9c33cdb2e65d (ticket@44af16c6e) and delegates signing to a separate session.

R-2 attestation supplied by the designated session (`local_5bef5686-35f5-48ca-9465-acba8a7d252e`):

> I am a newly started agent session, `local_5bef5686-35f5-48ca-9465-acba8a7d252e`, dedicated solely to recording the Operator's granted approval of the T-IGX-123-A plan under this commission. I continue no prior session, have had no prior role in the ticket, and have performed no implementation or audit for it. I recomputed the plan digest with `scripts/governance/plan_digest.py` and it matches the digest above. My mandate ends upon recording this decision.

## Lifecycle state

plan_approved
