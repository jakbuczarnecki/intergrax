# T-IGX-101-A | EVOL-X post-closure scope delta (A-11) and B4 test reconciliation

## Scope

Qualification gate only. Clear EVOL-X preflight A-11 after the ARCH-FREEZE changes to the audited scope
(8d8276c99, 1de7e69ea, e419b4d5b) through a narrow, evidence-bound post-closure delta lane and one independent
re-audit (PCD-01). Reconcile the B4 preflight unit tests with the current gate. Restore the certified FRZ-EVOL notes.
No product path. The closed EVOL-X certification chain is not rebound.

## Plan digest

Plan digest: f9f80ac64721c8387b6305c7bfa87981b6126f28ba1b00eddde772e30cd1f06e

Plan: governance/tickets/plans/PLAN_T-IGX-101-A.md

## Test contract

`uv run pytest tests/unit/qualification/test_evol_x_closure_preflight_b4.py -q --tb=short`, then the three success
gates of the plan. No assertion is removed or relaxed.

## Out of scope

Product trees, `testing_support/`, `tests/qualification/evol_x/`, the EVOL-X certification record, manifest, ladder,
P2 constant, `EVOL_X_AUDITED_SCOPE`, FRZ dispositions, GitHub settings.

## Approved

Approved: operator-delegate @ 2026-12-04T06:35:54+01:00
Delegation: governance/tickets/T-IGX-101-A.md@437ee7e3384f5e6faccd0e5395ae0ec3bd9ef4a1
Delegate session: local_304dfbec-c017-437c-8b03-3b12e7a20272

Implementer session: local_23f3eef8-e67b-47de-89e1-bd03b1c6d0e7

## Operator signing delegation

Commission date: 2026-12-03 (Europe/Warsaw), operator chat.

Prior operator decision (verbatim, answer to "Do you approve plan T-IGX-101-A with digest
f9f80ac64721c8387b6305c7bfa87981b6126f28ba1b00eddde772e30cd1f06e?"):

> Approve, delegate signing

Designated session: a fresh, independent signing session started by the orchestrator. Scope: record the already granted
approval of the exact plan digest above in the `Approved` section. Expires upon recording this decision. Assurance:
`process_enforced`.

R-2 attestation supplied by the designated session (`local_304dfbec-c017-437c-8b03-3b12e7a20272`):

> I am a newly started agent session, `local_304dfbec-c017-437c-8b03-3b12e7a20272`, dedicated solely to recording the Operator's previously granted approval of the T-IGX-101-A plan under this commission. I continue no prior session, have had no prior role in the ticket, and have performed no implementation or audit for it. My mandate ends upon recording this decision.

The first recording, made by a subagent without a host session id, was superseded because the strict approval grammar needs a host session id.

## Lifecycle state

plan_approved
