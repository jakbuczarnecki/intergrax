# T-IGX-118-A - Composed-host tenant isolation and host-owned storage audit (FRZ-TEN-02)

## Scope

End-to-end proof through composed hosts that one tenant cannot read, write or delete another tenant's data, with the foreign-namespace denial audited into a sink the host supplies. Builds on T-IGX-051-A. Opened on Operator direction (chat, 2026-12-04) because the approved T-IGX-078-D plan covers only the runtime event emitter gate. The ticket grants no write authority before its plan is approved.

## Plan digest

Plan digest: 4bdba3dafb19f3e8a925717a5ac6f2dba9e45afae68351f768670a831ae0f9d0

Canonical plan: [`governance/tickets/plans/PLAN_T-IGX-118-A.md`](plans/PLAN_T-IGX-118-A.md) (approved, see below).

## Approved

Approved: operator-delegate @ 2026-12-04T16:42:40+01:00
Delegation: governance/tickets/T-IGX-118-A.md@31f75e2599961a118ccfbd5c8199db11c538e9a8
Delegate session: local_aca90de3-e76f-4282-b398-65bd69b1190c

R-2 attestation of the designated session (local_aca90de3-e76f-4282-b398-65bd69b1190c):

> I am a newly started session dedicated only to recording this approval. I continue no prior session, had no prior
> role in the ticket, did no implementation or audit, and my mandate ends on recording.

## Operator signing delegation

Commission date: 2026-12-04 (Europe/Warsaw), operator chat with the ARCH-FREEZE orchestrator session
(local_677dfc06-8ec9-4a71-a17d-f35afc619088). Series 118 has no standing delegation; this decision is specific to
T-IGX-118-A.

Question put to the Operator (English rendering of the Polish original): "Do you approve digest
4bdba3dafb19f3e8a925717a5ac6f2dba9e45afae68351f768670a831ae0f9d0 for T-IGX-118-A, and shall I start the signing
session (A)?"

Operator answer, verbatim in Polish: "Tak, wariant A" (English: "Yes, variant A").

Designated session: a fresh, independent signing session started by the orchestrator session. Scope: record the
already granted approval of the exact plan digest above in the `Approved` section and move the lifecycle state to
`plan_approved`. Expires upon recording this decision. Assurance: `process_enforced`.

Implementer session: local_25ca09dd-35b5-46f0-aec2-3b1bf7e9bc66

## Test contract

- `uv run pytest tests/unit/applications/test_ten_02_composed_host_tenant_isolation.py tests/unit/tools/providers/test_rw_tenant_storage_workspace_keys.py tests/unit/applications/test_rw_tenant_hosted_session_per_tenant.py -q`
- `uv run python -m scripts.governance.igx_gov ticket`

## Out of scope

FRZ matrix or RW plan promotion; T-IGX-078-D and its publication files; memory and sandbox surfaces covered by T-IGX-051-A.

## Lifecycle state

plan_approved
