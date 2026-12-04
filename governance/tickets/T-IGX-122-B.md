# T-IGX-122-B - Triage of four pre-existing test failures (NEW-TRIAGE)

## Scope

ENTERPRISE CAMPAIGN stream S7, task EC-P-20.

## Plan digest

Plan digest: dbb173baeb05ee3e487a959826c193e9b85cc0eea5dbe9e6b32d024912b16491

Canonical plan: [`governance/tickets/plans/PLAN_T-IGX-122-B.md`](plans/PLAN_T-IGX-122-B.md). Approval line not yet recorded: it must come from the Operator or a separately commissioned session, not from the implementer.

## Operator signing delegation

Transcription (IIAC Amendment 01, section 1.2) by the S7 session that drafted this ticket, not by a signer.
Date: 2026-12-04 (Europe/Warsaw), operator chat in the S7 session.

Question shown to the Operator: "Should a separate signing session approve the two S7 ticket digests?" Offered answers: "Yes, arrange signing", "Keep local".

Operator answer, verbatim: "Yes, arrange signing"

Scope: record approval of plan digest `dbb173baeb05ee3e487a959826c193e9b85cc0eea5dbe9e6b32d024912b16491` of T-IGX-122-B (drafted at `0a8603d995a1f45369f5e970fefd9677cd2ba055`) in an `Approved` section and move the lifecycle state to `plan_approved`. Nothing else: no push, no audit or certification verdict.
Designated session: one new signing session started by the S7 session for T-IGX-122-A and T-IGX-122-B only. Expires: none stated; the mandate ends on recording. Assurance: `process_enforced`.

## Test contract

- `uv run pytest tests/unit/runtime/governance/test_runtime_context_governance.py tests/unit/runtime/governance/test_gov_x2_r3_post_run_tenant_contract.py -q`
- `uv run python -m scripts.governance.igx_gov ticket`

## Out of scope

ARCH-FREEZE and EVOL-X work; weakening of dependency admission or any gate; G6, IIAC or FRZ verdicts.

## Lifecycle state

plan_pending
