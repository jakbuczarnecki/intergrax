# T-IGX-122-B - Triage of four pre-existing test failures (NEW-TRIAGE)

## Scope

ENTERPRISE CAMPAIGN stream S7, task EC-P-20.

## Plan digest

Plan digest: dbb173baeb05ee3e487a959826c193e9b85cc0eea5dbe9e6b32d024912b16491

Canonical plan: [`governance/tickets/plans/PLAN_T-IGX-122-B.md`](plans/PLAN_T-IGX-122-B.md). Approved by a commissioned signing session, see below.

## Approved

Approved: operator-delegate @ 2026-12-04T17:49:36+01:00
Delegation: governance/tickets/T-IGX-122-B.md@7d1dc4e4d702393229931e15213e81f5a1d1e665
Delegate session: c7f042e0-71d5-4bcd-af11-1d3e48a4842c

R-2 attestation of the designated session (c7f042e0-71d5-4bcd-af11-1d3e48a4842c):

> I am a newly started session dedicated only to recording the approvals of T-IGX-122-A and T-IGX-122-B. I continue no
> prior session, had no prior role in either ticket, did no implementation or audit, and my mandate ends on recording.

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

## Verification record (2026-12-04, worktree base `3f24b7bdb`)

- Enumeration: 4 failed, 2 passed. Failures 1-3: `ToolDependencyAttemptBoundaryMaterializationError` (strict production requires `reliability_profile.dependency_concurrency_admission`). Failure 4: `EvalScenarioStepSignatureError` (test agent kept the legacy `get_steps()` signature). A first invocation ran no tests (`-p no:cacheprovider` rejected by the pytest configuration) and was repeated without that flag.
- Fix: test fixtures only; no product change, no assertion changed. Failure 1 also needed a `meaningful_side_effect_authorization` fixture port to reach the governance check.
- Verification: first test-contract command, 9 tests, 0 failures, 0 errors. The pytest process did not exit after writing results and was stopped, so no exit code was obtained. Cause not investigated.
- Failures 2-3 (`test_reference_harness_strict.py`) stay red: owned by ARCH-FREEZE K1-F B3.
- `igx_gov ticket`: not run.

## Out of scope

ARCH-FREEZE and EVOL-X work; weakening of dependency admission or any gate; G6, IIAC or FRZ verdicts.

## Lifecycle state

plan_approved
