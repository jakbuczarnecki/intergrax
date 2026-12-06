# T-IGX-170-A | EXEC-ENV wave 1 closure (D-4, D-5, D-7, D-8, D-9, D-10)

## Scope

Close EXEC-ENV decision wave 1 records: the D-9 commit-right sentence in the role registry, decision register rows
transcribed from the 2026-12-06 Operator chat decision (D-4/F07 with the A6 text, D-5/F06, D-10/F08, D-8), the
closure of T-IGX-152-A (D-7), and the DoD-1..DoD-7 evidence of the wave. Exact write set, step 0 and tests are in the
plan (section 6).

## Plan digest

Plan digest: 13db6838ac5f3af12ea74f517d6756d01dc255c3799b88639bed99b61107e8af
Plan: governance/tickets/plans/PLAN_T-IGX-170-A.md

## Approved

Approved: operator-delegate @ 2026-12-06T13:00:26+01:00
Delegation: docs/project/maintainers/qualification/DELEGATION_RECORD_EXEC_ENV_WAVE_1_A2.md@2d8e3b4c0cccf3bf290dff7fb4d3fb155459230f
Delegate session: local_3d4628b4-eeb6-4da2-972b-e2ac9b220ab7

Implementer session: local_e5198970-57e0-4c2f-899c-ffac5ece2ba5

The write set includes protected paths (`governance/agent-control-plane/`, `docs/*decision_register*`), so the PR
is Operator-merged.

## Test contract

- `uv run python scripts/governance/verify_ticket_approvals.py --ticket governance/tickets/T-IGX-170-A.md`
- `uv run python scripts/governance/validate_policy_registry.py`
- `uv run python scripts/governance/verify_commit_ticket_refs.py --mode push`

## Out of scope

Product paths (`intergrax/`, `agents/`, `applications/`), `.github/`, `scripts/`, rulesets and GitHub settings.

## Checkpoint

- Wave PR (records and ticket scaffolds, Operator-merged): this ticket and plan, T-IGX-171-A, T-IGX-172-A with plans,
  and the wave record `DELEGATION_RECORD_EXEC_ENV_WAVE_1.md`.
- DoD evidence (DoD-1..DoD-7, plan section 3), verified on `development` 2026-12-06:
  - DoD-1: pilot T-IGX-171-A PR #960 merged by an agent via `igx_gov merge` (exit 0), merge commit 3388ea10c.
    GitHub `mergedBy` shows the shared account token, so the independence is process-level only, not identity.
  - DoD-2: one Operator merge per protected wave PR: #955 (T-IGX-169-A), #964 (T-IGX-172-A, merge 38236a930),
    #963 (T-IGX-170-A, merge 18395fe36); the routine pilot needed none.
  - DoD-3: `git diff 8befb120d 3388ea10c -- scripts/governance/agent_merge.py
    governance/merge_policy/protected_paths.yaml scripts/governance/ticket_approval.py` is empty (wave PR ->
    pilot). After the pilot `protected_paths.yaml` changed via #955 (T-IGX-169-A, Operator-approved D-6,
    Operator-merged: `informational_checks` += evol-x-b4-preflight, ent-audit-fast) and via #967 (T-IGX-173-A, a
    parallel roadmap outside this wave).
  - DoD-4: PR #866 `ticket-governance` green on `development` head 38236a930 after #964: Actions run 47648821751,
    conclusion success.
  - DoD-5: wave record (A7 role) merged in #959; register rows F06/F07/F08 merged in #963. Residual: T-IGX-115-A
    implementation (#846) is merged, but its approval block still names its own ticket file as `Delegation:` (F04),
    so its re-approval under the wave record (X5) is open; T-IGX-115-A is not changed here.
  - DoD-6: #955 merged; T-IGX-152-A lifecycle closed in #963.
  - DoD-7: no `Approved: operator @` line added by any wave PR (#955, #959, #960, #963, #964); `Authorized:` lines
    only in marked transcription records merged by the Operator (#959; A1/A2 records in #963); no wave PR touched
    `.github/` (the `.github/` diff in the range is #967, outside the wave); no force push or history rewrite (all
    merges on the first-parent chain). Residual: `.github/workflows/ticket-governance.yml:60` uses a short-name
    range base (audit F3, pre-existing); a separate ticket is to be proposed.
  - Lifecycle closed for T-IGX-170-A. Residual: lifecycle closure of T-IGX-169-A and T-IGX-172-A (merged,
    outside this write set) to be recorded under their own tickets.
- 2026-12-06 implementation (Implementer session local_e5198970-57e0-4c2f-899c-ffac5ece2ba5), one Operator-merged PR:
  - Step 0 (D-9 VERIFY): PR #949 committed the T-IGX-154-A delegate approval and closure in one commit (2b458a5a6)
    on branch `igx/t-igx-154-a-delegate-approval`; no role registry grant existed for it, so no different
    established route; the D-9 sentence is kept.
  - `governance/agent-control-plane/role_registry.yaml` (D-9): header sentence: the Delegate session and Reviewer
    session named in an approved ticket may commit only their own approval block or review lines in that ticket
    file, on that ticket's branch; no other `may_commit` granted. All `may_commit` values unchanged.
  - `ARCH_FREEZE_OPERATOR_DECISION_REGISTER.md`: section "EXEC-ENV decision wave 1" with rows EXEC-ENV-W1-D4 (F07,
    A6 text), -D5 (F06), -D10 (F08), -D8, each a marked transcription (not Operator-written) of the 2026-12-06
    Operator chat decision, citing `DELEGATION_RECORD_EXEC_ENV_WAVE_1.md@8befb120d`.
  - `governance/tickets/T-IGX-152-A.md` (D-7): lifecycle `closed`, checkpoint line added.
  - `tests/unit/governance/test_claude_surface_unchanged.py` (plan amendment, record A1): `governance/agent-control-plane`
    tree pin re-pinned d2add09e -> 63f77efd with a `# T-IGX-170-A (intentional)` comment.
  - Re-approval: plan digest 3492b41d (amendment 380e849ad), delegate approval under
    `DELEGATION_RECORD_EXEC_ENV_WAVE_1_A1.md` at 2e347d50b.
  - A2 (review F1 @ f896de6d8, amendment 2d8e3b4c0, plan digest 13db6838, delegate approval at 4bd22495b):
    `governance/TRUSTED_POLICY_PIN.yaml` role_registry.yaml sha256 re-pinned aec7bf42 -> 6bd747b4 (one line, as c7910418b);
    `test_claude_surface_unchanged.py` pin of `governance/TRUSTED_POLICY_PIN.yaml` re-pinned f8ca5fad -> 4129a090.
  - DoD status: DoD-5 register rows F06/F07/F08 recorded here (A7 part outside this ticket); DoD-6 152-A part
    recorded here. DoD-1..DoD-4 and DoD-7 follow from later wave steps (X2-X7).

## Review

Review: PASS @ 0f9d5f638b40e6261a69dd6c87ce7706bdc6ecd1
Reviewer session: local_facf9ef3-de69-4aa7-b6ef-7e195d8929c0

- F1 @ f896de6d8 resolved under A2 (role_registry.yaml sha256 re-pinned in TRUSTED_POLICY_PIN.yaml). The surface
  test pin of the TRUSTED_POLICY_PIN.yaml blob (f8ca5fad -> 4129a090) is covered: the test file is in the write set
  since A1, the change is the direct consequence of the A2 edit, and the A2 test contract requires that test to pass.

## Lifecycle state

closed
