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
- DoD evidence (DoD-1..DoD-7, plan section 3): to be recorded here after the wave steps run.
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

Review: FAIL @ f896de6d8d272fd4b088b59283fbbc1ef9d55341
Reviewer session: local_facf9ef3-de69-4aa7-b6ef-7e195d8929c0

- F1 (blocking): the D-9 comment changes `governance/agent-control-plane/role_registry.yaml` (sha256 aec7bf42 ->
  6bd747b4), but `governance/TRUSTED_POLICY_PIN.yaml` still pins aec7bf42. `verify_trusted_policy_pin.py` reports a
  pin mismatch (GOV-06 `governance-policy-pin` red) and
  `tests/unit/governance/test_dcp_policy_registry.py::test_verify_trusted_policy_pin_exit_zero` fails in
  `governance-fast`; both pass on `development`. The re-pin is outside the approved write set: amend the plan (add
  the pin file, as c7910418b did for T-IGX-154-A) and re-approve.
- Otherwise conforming: plan digest 3492b41d matches; approval block intact since 2e347d50b; A1 `Supersedes` digest
  545b3c0d equals the wave record row; role registry change is comment-only; register rows, T-IGX-152-A closure and
  surface re-pin match the plan; `test_claude_surface_unchanged.py` 11 passed.

## Lifecycle state

ready_for_audit
