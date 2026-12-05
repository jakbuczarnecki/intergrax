# T-IGX-144-A | Make the held-path freeze git-failure test location-independent (CI hotfix)

## Scope

Fix the `governance-fast` failure of `test_git_failure_is_an_error` in
`tests/unit/governance/test_pfp_post_freeze_policy_gate.py`. The fixture directory `plain` sits under pytest
basetemp, which the repo conftest places inside the checkout, so git discovers the parent repository and the guard
exits 0 instead of 2. The test now writes a dangling `.git` file (`gitdir: missing-gitdir`) into `plain` so git
discovery fails deterministically. The assertion (exit code 2) and the guard stay unchanged. No product path, no
`agent-env/` edits.

Origin: orchestrator session commissioned this CI hotfix on Operator request 2026-12-05 ("prepare the fix for
point 1").

Renumbered from T-IGX-143-A to T-IGX-144-A on 2026-12-05 because of an ID collision with the T-IGX-143-A merged in PR 913.

Write set: `tests/unit/governance/test_pfp_post_freeze_policy_gate.py`, this ticket and its plan.

## Plan digest

Plan digest: 57912ac0c79725abedd49955866714e9c8e750e6b6b338f5d40e1f95dc78b31e
Plan: governance/tickets/plans/PLAN_T-IGX-144-A.md

## Test contract

- `uv run pytest tests/unit/governance/test_pfp_post_freeze_policy_gate.py -q`.
- `uv run python -m scripts.governance.igx_gov ticket`.

## Out of scope

`intergrax/`, `agents/`, `applications/`, `agent-env/`, `scripts/governance/verify_held_path_freeze.py` (the guard),
the repo conftest and its basetemp placement, other tests, GitHub settings, merge.

## Approved

Approved: operator-delegate @ 2026-12-05T08:52:35+01:00
Delegation: governance/tickets/T-IGX-144-A.md@171d019ce7c1277e469d08225ae593f2a1ccd556
Delegate session: local_ee733f7a-f2d6-4a7b-ba5f-22786e60fac9

Implementer session: local_23f3eef8-e67b-47de-89e1-bd03b1c6d0e7

## Operator signing delegation

Commission date: 2026-12-05 (Europe/Warsaw), relayed by the orchestrator session
`local_23f3eef8-e67b-47de-89e1-bd03b1c6d0e7`, which commissioned the implementer sub-agent for this ticket.

Designated session: an independent signing session started by the orchestrator. Scope: record the granted approval of
the exact plan digest above in the `Approved` section. Expires upon recording this decision. Assurance:
`process_enforced`.

Operator decision (given 2026-12-05 to the orchestrator `local_23f3eef8-e67b-47de-89e1-bd03b1c6d0e7`, asked "Do you approve T-IGX-144-A (renumbered from T-IGX-143-A after a collision with PR 913; plan digest 57912ac0c79725abedd49955866714e9c8e750e6b6b338f5d40e1f95dc78b31e) and delegate signing?"; the Operator answered "Tak, zatwierdzam" (labelled English rendering: "Yes, I approve"). The designated session recomputed the plan digest of T-IGX-144-A (57912ac0c79725abedd49955866714e9c8e750e6b6b338f5d40e1f95dc78b31e) at ticket@171d019ce and it matches the approved digest.

R-2 attestation supplied by the designated session (`local_ee733f7a-f2d6-4a7b-ba5f-22786e60fac9`):

> I am agent session `local_ee733f7a-f2d6-4a7b-ba5f-22786e60fac9`, dedicated solely to recording the Operator's granted approval of this plan. My only prior role for this change was recording the Operator's approval of the same plan under its former ID T-IGX-143-A (commit c7d1037a4), which the renumbering voided. I have performed no implementation or audit for it. My mandate ends upon recording this decision.

## Checkpoint

2026-12-05: `test_pfp_post_freeze_policy_gate.py` in one pytest process with basetemp inside a checkout: 64 passed.

## Lifecycle state

plan_approved
