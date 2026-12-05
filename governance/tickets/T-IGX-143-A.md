# T-IGX-143-A | Make the held-path freeze git-failure test location-independent (CI hotfix)

## Scope

Fix the `governance-fast` failure of `test_git_failure_is_an_error` in
`tests/unit/governance/test_pfp_post_freeze_policy_gate.py`. The fixture directory `plain` sits under pytest
basetemp, which the repo conftest places inside the checkout, so git discovers the parent repository and the guard
exits 0 instead of 2. The test now writes a dangling `.git` file (`gitdir: missing-gitdir`) into `plain` so git
discovery fails deterministically. The assertion (exit code 2) and the guard stay unchanged. No product path, no
`agent-env/` edits.

Origin: orchestrator session commissioned this CI hotfix on Operator request 2026-12-05 ("prepare the fix for
point 1").

Write set: `tests/unit/governance/test_pfp_post_freeze_policy_gate.py`, this ticket and its plan.

## Plan digest

Plan digest: ab284f09f72aaa559831d88a137db3dd8e952b7111187bdc869fd41a24787d7e
Plan: governance/tickets/plans/PLAN_T-IGX-143-A.md

## Test contract

- `uv run pytest tests/unit/governance/test_pfp_post_freeze_policy_gate.py -q`.
- `uv run python -m scripts.governance.igx_gov ticket`.

## Out of scope

`intergrax/`, `agents/`, `applications/`, `agent-env/`, `scripts/governance/verify_held_path_freeze.py` (the guard),
the repo conftest and its basetemp placement, other tests, GitHub settings, merge.

## Approved

Approved: operator-delegate @ 2026-12-05T08:09:33+01:00
Delegation: governance/tickets/T-IGX-143-A.md@f12bf52ac782f5b3e17ea8190b4ea4c000ca8a1a
Delegate session: local_ee733f7a-f2d6-4a7b-ba5f-22786e60fac9

Implementer session: local_23f3eef8-e67b-47de-89e1-bd03b1c6d0e7

## Operator signing delegation

Commission date: 2026-12-05 (Europe/Warsaw), relayed by the orchestrator session
`local_23f3eef8-e67b-47de-89e1-bd03b1c6d0e7`, which commissioned the implementer sub-agent for this ticket.

Designated session: a fresh, independent signing session started by the orchestrator. Scope: record the granted
approval of the exact plan digest above in the `Approved` section. Expires upon recording this decision. Assurance:
`process_enforced`.

Operator decision (given 2026-12-05 to the orchestrator `local_23f3eef8-e67b-47de-89e1-bd03b1c6d0e7`, asked "Do you approve T-IGX-143-A (plan digest ab284f09f72aaa559831d88a137db3dd8e952b7111187bdc869fd41a24787d7e) and delegate signing to a separate session?"; the Operator answered "Tak, zatwierdzam" (labelled English rendering: "Yes, I approve"). The designated session recomputed the plan digest of T-IGX-143-A (ab284f09f72aaa559831d88a137db3dd8e952b7111187bdc869fd41a24787d7e) at ticket@f12bf52ac and it matches the approved digest.

R-2 attestation supplied by the designated session (`local_ee733f7a-f2d6-4a7b-ba5f-22786e60fac9`):

> I am a newly started agent session, `local_ee733f7a-f2d6-4a7b-ba5f-22786e60fac9`, dedicated solely to recording the Operator's granted approval of the T-IGX-143-A plan under this commission. I continue no prior session, have had no prior role in the ticket, and have performed no implementation or audit for it. My mandate ends upon recording this decision.

## Checkpoint

2026-12-05: `test_pfp_post_freeze_policy_gate.py` in one pytest process with basetemp inside a checkout: 64 passed.

## Lifecycle state

quality_gate
