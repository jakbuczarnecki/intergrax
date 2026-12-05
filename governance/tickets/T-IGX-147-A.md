# T-IGX-147-A | Orchestrator handoff only on real exhaustion; successor always a top-level session

## Scope

Roadmap orchestrators handed off at 100-157k context, before auto-compaction (161-168k) could help, and successors
handed off again after 7-39 calls with no PR. Successors were started with `start_session` and stayed linked to the
predecessor. This ticket adds the on-demand rule `agent-env/rules/intergrax-orchestrator-handoff.md` (handoff only on
real exhaustion with minimum progress; minimal package; successor top-level via `start_session` + `detach_session`
or, when that is unavailable, an `ESCALATION` asking the Operator to open it), a two-bullet core section, the
PreToolUse guard `scripts/hooks/igx_orch_handoff_guard.py` with its registration in `.claude/settings.json`, a
corrected 90% reminder in `scripts/hooks/igx_context_budget.py`, unit tests and the regenerated adapters. No product
path.

Origin: orchestrator session `local_23f3eef8-e67b-47de-89e1-bd03b1c6d0e7` commissioned this on an Operator report on
2026-12-05 (labelled English rendering): "orchestrators hand off too early or in a loop instead of moving the roadmap
forward; successors are spawned as sub-sessions, which is a cardinal error".

Write set: see the plan (exact list), this ticket and its plan.

## Plan digest

Plan digest: 5816f2b50562d17981d5ba580ae1cbbe78ed5ced18cc8bad43b64ffd58808b33
Plan: governance/tickets/plans/PLAN_T-IGX-147-A.md

## Test contract

- `uv run pytest tests/unit/governance/test_igx_orch_handoff_guard.py tests/unit/governance/test_igx_context_budget.py tests/unit/governance/test_team_token_settings.py -q`.
- `uv run python -m scripts.governance.igx_gov ticket`.

## Out of scope

`intergrax/`, `agents/`, `applications/`; the untracked handoff documents in the main checkout; T-IGX-145-A and
T-IGX-146-A files; GitHub settings; merge.

## Approved

Approved: operator-delegate @ 2026-12-05T10:54:28+01:00
Delegation: governance/tickets/T-IGX-147-A.md@ea8d4e74bfcd6fa762fa9354fa7b260d34bfec28
Delegate session: local_69776bbd-74c4-42fc-b343-480ff019d33e

Implementer session: local_b55672bc-e8b2-4649-886f-d856ada64b73

## Operator signing delegation

Commission date: 2026-12-05 (Europe/Warsaw), relayed by the orchestrator session
`local_23f3eef8-e67b-47de-89e1-bd03b1c6d0e7`.

Designated session: an independent signing session started by the orchestrator. Scope: record the granted approval of
the exact plan digest above in the `Approved` section. Expires upon recording this decision. Assurance:
`process_enforced`.

Operator decision (given 2026-12-05 to the orchestrator `local_23f3eef8-e67b-47de-89e1-bd03b1c6d0e7`, asked "Do you approve all three plans and decisions per the recommendations?", the question covering T-IGX-145-A (digest e5c41bad6f66821c248d73db072ed15751753dd602fe1f785e8539cf9e5f46c1), T-IGX-146-A (digest 3cfdfb43fc9f2ac542260d4dd1fae991c5d3828a46fb904765b6978bb6c89083) and T-IGX-147-A (digest 5816f2b50562d17981d5ba580ae1cbbe78ed5ced18cc8bad43b64ffd58808b33); the Operator answered (labelled English rendering: "Yes, I approve."). The designated session recomputed the plan digest of T-IGX-147-A (5816f2b50562d17981d5ba580ae1cbbe78ed5ced18cc8bad43b64ffd58808b33) at ticket@ea8d4e74b (PR 925) and it matches the approved digest.

Decisions approved: plan approved as written (no open decisions).

R-2 attestation supplied by the designated session (`local_69776bbd-74c4-42fc-b343-480ff019d33e`):

> I am a newly started agent session, `local_69776bbd-74c4-42fc-b343-480ff019d33e`, dedicated solely to recording the Operator's granted approval of the T-IGX-147-A plan under this commission. I continue no prior session, have had no prior role in the ticket, and have performed no implementation or audit for it. My mandate ends upon recording this decision.

## Operator scope extension

2026-12-05: the Operator extended the write set by `tests/unit/governance/test_claude_surface_unchanged.py`, only to
update the `agent-env/rules/intergrax-core.md` pin after the intended core change of this ticket. Operator's words,
relayed by the orchestrator `local_23f3eef8-e67b-47de-89e1-bd03b1c6d0e7` (labelled English rendering): "Yes, I allow
it", answering "Do you allow adding the pinned-hash update to the T-IGX-147-A scope?". The plan text and its digest
are unchanged.

Second pin, same approval and test file: `.claude/settings.json` (the guard hook registration of plan step 4).

## Checkpoint

2026-12-05: targeted pytest (3 files) 36 passed.

## Lifecycle state

plan_approved
