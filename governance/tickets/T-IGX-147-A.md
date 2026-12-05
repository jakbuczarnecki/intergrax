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

Approved: Pending

## Checkpoint

2026-12-05: targeted pytest (3 files) 36 passed.

## Lifecycle state

plan_pending
