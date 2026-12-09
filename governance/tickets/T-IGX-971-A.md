# T-IGX-971-A - AHE W1 and W2-B01 current-state qualification (P16)

Mandate: governance/mandates/M-004.yaml
Implementer session: local_ce9fc5e5-e7fc-4dda-9880-59b5710401c1

The work ran as a subagent of the coordinator session (worktree `agent-a23287f690c00ec00`).

## Scope

Current-state qualification of AHE W1 and W2-B01 at `origin/development` `6bb1734606bce81918f8c74d7d81fedad4991e70`:
test results, finding status, a replay script with its result, and the unresolved Operator decisions. It issues no
qualification, certification or acceptance verdict and changes no product code.

## Test contract

- `uv run pytest` on the adaptive, experiment and execution-budget suites (counts in the qualification document).
- `uv run python -m scripts.qualification.ahe_w1_replay --out <file> --expect-sha <sha>`
- `uv run python -m scripts.governance.igx_gov ticket`

## Write set

- `governance/tickets/T-IGX-971-A.md`
- `docs/project/maintainers/qualification/ahe_w1/W1_W2B01_CURRENT_STATE.md`
- `docs/project/maintainers/qualification/ahe_w1/W1_W2B01_REPLAY_RESULT.json`
- `docs/project/maintainers/plans/satellites/AHE_EXECUTION_REGISTER.md`
- `scripts/qualification/ahe_w1_replay.py`

## Out of scope

Product code, the AHE-0006 REPORT, Execution-owned failures, any verdict, merge.

## Lifecycle state

in_progress

## Review

Pending.

Review: PASS @ a9748e0d1adceb602c5197ef8f8055eeb78711bf
Reviewer session: cli_f20fefdb-e3a8-42e1-ad4e-630a9f28ac0a
