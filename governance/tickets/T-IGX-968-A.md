# T-IGX-968-A - EC-15 evidence reuse classifier: dirty tree is an input change, exit code is validated

Mandate: governance/mandates/M-003.yaml
Implementer session: local_4a021cde-e8a6-4937-a205-60fb7ad00425

The work ran as a subagent of that host session under the Operator chat authorization of M-003.

## Scope

`scripts/qualification/ec_evidence_reuse.py` classified evidence against the committed diff only.

- A dirty working tree at the target revision could yield `REUSED` (uncommitted code is an input change the
  `git diff <rev> <target>` cannot see). Uncommitted and untracked paths now join the changed set when the target is
  `HEAD`; input paths then give `INVALIDATED`, others `REVALIDATION_REQUIRED`.
- A re-execution record without an `exit_code` raised `KeyError`, and a boolean passed as an exit code. Both now give
  `REVALIDATION_REQUIRED`.

No disposition or rule is loosened.

## Test contract

- `uv run pytest tests/unit/qualification/test_ec_evidence_reuse.py`
- `uv run ruff check scripts/qualification/ec_evidence_reuse.py tests/unit/qualification/test_ec_evidence_reuse.py`
- `uv run python -m scripts.governance.igx_gov ticket`

## Write set

- `governance/tickets/T-IGX-968-A.md`
- `scripts/qualification/ec_evidence_reuse.py`
- `tests/unit/qualification/test_ec_evidence_reuse.py`

## Out of scope

Roadmap, receipt, other qualification scripts, merge.

## Lifecycle state

quality_gate

## Review

Pending: elevated path, not merged by the implementer.
