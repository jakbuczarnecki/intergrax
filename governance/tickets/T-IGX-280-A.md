# T-IGX-280-A | autonomous guarded merge: review route, bounded wait, parallel merges, mandate surfaces

## Authorization

Operator chat decision 2026-12-07: implement the diagnostic package P1-P6, variant H1 (C5 unchanged). The change
touches protected paths and carries no `Mandate:` line, so the Operator merges it.

Implementer session: local_b11045f4-3ba2-45c2-ab08-6c27e50aa6a6

## Scope

- P1: the headless review transcript is looked up in a fixed list of roots (`~/.claude/projects` and
  `~/AppData/Local/ClaudeDesktopProfiles/*/code/projects`), never from an environment variable; exactly one match.
- P2: a failing `claude -p` run reports the `result` text from stdout.
- P3: `merge` and `pr-ready` wait a bounded time while every refusal is transient (checks pending or not started,
  mergeability unknown); all gates are re-evaluated against the same `--expect-sha`. `review-record` prints the full
  new head SHA.
- P4: post-merge verification accepts a newer `development` parent that descends from the evaluated base when the
  tree equals the merge of that parent and the head.
- P5: `README.md`, `testing_support/`, `pyproject.toml` and `uv.lock` become mandate-mergeable (this widens agent
  merge rights, bounded by the mandate ticket and its `allowed_paths`). Fail closed: in `pyproject.toml` only
  `project.dependencies`, `project.optional-dependencies`, `project.version`, `project.description` and
  `dependency-groups` may change, without a new direct-URL (`@`) requirement; a new `source` or `url`
  scheme and host in `uv.lock`, the pytest plugin files `testing_support/pytest_temp_plugin.py` and
  `pytest_temp_root.py`, and removed tests, new skips or new pytest hooks in `testing_support/*.py` stay with the
  Operator.
- P3 also treats `UNSTABLE` as transient while checks are pending and none has failed.
- P6: `OPERATOR MERGE READY` prints a one-line printable merge command with exactly one `Ref:`, safe on any console
  encoding.

## Test contract

- `uv run pytest` over `tests/unit/governance/test_agent_merge_guard.py`, `test_agent_merge_verify_git.py`,
  `test_review_record.py`, `test_review_run.py` (baseline: 392 passed); each change has a test that failed before it.
- `uv run python scripts/governance/verify_trusted_policy_pin.py`.

## Write set

- `scripts/governance/agent_merge.py`
- `scripts/governance/igx_gov/review_run.py`, `scripts/governance/igx_gov/review_record.py`
- `governance/merge_policy/protected_paths.yaml`
- `governance/TRUSTED_POLICY_PIN.yaml` (only if the pin check requires it)
- `tests/unit/governance/test_agent_merge_guard.py`, `test_agent_merge_verify_git.py`, `test_review_record.py`,
  `test_review_run.py`
- this ticket

## Out of scope

C5, `check_rollup` required/informational lists, mandates, roadmaps, hooks, skills, rules, CI workflows, GitHub
settings, CLI login.

## Lifecycle state

implementation
