# PLAN T-IGX-169-A - two more slow non-required checks informational for `development`

Base: `development` @ 694aa6532 (contains T-IGX-157-A). Branch: `claude/informational-slow-checks-8b544e`. Repo side only;
no `.github/` change, no GitHub ruleset or setting change.

## Why

T-IGX-157-A added `informational_checks` to the merge policy so a pending `Regression gate / governance-fast` no longer
holds an agent merge into `development`. C3 in `agent_merge.py` stays fail-closed: any other non-green check on the head
(pending included) still blocks `igx_gov merge`. Two more slow checks run on every PR, are not required by the
`development` ruleset (26771061) and are not in `required_checks`, so they still hold every agent merge while pending:
`Regression gate / evol-x-b4-preflight` (~8 min) and `Enterprise audit (ENT-AUDIT-X) / ent-audit-fast` (~11-17 min).
Both names were checked against `gh pr view 952 --json statusCheckRollup` (workflowName / name).

## Design

1. `governance/merge_policy/protected_paths.yaml`: append the two exact names to `informational_checks` (after
   `Regression gate / governance-fast`); update the comment above the list. Neither is in `required_checks`.
2. No code change: `load_policy` and `check_rollup` already read the list, reject an overlap with `required_checks`
   (exit 3) and skip only exact-name informational entries. C3 is not relaxed for unknown checks.
3. `tests/unit/governance/test_agent_merge_guard.py`: helper `with_informational()` replaces the whole list block (the
   old helpers assumed a one-entry list); new `test_p169_*` cases: policy lists the three names and none is required;
   red, pending and absent `evol-x-b4-preflight` / `ent-audit-fast` do not block; all three pending together do not
   block; required `ent-audit-pr-gate` and `ci-smoke` pending still block; an unlisted pending check still blocks;
   either new name added to `required_checks` is an invalid policy (exit 3).

## Merge order

The guard reads its policy from the fetched `origin/development`, so the new entries are effective only after this PR
is merged by the Operator by hand (`governance/merge_policy/` and `tests/unit/governance/test_agent_merge_guard.py` are
protected paths).

## Write set (exact)

- `governance/merge_policy/protected_paths.yaml`
- `tests/unit/governance/test_agent_merge_guard.py`
- `governance/tickets/T-IGX-169-A.md`, this plan

## Tests

`uv run pytest tests/unit/governance/test_agent_merge_guard.py -q` GREEN (incl. the new `test_p169_*` cases).

## Acceptance

- With the new policy, a PR whose `evol-x-b4-preflight` or `ent-audit-fast` is pending, red or absent merges through
  `igx_gov merge` when every other check and condition passes; every other non-green check still blocks.
- Stays a draft until its own CI is green.

## Out of scope

`.github/`, GitHub rulesets and settings, `scripts/governance/agent_merge.py`, speeding up either job,
`intergrax/`, `agents/`, `applications/`, any other check, merge.

## Rollback

Revert the implementation commit.
