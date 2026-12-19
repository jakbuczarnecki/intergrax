# PLAN T-IGX-157-A - governance-fast informational for `development`, required for `main`

Base: `development` @ 56df0c42f. Branch: `igx/t-igx-157-a-gf-informational`. Repo side only; the GitHub ruleset change
(`Protect development`, id 26771061: remove `governance-fast` from the required checks) is done by the Operator by hand.
`main` (ruleset 20844442) keeps requiring it. No `.github/` change, no GitHub setting change.

## Why

`Regression gate / governance-fast` (`tests/unit/governance/`, median 11 min) sets the wait of every PR into
`development`. The Operator wants it required for `main` only. The job keeps running on every PR. Without a repo-side
change, agents would still wait: `agent_merge.py` C3 requires it in `required_checks`, and C3 also blocks on any
pending or red check present in the rollup; `igx_integrator.py` lists it in the mandatory docs profile and blocks on
any pending check.

## Design

The guard (`igx_gov merge`) only merges into `development` (C6), so its `required_checks` is the `development` list.
`main` is guarded by its own ruleset and is not touched by any script here, so no target-branch switch is added.

1. `governance/merge_policy/protected_paths.yaml`: remove `Regression gate / governance-fast` from `required_checks`;
   add `informational_checks: [Regression gate / governance-fast]` (exact `<workflow> / <job>` names).
2. `scripts/governance/agent_merge.py`: `Policy.informational_checks`; `load_policy` rejects a non-list, a non-string
   entry or an overlap with `required_checks` (invalid policy, exit 3); `check_rollup` skips an informational entry
   whatever its state (pending, red, missing). Fail-closed parts are unchanged: every other non-green check blocks,
   every `required_checks` entry must have run, and an entry that is also required is never skipped. The
   `expected_red` mechanism stays unchanged and eligible only for `governance-fast`; it is dormant while the check is
   informational and works again the moment the check is moved back into `required_checks`.
3. `scripts/cursor/igx_integrator.py`: remove `governance-fast` from `DOC_CI_PROFILE`; new `DOC_CI_INFORMATIONAL`;
   `qualify_ci` skips it for `kind == "docs"` (target `development`) only. `kind == "product"` (target
   `arch-freeze/rw-train`, ruleset not known here) keeps blocking on it.
4. Docs: `docs/project/technical/devos/README.md`, `CI-TIER-MAP.md`, `DEVELOPER-QUALITY-PROCESS.md`,
   `governance/rollout/BRANCH-PROTECTION-CHECKLIST.md` state the new split.
5. Tests: `test_agent_merge_guard.py` (helper `fast_required()` keeps the expected-red cases on the old shape; new
   cases: red, pending and missing `governance-fast` do not block; other required and other non-required red checks
   still block; required-again `governance-fast` blocks red and missing; invalid `informational_checks` is exit 3),
   `test_cursor_integrator.py` (docs profile ignores `governance-fast`, other pending or red still blocks, product
   kind still blocks on it).

## Merge order

The guard reads its policy from the fetched `origin/development`, so the new list is effective only after this PR is
merged (Operator, by hand: `governance/merge_policy/` and `scripts/governance/agent_merge.py` are protected paths, and
`scripts/` is outside `agent_mergeable`). The Operator ruleset edit and this merge are independent; until both are done
the old behaviour holds. Pins: `TRUSTED_POLICY_PIN.yaml` and `test_claude_surface_unchanged.py` do not cover any file
in the write set (verified by running them).

## Write set (exact)

- `governance/merge_policy/protected_paths.yaml`
- `scripts/governance/agent_merge.py`
- `scripts/cursor/igx_integrator.py`
- `tests/unit/governance/test_agent_merge_guard.py`
- `tests/unit/governance/test_cursor_integrator.py`
- `docs/project/technical/devos/README.md`
- `docs/project/technical/devos/CI-TIER-MAP.md`
- `docs/project/technical/devos/DEVELOPER-QUALITY-PROCESS.md`
- `governance/rollout/BRANCH-PROTECTION-CHECKLIST.md`
- `governance/tickets/T-IGX-157-A.md`, this plan

## Tests

| Test | Expectation |
|------|-------------|
| `tests/unit/governance/test_agent_merge_guard.py` | GREEN, incl. the new `test_p157_*` cases |
| `tests/unit/governance/test_cursor_integrator.py` | GREEN, incl. the three new docs/product cases |
| `tests/unit/governance/test_claude_surface_unchanged.py`, the trusted policy pin tests | GREEN, no re-pin |

Verification: one `uv run pytest` with those paths, then `uv run python -m scripts.governance.igx_gov ticket`.

## Acceptance

- With the new policy, a PR whose `governance-fast` is pending, red or absent merges through `igx_gov merge` when
  every other check and condition passes; every other red or pending check still blocks.
- `governance-fast` can be moved back to `required_checks` (policy edit only) and then blocks again, with
  `expected_red` working as before.
- Protected paths: the PR is Operator-merged. Stays a draft until the commands above pass.

## Out of scope

`.github/`, GitHub rulesets and settings, speeding up `governance-fast` itself (T-IGX-156-A), `intergrax/`,
`agents/`, `applications/`, `main` branch protection, any other check.

## Rollback

Revert the implementation commit; the Operator re-adds the check to the ruleset.
