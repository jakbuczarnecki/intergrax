# PLAN T-IGX-173-A - lean CI for PRs into `development`

Base: `development` @ 664380ea6. Branch: `igx/t-igx-173-a-dev-ci-lean`. The GitHub ruleset change is done by the
Operator by hand; `main` (ruleset 20844442) is not touched.

## Why

Parallel sessions wait on each other when merging into `development`. Measured on PRs #956-#962: the eight required
checks take 20-90 s each and run in parallel (~1.5 min wall clock). The waits come from:

1. Ruleset `Protect development` (26771061) has `strict_required_status_checks_policy: true`: every merge makes all
   other open PRs out of date, so each must update its branch and rerun CI. `main` has it off.
2. Every PR into `development` also runs `ent-audit-fast` (12-17 min), `evol-x-b4-preflight` (7-10 min) and
   `governance-fast` (4-6 min). They are informational for agent merges (T-IGX-157-A, T-IGX-169-A) but fill the
   runner pool and are rerun on every branch update.

## Design

1. Operator (GitHub UI, not in this PR): ruleset 26771061 - turn off "Require branches to be up to date before
   merging" and keep exactly `ticket-governance`, `ci-smoke`, `boundary-gates` as required checks.
2. `governance/merge_policy/protected_paths.yaml`: `required_checks` mirrors the new `development` list (three
   entries). The other fast jobs still run on every PR and still block C3 while pending or red (fail-closed C3 is
   unchanged); they are only no longer required to have run. `informational_checks` and `expected_red` unchanged.
3. `.github/workflows/unit-tests.yml`: `governance-fast` and `evol-x-b4-preflight` run on `pull_request` only when
   `github.base_ref == 'main'`; push to `main`/`development` unchanged (post-merge signal).
4. `.github/workflows/enterprise-audit.yml`: `ent-audit-fast` gets
   `if: github.event_name != 'pull_request' || github.base_ref == 'main'`; push (path-filtered) and dispatch
   unchanged. `ent-audit-pr-gate` unchanged.
5. Docs: `governance/rollout/BRANCH-PROTECTION-CHECKLIST.md`, `docs/project/technical/devos/CI-TIER-MAP.md`.

A skipped job reports SKIPPED, which GitHub and C3 treat as green, so no check is left "never reported".

## Write set (exact)

- `governance/merge_policy/protected_paths.yaml`
- `.github/workflows/unit-tests.yml`
- `.github/workflows/enterprise-audit.yml`
- `governance/rollout/BRANCH-PROTECTION-CHECKLIST.md`
- `docs/project/technical/devos/CI-TIER-MAP.md`
- `tests/unit/governance/test_agent_merge_guard.py` (the `test_p169_required_check_still_blocks_when_pending`
  parameter `ent-audit-pr-gate` is no longer required; replaced by `boundary-gates`)
- `governance/tickets/T-IGX-173-A.md`, this plan

## Tests

One `uv run pytest tests/unit/governance/test_agent_merge_guard.py -q`, plus
`uv run python scripts/governance/verify_trusted_policy_pin.py`. On the PR: the three jobs above report SKIPPED.

## Acceptance

- A PR into `development` runs no job longer than `ci-smoke`; `igx_gov merge` needs only the three required checks
  to have run, every present non-green check still blocks.
- PRs into `main` and pushes to `development` still run all three slow jobs.

## Out of scope

GitHub settings (Operator), `main` protection, `scripts/governance/agent_merge.py`, the OD-ENT-02 verifier
`scripts/governance/verify_ent_audit_branch_protection.py` (it already does not match the live ruleset),
`intergrax/`, `agents/`, `applications/`, merge (protected paths: Operator).
