# AFS-W4E-03 (S06): boundary-gates enforcement record

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (AF-SPEC-C3).
Predecessor: `AFS_W4E_01_ENFORCEMENT_RECORD.md` (same directory) (PR #2130).

Status: PREPARED. The dry-run outputs and the main-PR trial are placeholders until the orchestrator and the owner run them.

## 1. Enforcement on `development` (from code)

- `governance/merge_policy/protected_paths.yaml`, key `required_checks`: `Regression gate / ci-smoke` and `boundary-gates / boundary-gates`.
  The guard in `scripts/governance/agent_merge.py` loads that key (`required_checks`, around line 345) and requires every listed check to be
  SUCCESS, SKIPPED or NEUTRAL on the exact head SHA of the PR (around line 2018).
- `.github/workflows/boundary-gates.yml`: workflow and job are both named `boundary-gates`. It has no `paths:` filter and no job-level `if:`,
  so it always reports on a pull request and can be required without the never-reported hazard.
- The programmatic guard is the only enforcement on `development`: the `development` ruleset does not list `boundary-gates` as a GitHub status check
  (the policy comment says `development` has no required status checks on GitHub).
- `main` is protected by the `Protect main` ruleset (id 20844442), which does not yet require `boundary-gates` (section 3).

### The five tier-boundary scripts (all run by the workflow)

1. `scripts/maintenance/check_intergrax_no_applications_imports.py`
2. `scripts/maintenance/check_agents_no_tier3_imports.py`
3. `scripts/maintenance/check_agents_vendor_imports.py`
4. `scripts/maintenance/check_agent_registry_bypass.py`
5. `scripts/maintenance/check_integration_vendor_imports.py`

The workflow then runs the PT-G01 pytest gate set (10 files).

## 2. Probe plan (guard on `development`)

- Probe branch: `afs-w4e-03/seed-probe`, based on FCS `65f08e048`, one commit. It is never integrated and never targets `main` or `development` for integration.
- Seeded violation: new file `intergrax/contracts/_afs_w4e_03_seed_probe.py` containing `import applications`
  (Tier-0 importing Tier-3). The detecting script is `check_intergrax_no_applications_imports.py` (the production scan of `intergrax/`
  rejects the top-level `applications` package).
- Local result: see section 5.

Orchestrator steps (the dry run is run only by the orchestrator):

1. Push the probe branch and open a probe PR with base `development` (placeholder: PR #`<probe-dev-pr>`, head sha `<probe-sha>`).
2. Wait for `boundary-gates / boundary-gates` to report FAILURE on `<probe-sha>`.
3. Run `igx_gov publish-run --pr <probe-dev-pr> --sha <probe-sha> --dry-run`.
4. Expected: refusal naming `boundary-gates / boundary-gates` as not green; non-zero exit.
5. Close the probe PR without integrating; delete the remote probe branch.

Dry-run output (placeholder):

```text
<paste publish-run --dry-run output here: exit code, refusal reason, check name>
```

## 3. Drafted ruleset change (owner-reserved; not applied)

Current `Protect main` required checks (read-only via `gh api repos/jakbuczarnecki/intergrax/rulesets/20844442`):
`ci-smoke`, `governance-fast`, `governance-policy-pin`. Enforcement `active`, target `refs/heads/main`, no bypass actors.

Change: add the required check context `boundary-gates` (the job name, same convention as the existing contexts).
The PUT replaces the whole `rules` array, so it carries every existing rule unchanged. Run as the repository owner:

```bash
gh api -X PUT repos/jakbuczarnecki/intergrax/rulesets/20844442 --input - <<'JSON'
{
  "name": "Protect main",
  "target": "branch",
  "enforcement": "active",
  "conditions": {"ref_name": {"include": ["refs/heads/main"], "exclude": []}},
  "bypass_actors": [],
  "rules": [
    {"type": "deletion"},
    {"type": "non_fast_forward"},
    {"type": "pull_request", "parameters": {
      "required_approving_review_count": 0,
      "dismiss_stale_reviews_on_push": false,
      "required_reviewers": [],
      "require_code_owner_review": false,
      "require_last_push_approval": false,
      "required_review_thread_resolution": false,
      "require_extra_approval_for_unattributed_changes": true,
      "allowed_merge_methods": ["merge", "squash", "rebase"]
    }},
    {"type": "required_status_checks", "parameters": {
      "strict_required_status_checks_policy": false,
      "do_not_enforce_on_create": false,
      "required_status_checks": [
        {"context": "ci-smoke"},
        {"context": "governance-fast"},
        {"context": "governance-policy-pin"},
        {"context": "boundary-gates"}
      ]
    }}
  ]
}
JSON
```

Verification after the change (read-only):
`gh api repos/jakbuczarnecki/intergrax/rulesets/20844442 --jq '.rules[] | select(.type=="required_status_checks") | .parameters.required_status_checks[].context'`
must list `boundary-gates`. Rollback: repeat the PUT without the `boundary-gates` entry.

Owner confirmation (placeholder): `<owner, date, ruleset updated_at>`.

## 4. Main-PR trial plan (after the ruleset is active)

1. Open a probe PR with head `afs-w4e-03/seed-probe` and base `main` (placeholder: PR #`<probe-main-pr>`, head sha `<probe-sha>`).
2. `boundary-gates` fails on the seeded import; the PR shows the required check as failing and merging is blocked by GitHub.
3. Record the PR merge-state (for example `gh pr view <n> --json mergeStateStatus,statusCheckRollup`): expected `BLOCKED`.
4. Close the PR without merging and delete the probe branch.

Evidence (placeholder):

```text
<paste mergeStateStatus, boundary-gates conclusion, GitHub block message>
```

## 5. Local evidence

- Probe sha: `c25bf9cc959c7eb0e57acf5022ce5faffc768d81`; probe is FCS `65f08e048` plus one file.
- `python scripts/maintenance/check_intergrax_no_applications_imports.py` on the probe: exit 1, "Lower layers must not import applications/ or intergrax.applications: intergrax/contracts/_afs_w4e_03_seed_probe.py (imports top-level `applications`)".

## 6. Acceptance mapping

| Criterion | Evidence | State |
|---|---|---|
| Seeded violation refused by the guard on `development` | section 2 | pending dry run |
| Blocked by GitHub on a PR to `main` after the ruleset change | sections 3 and 4 | pending owner change and trial |
| Evidence record published | this file | prepared |
