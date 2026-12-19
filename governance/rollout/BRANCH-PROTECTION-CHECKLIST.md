# Branch protection checklist (Delivery DevOS)

**Scope:** branch protection of `main` (required status checks) and `development` (no required status checks) — **SERVER** enforcement; not satisfied by repo scripts alone.

## Prerequisites

- `gh auth login` with permission to manage branch protection for the repository.
- Local hooks installed: `uv run python -m scripts.governance.igx_gov bootstrap`.
- Push gate readiness: `uv run python scripts/dev/verify_push_gate_readiness.py`.

## Apply (operator)

```powershell
# From repo root — script path is SSOT
.\scripts\dev\apply_github_branch_protection.ps1
```

The script manages `main` only. Its required checks include at minimum:

- Regression gate / `ci-smoke` (or equivalent smoke job name on default branch workflow)

`governance-fast` (policy registry + governance unit suite) is required on `main` only. On `development` it is informational (T-IGX-157-A): the job runs only on PRs into `main` and after a merge into `development`, and `governance/merge_policy/protected_paths.yaml` lists it under `informational_checks`.

Treat `governance-policy-pin` as **ADVISORY** until explicitly added as a required check.

### `development` (T-IGX-173-A)

Ruleset `Protect development` (26771061) has no required status checks (T-IGX-397-A); it keeps no deletion and no
non-fast-forward. The guarded merge has its own package gate: `governance/merge_policy/protected_paths.yaml`
`required_checks` (`ci-smoke`, `boundary-gates`) must be green, any other non-green check blocks
(`igx_gov merge` C3), and `informational_checks` are reported but do not gate. `governance-fast`,
`evol-x-b4-preflight` and `ent-audit-fast` do not run on PRs into `development`; they run on PRs into `main` and on push
to `development`. `main` (20844442) keeps its own list.

## Verify (mandatory evidence)

```powershell
gh api repos/{owner}/{repo}/branches/main/protection
```

| Outcome | Record |
|---------|--------|
| HTTP 200 + required checks listed | SERVER **PASS** — paste redacted JSON snippet in ticket checkpoint |
| 401/403 or no auth | **EXTERNAL_BLOCKED** — do not claim protection is live |
| 404 | Branch or protection not configured — **BLOCKED** until operator completes step |

## Related

- [`DEVELOPER-QUALITY-PROCESS.md`](../../docs/project/technical/devos/DEVELOPER-QUALITY-PROCESS.md)
- [`DCP-CLOSURE-BACKLOG.md`](../DCP-CLOSURE-BACKLOG.md) wave W7
