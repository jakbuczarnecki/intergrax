# PLAN T-IGX-145-A - Guarded agent merge of own PRs into `development`

Base: `development` @ 9d814128e. Branch: `igx/t-igx-145-a-agent-merge`.
Security-control change: needs Operator approval, a delegate signature from a separate session and an independent
audit before merge. The implementing session never certifies its own work.

## Evidence: what blocks agent merges today (2026-12-05)

| Control | Current text / value | Effect |
|---------|----------------------|--------|
| `agent-env/rules/intergrax-core.md` (Autonomy) | "Merge, force push, integration, GitHub settings: human (escalate)." | Rule forbids any agent merge. |
| `governance/agent-control-plane/role_registry.yaml` | header: orchestrator "no commit, no branch integration, no merge"; `delivery-closure`: "no merge authority"; only Cursor `integrator` may merge (OD-AF-INT A) | No Claude role holds a merge right. |
| `.claude/settings.json` (PR 913, ded6558cc) | allow: `git push [-u] origin *`, `gh pr create *`; deny: `gh pr merge *` (Bash and PowerShell), force push, push to `development` | Harness denies merge; `gh pr ready` is not allowed, so the auto-mode classifier blocks it. |
| `tests/unit/governance/test_claude_surface_unchanged.py` | blob/tree pins for core rule, `igx-autonomy`, `agent-control-plane`, `.claude/settings.json`, `agent-env/agents`; fixture `tests/unit/governance/fixtures/team_settings_base.json` | Any edit above must re-pin here in the same PR, named in this ticket. |
| `agent-env/skills/igx-autonomy/SKILL.md` | lines 34, 66: merge is a forbidden action; orchestrator "may not commit or merge" | Skill escalates every merge. |
| `agent-env/skills/igx-devos-github-pr-workflow/SKILL.md` | "no merge authority"; step 4 "Do not merge" | Skill forbids merge. |
| Memory OD-AF-20 / OD-AF-21a (2026-11-16) | OD-AF-20 let the orchestrator merge docs/ticket-only PRs; OD-AF-21a replaced it: the Operator merges READY PRs by hand, sessions never mark a PR ready themselves | Standing Operator decision this ticket supersedes (needs explicit Operator decision). |
| GitHub ruleset "Protect development" (26771061) | rules: `deletion`, `non_fast_forward` only; bypass list empty; repo allows merge, squash and rebase; no required checks, no PR requirement | Nothing on the server enforces green CI or squash. |

Observations:

- All recent PRs on `development` landed as merge commits ("Merge pull request #919 ..."), not squash.
- Agents use the Operator's own GitHub token, so GitHub cannot tell an agent merge from an Operator merge; required
  approvals cannot be the control. The control is the repo-side merge guard plus server-side required checks.
- `gh pr merge --squash --match-head-commit <sha>` makes GitHub refuse the merge if the head moved after verification;
  this closes the race between "head = pushed SHA" and the merge.
- File Exchange acceptance (`coordination/README.md`, `file_exchange_accept.py`) resolves the REPORT publication commit
  P with `--first-parent`; a squash commit is itself first-parent, so acceptance keeps working (step 7 tests this).

## Merge conditions (all must hold; checked by the guard, in this order)

- **C1 Ticket approved.** `Ref:` ticket of the PR has `Plan digest` equal to the recomputed plan digest, an `Approved:`
  line, `Delegation:` and `Delegate session:` (existing `verify_plan_approval` / `verify_ticket_approvals` logic).
  Lifecycle `plan_approved` or later.
- **C2 Exact head.** `gh pr view --json headRefOid` equals the SHA the agent pushed (`git rev-parse <branch>` and
  `git ls-remote origin refs/heads/<branch>`); the merge passes `--match-head-commit <that sha>`.
- **C3 Green required checks on that SHA.** Every check in the required set (step 6) has conclusion SUCCESS (or
  SKIPPED where the workflow skips by path) on the head SHA; no check pending, failed, cancelled or missing.
- **C4 Independent review PASS.** The ticket's `## Review` section has `Review: PASS @ <sha>` for the head SHA and
  `Reviewer session: local_<id>` different from `Implementer session:` and from the merging session.
- **C5 Merging session is not the implementer.** The merge runs from the orchestrator (or delivery-closure) session;
  its session id is passed to the guard and must differ from `Implementer session:`.
- **C6 Mergeability.** `isDraft=false`, `mergeable=MERGEABLE`, `mergeStateStatus` CLEAN (or BEHIND resolved by a
  re-run: never auto-update the branch), base = `development`.
- **C7 Squash only.** The guard calls `gh pr merge <n> --squash --match-head-commit <sha>` with subject
  `<PR title> (#<n>)` and a body ending in the `Ref: governance/tickets/T-IGX-<NN>-<L>.md` trailer, so the squash
  commit on `development` carries the trailer the ticket-ref gate needs. No `--admin`, no `--auto`.
- **C8 No protected surface.** `gh pr view --json files` (and `git diff --name-only origin/development...<sha>`)
  touches none of: `.claude/settings*.json`, `.claude/hooks/`, `.cursor/hooks*`, `scripts/hooks/`,
  `agent-env/rules/`, `agent-env/agents/`, `agent-env/skills/igx-autonomy/`, `agent-env/skills/igx-run-plan/`,
  `governance/agent-control-plane/`, `governance/TRUSTED_POLICY_PIN.yaml`, `tests/unit/governance/test_claude_surface_unchanged.py`,
  `tests/unit/governance/fixtures/team_settings_base.json`, `.github/`, the merge guard itself and its tests,
  `scripts/governance/igx_gov/`. A hit returns `HUMAN_MERGE_REQUIRED` (exit 3) and the PR goes to the Operator.
  The list lives in one data file `governance/merge_policy/protected_paths.yaml`, which is itself protected.

Any failure: no merge, exit code and reason printed, PR left as is; the agent reports `BLOCKED` with the reason. Never
retry a merge by changing the PR to satisfy the guard without a new review.

## Decision on File Exchange SPEC/REPORT PRs (Operator decision D-4)

Recommendation: agent-mergeable when the PR touches only `coordination/` (one SPEC.md or one REPORT.md), C2, C3, C6,
C7 hold, the `file-exchange` workflow is green on the head, and the publishing role matches the README
(Architect: SPEC, Executor: REPORT). C1/C4 are replaced by the File Exchange identity checks (no product ticket).
Acceptance verdicts (`file_exchange_accept.py`) stay a separate step and are not implied by the merge. Alternative:
keep them Operator-merged (status quo).

## Steps (after Operator approval only)

1. **Merge guard.** New `scripts/governance/agent_merge.py` (pure checks, `gh` and `git` via subprocess, no network
   beyond `gh`), exposed as `uv run python -m scripts.governance.igx_gov merge --pr <n> --session <local_id>
   [--dry-run]`. Exit 0 merged, 2 condition failed, 3 human merge required, 125 tool failure. It also offers
   `igx_gov pr-ready --pr <n>` that runs C1-C6 except the draft check and then `gh pr ready <n>`.
2. **Protected path list.** `governance/merge_policy/protected_paths.yaml` (C8 list above) and its loader.
3. **Core rule.** `agent-env/rules/intergrax-core.md` Autonomy line becomes: "Merge into `development`: only via
   `igx_gov merge` when all its conditions pass; PRs touching protected surfaces, force push, integration and GitHub
   settings: human (escalate)." Stay within the L0 budget.
4. **Role registry.** `role_registry.yaml`: new right `may_merge` (default false); `orchestrator` and
   `delivery-closure`: `may_merge: guarded`, `merge_route: igx_gov merge`; `implementer`, `reviewer`,
   `independent-quality-auditor`: false. Header comments updated. `integrator` (Cursor) unchanged.
5. **Skills.** `igx-autonomy`: merge removed from forbidden actions except protected surfaces; orchestrator closes the
   loop review -> delegate -> `igx_gov pr-ready` -> `igx_gov merge`. `igx-devos-github-pr-workflow`: replace "no merge
   authority" with the guarded route and the C1-C8 checklist. Regenerate adapters with
   `uv run python scripts/governance/sync_agent_env.py`.
6. **Settings.** `.claude/settings.json`: allow `Bash(uv run python -m scripts.governance.igx_gov merge *)`,
   `Bash(uv run python -m scripts.governance.igx_gov pr-ready *)` and the PowerShell equivalents; keep `gh pr merge *`
   denied, so `--admin` and `--auto` stay unreachable and a merge only goes through the guard. Mirror in `tests/unit/governance/fixtures/team_settings_base.json`.
7. **Tests.** New `tests/unit/governance/test_agent_merge_guard.py` (stubbed `gh`/`git` runner, no network): one case
   per condition C1-C8 failing, all-pass case builds exactly `gh pr merge <n> --squash --match-head-commit <sha>` with
   the `Ref:` trailer in the body, protected-path hit returns 3, reviewer session = implementer session fails,
   merging session = implementer fails, draft fails, pending check fails, File Exchange coordination-only path
   (if D-4 = yes). A test that the squash first-parent commit resolves as P in `file_exchange_accept` (existing
   fixture style). Re-pin `test_claude_surface_unchanged.py` for core rule, `agent-control-plane`, `igx-autonomy`,
   `.claude/settings.json`, naming T-IGX-145-A in each pin comment.
8. **Docs.** One paragraph in `docs/project/technical/devos/README.md` (merge route) and a line in
   `coordination/README.md` if D-4 = yes.

## Write set (implementation, after approval)

`scripts/governance/agent_merge.py`, `scripts/governance/igx_gov/cli.py`, `governance/merge_policy/protected_paths.yaml`,
`agent-env/rules/intergrax-core.md`, `governance/agent-control-plane/role_registry.yaml`,
`agent-env/skills/igx-autonomy/SKILL.md`, `agent-env/skills/igx-devos-github-pr-workflow/SKILL.md`, generated adapters
under `.claude/` and `.cursor/` from `sync_agent_env.py`, `.claude/settings.json`,
`tests/unit/governance/fixtures/team_settings_base.json`, `tests/unit/governance/test_claude_surface_unchanged.py`,
`tests/unit/governance/test_agent_merge_guard.py`, `docs/project/technical/devos/README.md`, `coordination/README.md`
(D-4 only), this ticket and plan. This PR itself touches protected surfaces, so it is Operator-merged (C8 applies to it).

## GitHub settings the Operator applies by hand (agents never change GitHub settings)

On ruleset "Protect development" (id 26771061), keep `deletion` and `non_fast_forward`, bypass list empty, and add:

- **Require a pull request before merging:** required approvals 0 (agents share the Operator's account), dismiss stale
  approvals off, allowed merge methods: **Squash** only.
- **Require status checks to pass:** `ticket-governance`, `Regression gate / governance-fast`,
  `Regression gate / governance-policy-pin`, `Regression gate / ci-smoke`, `boundary-gates`, `held-path-freeze`,
  `arch-freeze-manifest-drift`, `enterprise-debt-register`, `Enterprise audit (ENT-AUDIT-X) / ent-audit-pr-gate`
  (exact names to be confirmed in the ruleset picker); "Require branches to be up to date before merging" on.
- **Block force pushes** (already), **no bypass actors**.
- Repository setting "Allow auto-merge" stays off.

Consequence to weigh (D-3): requiring a PR on `development` stops direct fast-forward pushes, including the File
Exchange report-only publication route in `coordination/README.md`; those then go through PRs too.

## Verification

`uv run pytest tests/unit/governance/test_agent_merge_guard.py tests/unit/governance/test_claude_surface_unchanged.py -q`
(one run); `uv run python -m scripts.governance.igx_gov ticket`. No heavy or long suites. First live use: one
low-risk docs PR merged by `igx_gov merge --dry-run`, then for real, observed by the Operator.
