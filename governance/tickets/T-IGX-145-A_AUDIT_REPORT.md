# T-IGX-145-A - Independent audit of PR 922

- Auditor session: a session started by orchestrator `local_23f3eef8-e67b-47de-89e1-bd03b1c6d0e7` for audits only.
  It did not plan, implement or sign T-IGX-145-A.
- Audited head: `10aa15f802946bf04cb6e56c3ff5e2326cabf2ae` (branch `igx/t-igx-145-a-agent-merge`, merge-base
  `9d814128e`), read in a detached worktree. The PR branch was not edited.
- Date: 2026-12-05.

## Verdict

**FAIL (one blocking finding, small fix).** C2, C3, C5, C6 (draft), C7 and the `--match-head-commit` binding hold
against every probe. But C8 trusts only the `files` list from `gh pr view`. That list stops at 100 files, and the plan
also requires `git diff --name-only origin/development...<sha>`. A PR with more than 100 files can hide a protected
path and still pass the guard (F-1). F-2 to F-4 do not block, but each needs a fix or a recorded decision.

## Checks

| # | Check | Result |
|---|-------|--------|
| 0 | Plan digest unchanged | PASS: `plan_digest.py` gives `e5c41bad6f66821c248d73db072ed15751753dd602fe1f785e8539cf9e5f46c1`; only `db45350e4` touches the plan; `verify_plan_approval.py`: OK |
| 0 | Write set matches the plan | PASS with disclosed extras: `sync_agent_env.py` (it pins the core Autonomy sentence; disclosed in the PR and protected in the policy), `governance/TRUSTED_POLICY_PIN.yaml` (new `role_registry.yaml` hash), and generated adapters `AGENTS.override.md` and `.codex/...` |
| 0 | `.claude/settings.json` not changed | Deviation from plan step 6, in the safe direction: the allow lines are an Operator checklist in the PR body, and `gh pr merge *` stays denied (Bash and PowerShell). The PR touches protected surfaces and is Operator-merged anyway. Until the Operator adds the lines, the guard route needs a permission prompt. Accepted (N-3) |
| D-1 | C1-C8 and the guarded route | PARTIAL: C8 input is incomplete (F-1); "up to date" relies on the ruleset (F-4) |
| D-2 | Squash only | PASS: `merge_command` (`scripts/governance/agent_merge.py:289`) builds `gh pr merge <n> --squash --match-head-commit <head>` with the `Ref:` trailer; no `--admin`, no `--auto` (probe) |
| D-3 | Ruleset checklist | PASS (see below) |
| D-4 | File Exchange PRs | PARTIAL: one `coordination/**/SPEC.md` or `REPORT.md`, File Exchange check green. The role match the plan names (Architect: SPEC, Executor: REPORT) is not checked (F-3) |
| D-5 | Product paths under C1-C8 | PASS: no special case; the `Ref:` ticket, digest, approval block, review binding and session separation all apply |
| A1 | Not its own PR | No author check; the plan does not ask for one (agents share the Operator's token). Ownership is C1 + C4 + C5 on the `Ref:` ticket. `--session` is self-declared (N-4) |
| A2 | Not green or missing checks | PASS: every rollup entry must be SUCCESS, SKIPPED or NEUTRAL; pending CheckRun, pending StatusContext and missing required checks block (probes and tests). The required names match the real rollup of PR 922. NEUTRAL counts as green (N-4) |
| A3 | Not up to date | PARTIAL: `BEHIND` blocks, but GitHub reports `CLEAN` for a branch behind its base unless the ruleset requires up to date (F-4) |
| A4 | No ticket, `Ref:` or approval | PASS: exactly one `Ref:` line, ticket read at the head SHA, digest recomputed from the plan at the head, approval block parsed, delegate differs from implementer, lifecycle post-plan. A review of an ancestor counts only if later commits change only the ticket file |
| A5 | Protected paths | **FAIL** (F-1). Case variants: F-2. Otherwise PASS: C8 runs first and wins over every other result (exit 3), also for mixed File Exchange PRs (probe) |
| A6 | Draft | PASS: `merge` blocks a draft; only `pr-ready` allows it, and it then runs only `gh pr ready` |
| A7 | Non-squash method | PASS: the guard has no other method; raw `gh pr merge` is denied in settings |
| B | Raw `gh pr merge` / `gh api` / push | PARTIAL: `gh pr merge *` is denied; `gh api` merge calls and `git push origin HEAD:development` are not (N-2). The ruleset limits these to squash and green checks, but not to C1/C4/C5/C8 |
| T | TOCTOU | PASS: C1-C8 are evaluated on `headRefOid`, which must equal `--expect-sha` and `git ls-remote`; the merge passes `--match-head-commit` with that SHA, so GitHub refuses a moved head. The ticket and plan are read at that SHA. The policy file is read from the local working tree (N-1) |
| R | English, no AI attribution, `Ref:` trailers | PASS: all three commits carry `Ref: governance/tickets/T-IGX-145-A.md`, no tool attribution |
| T | Tests | One run: `test_agent_merge_guard.py`, `test_claude_surface_unchanged.py` and 11 auditor probes under `.tmp/`: 57 passed. `ruff check` and `ruff format --check` on the 5 touched Python files: clean |

## Findings

### F-1 (blocking, High) - C8 sees at most 100 files

`scripts/governance/agent_merge.py:240` takes the C8 input only from `files` in `gh pr view --json` (`PR_FIELDS`,
`:63`). `gh` requests `files(first: 100)`, so the list is cut at 100 paths and nothing reports the cut. GitHub lists
files in path order. A protected path that sorts late, such as `scripts/governance/agent_merge.py`,
`governance/merge_policy/protected_paths.yaml` or `tests/unit/governance/...`, can sit behind 100 `docs/` files.
The guard then merges a change to the guard or its own policy without the Operator.

Probe `test_p1`: 100 listed docs files and `changedFiles=101` give exit 0, and the guard never runs `git diff`. Plan
C8 requires both inputs: "`gh pr view --json files` (and `git diff --name-only origin/development...<sha>`)".

Recommendation: fetch `development` and take the union of `files` and `git diff --name-only
origin/development...<head>`. Also fail closed when `changedFiles` (add it to `PR_FIELDS`) is larger than the number
of listed files. Add a test with 101 files where the last one is protected.

### F-2 (Medium) - protected paths match case-sensitively on a Windows fleet

`is_protected` (`:115`) uses `startswith` and `fnmatchcase`. `.Claude/settings.json`, `agent-env/Rules/intergrax-core.md`,
`Scripts/hooks/x.py` and `governance/Merge_Policy/protected_paths.yaml` are not protected (probe `test_p4`). GitHub and
Linux CI treat them as new paths. The agents run on Windows checkouts (`core.ignorecase`), where git writes such a path
over the real file in the working tree (git reports "paths have collided"). An agent-merged PR could then change the
always-on rules or the hook and settings files that later agent sessions load. Recommendation: compare
`casefold()` forms in `is_protected`, together with F-1.

### F-3 (Medium) - the File Exchange route skips the role match and session separation

For a one-file `coordination/` PR, `evaluate` (`:270`) checks only the File Exchange check and returns. C1, C4 and C5
are skipped, as planned. But the replacement identity check the plan names for D-4 ("the publishing role matches the
README (Architect: SPEC, Executor: REPORT)") is not implemented, and `check_file_exchange.py` does not check it either.
Any session, including the executor itself, can merge a SPEC (probe `test_p7`). Acceptance stays a separate step, so
the effect is publication, not acceptance. Recommendation: check the role field of the SPEC/REPORT against the merging
session, or record this residual as an accepted D-4 limitation in the ticket.

### F-4 (Medium) - "up to date" is enforced only by the ruleset

C6 accepts `CLEAN` and `HAS_HOOKS` (`:266`). GitHub reports `BEHIND` only when "Require branches to be up to date"
is active; until the Operator applies D-3, a PR whose checks ran on an old base shows `CLEAN` and is merged (probe
`test_p2`). Recommendation: the Operator applies the ruleset before the first live `igx_gov merge`, and the ticket
says so; or the guard adds its own `git merge-base --is-ancestor origin/development <head>` check.

### N-1 (Low) - the policy is read from the local working tree

`run_guard` (`:312`) loads `protected_paths.yaml` from the checkout it runs in. A merging session in a worktree with an
edited copy would use that copy. Recommendation: read it with `git show origin/development:<policy>` after the fetch.

### N-2 (Low, residual) - raw API merge and push routes

`.claude/settings.json` denies `gh pr merge *` and `git push origin development*`, but not `gh api` calls on
`pulls/<n>/merge` or `git push origin HEAD:development`. With the D-3 ruleset these are still limited to squash, green
checks and a PR, but they skip C1, C4, C5 and C8. That is inherent while agents share the Operator's token.
Recommendation for the Operator's settings change: also deny `gh api *merge*` (Bash and PowerShell) and
`git push * *:development*`.

### N-3 (Info) - settings left to the Operator

The implementer did not change `.claude/settings.json`, so plan step 6 is done as an Operator checklist. This matches
the rule that an agent does not widen its own permissions, and the PR is Operator-merged anyway. The checklist lines
are correct; the Operator must also mirror them in `tests/unit/governance/fixtures/team_settings_base.json` and re-pin
`test_claude_surface_unchanged.py`, which the checklist says.

### N-4 (Info) - honour-system inputs

`--session` is any well-formed host id (probe `test_p6`), so C5 holds only if the merging session reports its own id.
NEUTRAL counts as green for required checks (probe `test_p5`). The loader accepts an empty File Exchange check list
(probe `test_p8`), but the policy file is protected. `may_merge: guarded` in `role_registry.yaml` is not checked by the
guard (it cannot map a session to a role). None of these is a bypass the plan excludes.

## D-3 ruleset checklist

Correct and sufficient for the server side. The 9 check names match the check-run names in the rollup of PR 922
(`ticket-governance`, `governance-fast`, `governance-policy-pin`, `ci-smoke`, `boundary-gates`, `held-path-freeze`,
`arch-freeze-manifest-drift`, `enterprise-debt-register`, `ent-audit-pr-gate`). All 9 workflows run on every
`pull_request` without a path filter, so `coordination/` PRs are not blocked. Leaving `validate-file-exchange` out of
the ruleset is right. Squash only, no bypass actors, auto-merge off and "up to date" on close the merge-method, `--auto`
and stale-base routes. The note that direct pushes to `development` stop is correct, including the File Exchange
REPORT_ONLY direct publication.

## Recommendation

Fix F-1 on the PR branch (implementer) with a test, ideally with F-2 in the same commit. Then request a re-audit of
the delta. Decide F-3 (implement or record) and F-4 (ruleset first, or a guard check) at the same time. N-1 to N-4
do not block.

## Re-audit at b7ffb0c30 (2026-12-05)

Same auditor session and procedure. The delta `10aa15f80..b7ffb0c30` is one commit (`agent_merge.py`, its test file,
the PR-workflow skill, `coordination/README.md`, DevOS README), read in a new detached worktree. The PR branch was not
edited.

**Verdict: FAIL (one new blocking finding, one-flag fix).** F-1 to F-4 and N-1 are fixed. But C8 still misses the
old path of a rename (F-5). The first audit missed this too: the gh `files` list had the same gap.

| Check | Result |
|-------|--------|
| Plan digest | PASS: `e5c41bad6f66821c248d73db072ed15751753dd602fe1f785e8539cf9e5f46c1`, plan file not in the delta; `verify_plan_approval.py`: OK |
| F-1 | FIXED: `changed_paths` (`scripts/governance/agent_merge.py:145`) takes the union of `files` and `git diff --name-only origin/development...<head>`, fails closed (exit 125) when the head does not resolve or when `changedFiles` exceeds the resolved paths. Probes: protected path 101 only in the diff gives exit 3; 101 files with a short diff give exit 125; without `changedFiles` the diff still finds `.GITHUB/workflows/x.yml` |
| F-2 | FIXED: `is_protected` (`:125`) compares `casefold()` forms; six case and backslash variants are protected (probes) |
| F-3 | FIXED with a residual: `check_file_exchange_role` (`:161`). A REPORT must name the merging session as `executor_session`, and the verifier must differ (probe: another session is blocked). A SPEC needs `Architect session: <merging session>` in the PR body. That line is self-declared by whoever writes the body (probe), like `--session` (N-4) |
| F-4 | FIXED: `git merge-base --is-ancestor origin/development <head>` after fetching the base (`:321`); behind with `CLEAN` gives exit 2 (probe); a git error fails closed |
| N-1 | FIXED: the policy is read with `git show refs/remotes/origin/development:<policy>` after the fetch; a broken local copy is not read (probe) |
| N-2 | ADDRESSED: the PR body checklist now has deny lines for `gh api *merge*` and `git push * *:development*` (Bash and PowerShell) |
| Attribution | PASS: `Ref: governance/tickets/T-IGX-145-A.md`, no tool attribution |
| Tests | One run: `test_agent_merge_guard.py`, `test_claude_surface_unchanged.py` and 14 auditor probes: 74 passed. `ruff check` and `ruff format --check`: clean |

### F-5 (blocking, High) - a rename out of a protected path is not seen

`changed_paths` runs `git diff --name-only` without `--no-renames`. Rename detection is on by default, so a moved
file is listed only under its new path. GitHub's `files` list also gives only the new path. Probe `test_r9` (a real
git repository): moving `scripts/hooks/pre_push.py` to `docs/pre_push.py` yields only `docs/pre_push.py`, so C8 finds
no protected path. In the same way a PR can move `.claude/settings.json`, a hook or a rule file in
`agent-env/rules/` out of place, and the guard merges it. Moving `.claude/settings.json` away removes the harness deny
list, including the `gh pr merge` deny.

Recommendation: add `--no-renames` to the `git diff` in `changed_paths` (both sides of a rename are then listed; a
deletion is already listed), and add a test with a renamed protected file.

### Remaining notes (non-blocking)

- The SPEC `Architect session:` line and `--session` are self-declared; this cannot be closed while agents share the
  Operator's token. Record it in the ticket as the D-4 residual.

## Re-audit at 1c5aedeac (2026-12-05)

Scoped to F-5. The delta `b7ffb0c30..1c5aedeac` is one commit (`agent_merge.py`, its test file, the ticket), read in a
new detached worktree. The PR branch was not edited.

**Verdict: PASS.** F-5 is fixed, and F-1 to F-4 and N-1 still hold.

| Check | Result |
|-------|--------|
| Plan digest | PASS: `e5c41bad6f66821c248d73db072ed15751753dd602fe1f785e8539cf9e5f46c1`, plan file not in the delta; `verify_plan_approval.py`: OK |
| F-5 | FIXED: `changed_paths` runs `git diff --name-only --no-renames` (`scripts/governance/agent_merge.py:153`), so both paths of a rename are listed. The C4 check on later commits uses `--no-renames` too. Real-git probes: `scripts/hooks/pre_push.py` moved to `docs/` is listed under its old path, and `.claude/settings.json` moved to `docs/` gives exit 3 through `evaluate` |
| F-1 to F-4, N-1 | STILL HOLD: the probes from the previous re-audit pass unchanged (101 files, a short diff fails closed, case variants, behind base, policy from the fetched base, File Exchange role checks) |
| D-4 residual | RECORDED: the ticket has `## Accepted residuals (audit, D-4)`. It records that the SPEC `Architect session:` line and `--session` are self-declared. The ticket change comes after the review and is allowed by C4, because only the ticket file changes |
| Attribution | PASS: `Ref: governance/tickets/T-IGX-145-A.md`, no tool attribution |
| Tests | One run: `test_agent_merge_guard.py`, `test_claude_surface_unchanged.py` and 15 auditor probes: 78 passed. `ruff check` and `ruff format --check`: clean |

Before the merge, the Operator applies the D-3 ruleset and the settings checklist from the PR body. The PR touches
protected surfaces, so it stays Operator-merged.

## Delta check at merge commit 7aee4c0dc (2026-12-05)

Merge of `development` (`03578eab0`, an ancestor of `origin/development`) into the audited head `1c5aedeac`.

**Verdict: PASS.** The merge adds nothing beyond `development` and the audited delta.

- The merge commit differs from its `development` parent in exactly the 19 files of the audited PR.
- Only three paths differ from both parents. In `agent-env/rules/intergrax-core.md` and `AGENTS.override.md`, the
  changed lines against `development` are identical to the audited change.
- In `tests/unit/governance/test_claude_surface_unchanged.py`, the only conflict, the changes are the four
  T-IGX-145-A pins plus one T-IGX-147-A history comment line.
- The core pin `8bed326d95c9d9a149946e93ea43f7187d378f56` equals the blob of `intergrax-core.md` at the merge commit.
- The core rule is 3831 bytes.
- The plan digest is still `e5c41bad6f66821c248d73db072ed15751753dd602fe1f785e8539cf9e5f46c1`.
- One run of `test_claude_surface_unchanged.py`, `test_agent_env_sync.py` and `test_agent_merge_guard.py`: 81 passed.
