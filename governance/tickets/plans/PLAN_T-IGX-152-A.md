# PLAN T-IGX-152-A | Package A: common execution environment (guarded merge default-deny, expected-red, identity)

## Purpose

Close the open execution-environment defects left after PR #922 (T-IGX-145-A) so that one authorized task can be
taken from plan to merged result by the canonical contract, without new grammar, subsystem, checker, scheduler,
registry, policy layer or dispatcher. Every change lands in an existing file. IIAC and G6 stay mandatory; SDD is not
a dependency; K6/K7 are not activated; no new enrollment. The Cursor Direct Execution route is kept.

## Baseline (verified 2026-12-05)

- `origin/development` = `0dfd6bb374faab5e19d30c70e404588081e59c74` (tree `15a3d2f5f`); #922 `6f7c48db6`, #927
  `3e938fff3`, #896 `0dfd6bb37` are ancestors. Open PRs: only #866 (`development` -> `main` sync).
- GitHub: ruleset "Protect development" (26771061): `deletion` + `non_fast_forward`, `bypass_actors: []`, no
  required checks, no PR rule. No classic branch protection. Repo merge methods: merge, squash and rebase enabled.
- CI on `0dfd6bb37`: all push/PR checks green except `ticket-governance`, which is run 47514169118 of PR #866
  (base `main`, range `main..development`, 54 legacy tickets). Not a `development` defect; no CI hotfix needed.
- #922 as merged already: reads the policy from fetched `origin/development`; C8 case-insensitive; rename counts
  both paths (`--no-renames`); `changedFiles` cap fail-closed; merge body already carries `Ref: <ticket>`.
- Still open: denylist (C-09 b); self-declared `--session` (C-09 c); script-only required checks (C-09 d); C3 refuses
  every red (F02); C7 squash only (Q1); guard runs from the working copy (F03); no post-merge check; push gaps (C-05).
- Hooks: `.claude/settings.json` registers `igx_bash_guard.py` for matcher `Bash` only; the inline runner exits 0
  when the guard file is missing (`p and (...)`); `igx_hooklib.disabled()` (`IGX_HOOKS=off`) skips the whole guard;
  `main()` returns 0 for any `tool_name` other than `Bash`.
- Session ids: `ticket_approval._SESSION_ID` and `agent_merge.SESSION_RE` accept `(local|cloud|remote)_<uuid>`; the
  hook payload `session_id` is the bare CLI uuid. The desktop record
  `%APPDATA%/Claude/claude-code-sessions/<a>/<b>/local_<uuid>.json` holds `sessionId: local_<uuid>` and a different
  `cliSessionId: <uuid>` (checked on this machine); the two uuids are not equal.
- `role_registry.yaml`: `may_merge: guarded` + `merge_route: igx_gov merge` on roles `orchestrator` and
  `delivery-closure`; no other role has `may_merge`.
- `agent_merge.py` imports `scripts.governance.plan_digest`, `scripts.governance.ticket_approval`; `igx_gov/cli.py`
  imports `agent_merge`; the new ticket rule adds `verify_plan_approval.py`, `verify_ticket_lifecycle.py`.
- L0 always-on (`sync_agent_env.py` `L0_MAX_BYTES` 8192): CLAUDE.md 1046 + AGENTS.md 2925 + core 3831 +
  english-only 380 = 8182 B. Any core edit is net <= 0 bytes.
- `unit-tests.yml` (`name: Regression gate`): push trigger ignores `docs/**` and `**/*.md`, so a docs-only merge gets
  no push run; `pull_request` has no path filter. `ticket-governance` runs on `pull_request` only. `ci-smoke` produces
  no JUnit; it is a non-JUnit check (never expected-red).

## Findings closed

C-03 (guarded merge; merge escalates only on exit 3), C-05 (section Guard), C-09 a (C4 head-bound, AT-A04), C-09 b
(default-deny allowlist, ticket rule), C-09 c (session binding, section Guard), C-09 d (section GitHub settings), C-09 e
(C2/C3 refuse pending or missing checks on the head SHA), rev. 3 F02 (expected-red), rev. 3 F03 (self-check), audit
F3 (push to `development` denied; commit right = named Implementer session), F4 (POLICY-HIERARCHY source classes;
layer A over B; B narrows only), F7 (two ineffective attempts per cause, then name the blocker), F8 (`igx-run-plan`
matches `.cursor/hooks.json`).

Not adopted: audit F5 (`Approved-by-roadmap` grammar; Operator A04); audit F6 (review verdict in a PR comment);
audit RETIRE of the Cursor direct route (Operator A07, rev. 3 F04); audit D6 "IIAC optional" (A08). No squash ban.

## Write set (exact; all exist at `0dfd6bb37`)

1. `governance/merge_policy/protected_paths.yaml`; 2. `scripts/governance/agent_merge.py`;
3. `scripts/hooks/igx_bash_guard.py`; 4. `.claude/settings.json`; 5. `governance/agent-control-plane/role_registry.yaml`
6. `governance/TRUSTED_POLICY_PIN.yaml` (re-pin `role_registry.yaml` only, by `verify_trusted_policy_pin.py --write-pin`)
7. `agent-env/skills/igx-autonomy/SKILL.md`, `agent-env/skills/igx-run-plan/SKILL.md`; 8. `agent-env/rules/intergrax-core.md`
9. `governance/POLICY-HIERARCHY.md`; 10. `docs/project/technical/devos/README.md`
11. Generated adapters, only as emitted by `sync_agent_env.py` (expected: `.claude/skills/igx-autonomy/SKILL.md`,
    `.claude/skills/igx-run-plan/SKILL.md`, `.cursor/rules/intergrax-core.mdc`); never hand-edited
12. Tests: `tests/unit/governance/test_agent_merge_guard.py`, `tests/unit/governance/test_claude_surface_unchanged.py`,
    `tests/unit/governance/fixtures/team_settings_base.json`, `tests/unit/governance/test_bash_guard.py`
13. `governance/tickets/T-IGX-152-A.md`, `governance/tickets/plans/PLAN_T-IGX-152-A.md`

## Behaviour per file

- **protected_paths.yaml** (patterns case-folded, `fnmatchcase`, `*` crosses `/`):
  - `agent_mergeable:` (default deny): `intergrax/`, `agents/`, `applications/`, `tests/`, `docs/`,
    `coordination/*/SPEC.md`, `coordination/*/REPORT.md`, `governance/tickets/T-IGX-*.md`,
    `governance/tickets/plans/PLAN_T-IGX-*.md` (tickets under the approval-block rule).
  - `never_agent_mergeable:` (wins over the allowlist): `tests/unit/governance/`, `**/conftest.py` and `conftest.py`,
    `docs/*delegation*`, `docs/*decision_register*`, `docs/*/operator_decisions/*`, `docs/*authorization_record*`,
    `docs/project/technical/devos/`, `docs/project/technical/guides/agent_*.md`,
    `docs/project/technical/guides/cursor_token_setup.md`, `docs/project/technical/guides/enterprise_quality_workflow.md`,
    `docs/project/maintainers/bootstrap/`, `governance/POLICY-HIERARCHY.md`. Everything outside `agent_mergeable`
    (`AGENTS.md`, `CLAUDE.md`, `.cursor/`, `.claude/`, `.codex/`, `.githooks/`, `.github/`, `scripts/`,
    `agent-env/`, `pyproject.toml`, `uv.lock`, `governance/` other than tickets) is denied by default.
    Delegation globs verified to cover every tracked record at `0dfd6bb37` (`DELEGATION_RECORD_*`,
    `*SIGNING_DELEGATION*`, `IIAC_OD_DELEGATION_*`, `operator_decisions/DELEGATION-*`, `delegations.jsonl`).
  - `protected_paths:` kept; `required_checks` unchanged (policy names); new `expected_red: []`, entry fields:
    `check`, `node_ids` (exact pytest node IDs), `stage` (W0..W8), `rung`, `expires` (ISO date, UTC),
    `register_ref` (`known_red_register.v1.json` row id, cited reference only, not read for the decision).
- **agent_merge.py**:
  - C8: every changed path (old and new side of rename/delete, case-folded) must match `agent_mergeable` and no
    `never_agent_mergeable` pattern; any other path, an incomplete or capped file list, or an unreadable policy ->
    exit 3 (`HUMAN_MERGE_REQUIRED`).
  - Ticket rule: protected ticket fields are `Approved:`, `Delegation:`, `Delegate session:`, `Implementer session:`
    and the whole `## Review` section (`Review:`, `Reviewer session:`). A change to any of them in a ticket other than
    the PR's own `Ref:` ticket -> exit 3. The own ticket must validate with `ticket_approval`, `verify_plan_approval`,
    `verify_ticket_lifecycle`; its delegation is valid when the record's `@sha` is an ancestor of the fetched
    `origin/development` and the record file at that sha names the ticket (`record_names_ticket`).
  - C3 expected-red: a non-green required check passes only when check name and the exact set of failing node IDs
    equal one `expected_red` entry read from `origin/development`, `today(UTC) <= expires`, and the node IDs come
    from the CI JUnit artifact of the exact head SHA. Refuse on: no entry, entry only in the PR, missing artifact,
    SHA mismatch, extra failing node, expired entry, non-JUnit check (`ticket-governance`, `ci-smoke`).
  - Up-to-date: before merging, `origin/development` (fetched) must be an ancestor of the head SHA; else refuse
    (exit 2, BLOCK_PUBLICATION: update the branch).
  - C7: `gh pr merge --merge --match-head-commit <head> --subject ... --body ...` when the PR's `Ref:` ticket is named
    in `AF_EXECUTION_AUTHORIZATION_RECORD.md` at `origin/development`; `--squash` otherwise. Both bodies end with
    `Ref: <ticket>` (same body builder as today).
  - Post-merge: fetch; T = `gh pr view --json mergeCommit` oid; B = pre-merge `origin/development`; H = head.
    Merge commit: parents of T == (B, H) and tree(T) == tree(H). Squash: parent of T == B and tree(T) == tree(H).
    Up-to-date gives integrated tree == tested head tree, so the PR-head checks are the evidence for T (a docs-only
    merge has no push run). Any mismatch -> STOP_EXECUTION (ESCALATION), report T.
  - Self-check (both here and in the guard): refuse with exit 3 when the working-copy blob of any of
    `scripts/governance/agent_merge.py`, `scripts/governance/igx_gov/*.py`, `ticket_approval.py`, `plan_digest.py`,
    `verify_plan_approval.py`, `verify_ticket_lifecycle.py`, `scripts/hooks/igx_bash_guard.py`,
    `scripts/hooks/igx_hooklib.py`, `governance/merge_policy/protected_paths.yaml`,
    `governance/agent-control-plane/role_registry.yaml` differs from `origin/development` (`git hash-object` vs
    `git rev-parse origin/development:<path>`). A modified copy can skip its own check; the guard-side check covers a
    modified `agent_merge.py`, not a modified guard. Authoritative controls are the server ruleset and the fact that
    all these files are never agent-mergeable (Operator-merged only).
- **igx_bash_guard.py** (section Guard).
- **.claude/settings.json**: guard matcher `Bash|PowerShell`; inline runner: guard file missing -> read payload, exit 2
  (block) when the command contains `igx_gov` with `merge`, or `agent_merge`; other commands unchanged. Allow only
  `Bash(uv run python -m scripts.governance.igx_gov merge *)`; deny `PowerShell(*igx_gov merge*)`,
  `PowerShell(*agent_merge*)`, and globs `*:development*`, `*:refs/heads/development*`, `*refs/heads/development*`,
  `--no-verify`, `gh api *-X PUT*`, `-XPUT`, `--method PUT`, `--method=PUT`, `*mergePullRequest*` for Bash and
  PowerShell. All existing denials kept.
- **role_registry.yaml**: `implementer` description states the commit right holds only for the session the ticket
  names as `Implementer session`; orchestrator keeps `may_commit: false`, gets no self-certification. No new field. Merge-eligible = roles with `may_merge: guarded`
  (`orchestrator`, `delivery-closure`); the merging session must differ from the ticket's Implementer and Reviewer
  sessions (C5). The hook cannot see the role; role eligibility is a registry rule plus C5, not a hook check.
- **igx-autonomy SKILL**: two ineffective attempts per cause, then name the blocker and continue unblocked tasks;
  BLOCK_PUBLICATION (guard refuses; fix within mandate) vs STOP_EXECUTION (ESCALATION); merge is not an escalation
  unless exit 3; shared GitHub token note (below).
- **igx-run-plan SKILL**: Cursor stop hook = `scripts/hooks/igx_sdd_cursor_stop.cmd` with `loop_limit: 5` (today the
  text says `loop_limit: null`).
- **intergrax-core.md**: Autonomy merge/commit line replaced in place (named-implementer commit, guarded merge,
  protected = human); net byte change <= 0.
- **POLICY-HIERARCHY.md**: section `## Policy source classes`: product / authorization / procedure; layer A
  (`agent-env/`, `governance/agent-control-plane/`, `governance/merge_policy/`, settings, hooks) over layer B
  (tickets, plans, SPEC); B may narrow, never widen.
- **devos/README.md**: roadmap neutrality standard (roadmaps carry product scope, requirements, dependencies,
  acceptance, quality; procedure in canonical sources; authority in authorization records); lessons #925, #927.

## Guard (igx_bash_guard.py)

Runs for `tool_name` `Bash` and `PowerShell`. The checks below run before `lib.disabled()`; `IGX_HOOKS=off` disables
only the dump checks. Commands are split on `;`, `&&`, `||`, `|` and parsed with `shlex`.
- Merge binding: a command invoking `igx_gov merge` or `agent_merge` (module or path) is allowed only when `--session`
  is `local_<uuid>`, the file `%APPDATA%/Claude/claude-code-sessions/*/*/<--session>.json` exists and its
  `cliSessionId` equals the payload `session_id`, and the self-check passes. `cloud_`/`remote_` ids, no record, an
  unreadable record or a mismatch -> deny (the merge goes to the Operator). The desktop record layout is not a stable
  API; a format change fails closed.
- Push: deny `--no-verify`, `--all`, `--mirror`, and any refspec whose destination (text after `:`, else the whole
  refspec; leading `+` and `refs/heads/` stripped, case-folded) is `development`; with no refspec, deny when the
  current branch in `cwd` is `development`.
- `gh pr merge` -> deny. `gh api`: deny when the method is PUT (`-X PUT`, `-XPUT`, `--method PUT`, `--method=PUT`)
  and the path matches `pulls/<n>/merge`, or the call is `graphql` and the query text contains `mergePullRequest`
  or `enablePullRequestAutoMerge`.

Commit right: AT-A02 is a registry/document assertion, not a hook check. A hook binding of every `git commit` would
need the desktop record on each commit and would block subagent commits; the merge-time C1/C4/C5 checks already bind
the merged result to the named Implementer, Reviewer and merging sessions.

Shared token: GitHub cannot tell the Operator from an agent (one login). Reviewer identity is process-attested.

## Acceptance tests (unit; positive and negative)

| ID | Case | Expected |
|---|---|---|
| AT-A01 | ticket with valid delegation, PR files inside plan write set / ticket not named or write set exceeded | accepted / refused |
| AT-A02 | registry: `implementer` `may_commit: true` and description names `Implementer session`; `orchestrator` `may_commit: false`; core line present | assert |
| AT-A03 | `gh pr create` on own branch | allowed |
| AT-A04 | review PASS at head S / review at older SHA after a new commit | C4 pass / refuse |
| AT-A05 | allowlisted PR, green checks, up to date, independent merger, head S | merge, exit 0 |
| AT-A06 | ticket not in record / merger = implementer or reviewer / draft | refuse |
| AT-A07 | each class: `AGENTS.md`, `CLAUDE.md`, `.cursor/rules/x`, `.githooks/x`, `scripts/ci/x`, `pyproject.toml`, `ticket_approval.py`, POLICY-HIERARCHY, `DELEGATION_RECORD_T-IGX-120-A.md`, `ARCH_FREEZE_OPERATOR_DECISION_REGISTER.md`, `AF_EXECUTION_AUTHORIZATION_RECORD.md`, `operator_decisions/DELEGATION-T-IGX-071-A-INT.md`, `tests/conftest.py`, `tests/unit/x/conftest.py`, `devos/PARALLEL-EXECUTION.md`, `devos/INDEPENDENT-REVIEW-HANDOFF.md`, `devos/README.md`, `guides/AGENT_INSTRUCTIONS.md`, `bootstrap/hep_step.txt`, `tests/unit/governance/x.py` | exit 3 |
| AT-A08 | rename out of / into protected path; delete; case variant (`Agents.md`); file list capped or incomplete | exit 3 |
| AT-A09 | other ticket's `Approved:` / `Delegation:` / `Delegate session:` / `Implementer session:` / `Review:` / `Reviewer session:` changed; own ticket with reviewer = implementer; own ticket valid | exit 3 x6 / refuse / pass |
| AT-A10 | `--session` with matching record / mismatching `cliSessionId` / no record / `cloud_` id / guard file missing / `IGX_HOOKS=off` / same command via PowerShell / `python -m scripts.governance.agent_merge` | allow / deny x7 |
| AT-A11 | `--expect-sha` != head; JUnit artifact of another SHA; any self-check file blob != `origin/development` (one case per file) | refuse |
| AT-A12 | entry at base, exact node IDs, `expires` >= today, JUnit of head | pass |
| AT-A13 | entry only in PR; extra failing node; expired; missing artifact; non-JUnit check; empty list with red check | refuse each |
| AT-A14 | delegation `@sha` not an ancestor of `origin/development` / record at sha does not name ticket | refuse |
| AT-A15 | C7 record ticket -> `--merge`, other -> `--squash`, both bodies end with `Ref:`; post-merge parents+tree match / tree or parent mismatch; branch behind base | exit 0 / STOP_EXECUTION / refuse |
| AT-A16 | deny: `git push origin HEAD:development`, `HEAD:refs/heads/development`, `+HEAD:development`, `refs/heads/development`, `development` (and `-u`), no refspec on `development`, `--no-verify`, `--all`, `--mirror`, `gh pr merge 1`, `gh api -X PUT .../pulls/1/merge`, `-XPUT`, `--method PUT`, `--method=PUT`, `gh api graphql` with `mergePullRequest`; allow: `git push origin igx/x`, `git push -u origin igx/x:igx/x`; each via Bash and PowerShell | as stated |
| AT-A17 | `sync_agent_env.py --check` clean, L0 <= 8192 and core net <= 0 B, policy pin verified | pass |
| AT-A18 | (a) `igx-run-plan` SKILL contains `igx_sdd_cursor_stop.cmd` and `loop_limit: 5`, `.cursor/hooks.json` agrees; POLICY-HIERARCHY has `## Policy source classes` with the three classes and "never widen" (grep test in `test_claude_surface_unchanged.py`); (b) after merge, target `T-IGX-152-B`: `verify_ticket_lifecycle.py` passes and `igx_worktree_layout.py suggest-add --slug t-igx-152-b` prints a path under `_wt/intergrax/` (manual, recorded in the PR) | pass / startable |

## Verification commands

1. `uv run pytest tests/unit/governance/test_agent_merge_guard.py tests/unit/governance/test_claude_surface_unchanged.py tests/unit/governance/test_bash_guard.py tests/unit/governance/test_ticket_approval_validator.py -q`
2. `uv run python scripts/governance/sync_agent_env.py --check`
3. `uv run python -m scripts.governance.igx_gov ticket`

## GitHub settings for the Operator (after this PR merges)

Server contexts are check-run names (verified with `gh api .../commits/0dfd6bb37.../check-runs`; app `github-actions`,
id 15368). Policy name -> server context: `ticket-governance / ticket-governance` -> `ticket-governance`;
`Regression gate / governance-fast` -> `governance-fast`; `Regression gate / governance-policy-pin` ->
`governance-policy-pin`; `Regression gate / ci-smoke` -> `ci-smoke`; `boundary-gates / boundary-gates` ->
`boundary-gates`; `held-path-freeze / held-path-freeze` -> `held-path-freeze`;
`arch-freeze-manifest-drift / arch-freeze-manifest-drift` -> `arch-freeze-manifest-drift`;
`enterprise-debt-register / enterprise-debt-register` -> `enterprise-debt-register`;
`Enterprise audit (ENT-AUDIT-X) / ent-audit-pr-gate` -> `ent-audit-pr-gate`.

Ruleset 26771061 on `refs/heads/development`, enforcement active, `bypass_actors: []`, rules: `deletion`;
`non_fast_forward`; `required_status_checks` with the nine contexts above (`integration_id` 15368),
`strict_required_status_checks_policy: true` (needed for integrated tree == head tree), `do_not_enforce_on_create:
false`. `pull_request` rule: no (it would block the kept Cursor fast-forward push, `cursor_development_push.py`); if
the Operator adds it later: 0 approvals (shared login), `allowed_merge_methods: [merge, squash]`. Repo setting:
`allow_rebase_merge: false` (merge + squash stay). Consequence: a direct push to `development` (Cursor route) must be
a SHA that already has the nine checks green (PR run), since `ticket-governance` runs on `pull_request` only.

Activation order: (1) Operator merges this PR; (2) Operator confirms the nine contexts are green on the latest PR head;
(3) repo setting rebase off; (4) ruleset update; (5) the first guarded merge after activation is the live check.

Expected-red and the ruleset: adding an entry = one Operator change of both. Order: (1) Operator removes that context
from the ruleset, (2) Operator merges the policy PR with the entry (stage, rung, `expires`). At expiry the guard
refuses by itself; (3) Operator removes the entry and re-adds the context. A context is never required while an entry
for it is live. `held-path-freeze` is required from activation; the T-IGX-115-B held-path list at G2 stays an
Operator item.

## Residual risks

Local hooks and settings live in an editable checkout; the self-check is defence in depth. Authoritative: the server
ruleset and Operator-only merge of every governance file above. Shared token: merges are not attributable; the desktop
session record is writable by any local process; reviewer independence is process-attested. Strict up-to-date
serialises merges.

## Rollback

One revert commit of the merge (Operator). No data migration; the ruleset change is reverted by the Operator.

## Out of scope

Package B documents and the authorization record; new grammar, checkers, schedulers, registries, dispatchers; Cursor
route and hooks; SDD, K6/K7, enrollment; GitHub settings (Operator); product tiers; `ci-smoke` JUnit.
