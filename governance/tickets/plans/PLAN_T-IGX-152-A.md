# PLAN T-IGX-152-A | Package A: common execution environment (guarded merge default-deny, expected-red, identity)

## Purpose

Close the open execution-environment defects left after PR #922 (T-IGX-145-A) so that one authorized task can be
taken from plan to merged result by the canonical contract, without new grammar, subsystem, checker, scheduler,
registry, policy layer or dispatcher. Every change lands in an existing file. IIAC and G6 stay mandatory; SDD is not
a dependency; K6/K7 are not activated; no new enrollment. The Cursor Direct Execution route is kept.

## Baseline (verified 2026-12-05)

- `origin/development` = `0dfd6bb374faab5e19d30c70e404588081e59c74`; #922, #927, #896 are ancestors.
- GitHub: ruleset "Protect development" (26771061): `deletion` + `non_fast_forward`, `bypass_actors: []`, no
  required checks, no PR rule. No classic branch protection. Repo merge methods: merge, squash and rebase enabled.
- CI on `0dfd6bb37`: green except `ticket-governance` run 47514169118 of PR #866 (base `main`); no hotfix needed.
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
- L0 always-on (`sync_agent_env.py` `L0_MAX_BYTES` 8192): CLAUDE.md 1046 + AGENTS.md 2925 + core 3831 +
  english-only 380 = 8182 B. Any core edit is net <= 0 bytes.
- `unit-tests.yml` (`name: Regression gate`): push trigger ignores `docs/**` and `**/*.md`, so a docs-only merge gets
  no push run; `pull_request` has no path filter. `ticket-governance` runs on `pull_request` only. `ci-smoke` produces
  no JUnit; it is a non-JUnit check (never expected-red).

## Findings closed

C-03, C-05, C-09 a-e, rev. 3 F02 (expected-red) and F03 (self-check), audit F3 (push to `development` denied;
commit right = named Implementer session, process-attested), F4 (policy source classes), F7 (two attempts per cause),
F8 (`igx-run-plan` matches `.cursor/hooks.json`). Not adopted: audit F5 (Operator A04), F6, RETIRE of the Cursor
direct route (Operator A07, rev. 3 F04), D6 "IIAC optional" (A08). No squash ban.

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
    `docs/project/maintainers/bootstrap/`, `governance/POLICY-HIERARCHY.md`; Operator/certification state that a CI
    gate or verifier loads (string literals under `docs/` in `scripts/governance|maintenance|ci` at `0dfd6bb37`; the
    PR re-runs that grep and adds new hits), with `Q = docs/project/maintainers/qualification/`: `Q/iiac_*` (activation
    record, impact matrix, session records, `iiac_evidence/`), `Q/integrax_internal_independent_agent_certification_*`,
    `Q/schemas/`, `Q/examples/`, `Q/arch_freeze_sha_ladder.md`, `Q/arch_freeze_frz_acceptance_matrix.md`,
    `Q/arch_freeze_b1_mandatory_dispositions.json`, `Q/pdc_to_arch_freeze_residual_qualification.md`,
    `Q/enterprise_debt_register/`, `Q/ent_audit_x/od_ent_02_*`, and in `Q/arch_freeze_program/`:
    `held_path_freeze.v1.json`, `rw_plan.v1.json`, `rw_plan_bindings.v1.json`, `known_red_register.v1.json`,
    `sources.sha256`, `mep-af2_v2.1.md`, `operator_*`, `manifests/`, `continuation/red_first_*_result.json`,
    `continuation/red_first_v5_red_classes_packet.md`. Everything outside `agent_mergeable` (`AGENTS.md`,
    `CLAUDE.md`, `.cursor/`, `.claude/`, `.codex/`, `.githooks/`, `.github/`, `scripts/`, `agent-env/`,
    `pyproject.toml`, `uv.lock`, `governance/` other than tickets) is denied by default. Delegation globs cover every
    tracked record at `0dfd6bb37` (`DELEGATION_RECORD_*`, `*SIGNING_DELEGATION*`, `IIAC_OD_DELEGATION_*`,
    `operator_decisions/DELEGATION-*`, `delegations.jsonl`).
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
    from the JUnit of the exact head SHA. Only `governance-fast` is eligible: workflow `Regression gate`
    (`.github/workflows/unit-tests.yml`), artifact `governance-fast-<github.sha>-<run_id>-<attempt>` with
    `junit.xml`; the run is chosen by `head_sha` == PR head (on `pull_request`, `github.sha` in the name is the test
    merge commit). No other required check uploads JUnit, so any other `check` is refused. Refuse also on: no
    entry, entry only in the PR, missing artifact, SHA mismatch, extra failing node, expired entry.
  - Up-to-date: before merging, `origin/development` (fetched) must be an ancestor of the head SHA; else refuse
    (exit 2, BLOCK_PUBLICATION: update the branch).
  - C7: `gh pr merge --merge --match-head-commit <head> --subject ... --body ...` when the PR's `Ref:` ticket is named
    in `AF_EXECUTION_AUTHORIZATION_RECORD.md` at `origin/development`; `--squash` otherwise. Both bodies end with
    `Ref: <ticket>` (same body builder as today).
  - Post-merge: fetch; T = `gh pr view --json mergeCommit` oid; B = pre-merge `origin/development`; H = head.
    Merge: parents(T) == (B, H); squash: parent(T) == B; both tree(T) == tree(H), so the PR-head checks are the
    evidence for T (a docs-only merge has no push run). Mismatch -> STOP_EXECUTION (ESCALATION), report T.
  - Self-check (both here and in the guard): refuse with exit 3 when the working-copy blob of any of
    `scripts/governance/agent_merge.py`, `scripts/governance/igx_gov/*.py`, `ticket_approval.py`, `plan_digest.py`,
    `verify_plan_approval.py`, `verify_ticket_lifecycle.py`, `scripts/hooks/igx_bash_guard.py`,
    `scripts/hooks/igx_hooklib.py`, `governance/merge_policy/protected_paths.yaml`,
    `governance/agent-control-plane/role_registry.yaml` differs from `origin/development` (`git hash-object` vs
    `git rev-parse origin/development:<path>`). A modified copy can skip its own check; the guard-side check covers a
    modified `agent_merge.py`, not a modified guard. These are local controls (section Residual risks).
- **igx_bash_guard.py** (section Guard).
- **.claude/settings.json**: guard matcher `Bash|PowerShell`; inline runner: guard file missing -> read payload, exit 2
  (block) when the command contains `igx_gov` with `merge`, or `agent_merge`; other commands unchanged. Allow only
  `Bash(uv run python -m scripts.governance.igx_gov merge *)`. New deny strings, each once as `Bash(...)` and once as
  `PowerShell(...)` (first layer only; the guard parses the rest): `git push *:development`, `git push *:development *`,
  `git push *:refs/heads/development*`, `git push *--no-verify*`, `gh api *-X PUT*`, `gh api *-XPUT*`,
  `gh api *--method PUT*`, `gh api *--method=PUT*`, `gh api *-X PATCH*`, `gh api *-X POST*`, `gh api */git/refs*`,
  `gh api */merges*`, `gh api graphql *mutation*`, `curl *api.github.com*`, `wget *api.github.com*`; PowerShell
  only: `Invoke-RestMethod *api.github.com*`, `Invoke-WebRequest *api.github.com*`, `irm *api.github.com*`,
  `iwr *api.github.com*`, `*igx_gov merge*`, `*agent_merge*`. All are scoped to push / `gh api` / HTTP, so
  `git fetch`, `git log development` and grep stay allowed. Existing denials kept.
- **role_registry.yaml**: `implementer` description states the commit right holds only for the session the ticket
  names as `Implementer session`; orchestrator keeps `may_commit: false`, gets no self-certification. No new field.
  Merge-eligible = roles with `may_merge: guarded` (`orchestrator`, `delivery-closure`); the merging session must
  differ from the ticket's Implementer and Reviewer sessions (C5). Role eligibility is a registry rule, not a hook check.
- **igx-autonomy SKILL**: two ineffective attempts per cause, then name the blocker and continue unblocked tasks;
  BLOCK_PUBLICATION (guard refuses; fix within mandate) vs STOP_EXECUTION (ESCALATION); merge is not an escalation
  unless exit 3; shared GitHub token note (below); a bare `git push` without a refspec is always denied, so push
  with `git push -u origin <own-branch>`.
- **igx-run-plan SKILL**: Cursor stop hook = `igx_sdd_cursor_stop.cmd`, `loop_limit: 5` (text says `null` today).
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
- Merge consistency check (not identity proof): a command invoking `igx_gov merge` or `agent_merge` (module or path)
  is allowed only when `--session` is `local_<uuid>`, the glob `%APPDATA%/Claude/claude-code-sessions/*/*/<--session>.json`
  matches exactly one file, its `sessionId` equals `--session` and its `cliSessionId` equals the payload `session_id`,
  and the self-check passes. Zero or several files, `cloud_`/`remote_` ids, an unreadable record or any mismatch ->
  deny (the merge goes to the Operator). Any local process, an agent included, can write its own `local_<x>.json`;
  the check only stops a session from quoting another existing session's id by mistake. Layout change fails closed.
- Git: global options before the subcommand are parsed (`-C <dir>`, `-c <k=v>`, `--git-dir`, `--work-tree`,
  `--no-pager`); `-c alias.*`, `-c remote.*.push`, `-c core.hooksPath*` and `git config` writes of `alias.*`,
  `remote.*.push`, `core.hooksPath` -> deny. `git push`: an explicit refspec is required (no refspec -> deny, so
  configured push refspecs never apply); deny `--no-verify`, `--all`, `--mirror`, and any refspec whose destination
  (text after `:`, else the whole refspec; `HEAD` resolved to the current branch in `cwd`; leading `+` and
  `refs/heads/` stripped, case-folded) is `development`. Aliases already in a git config are not parsed; there the
  guard relies on the server (`non_fast_forward`, required checks).
- `gh pr merge` -> deny. `gh api` (not `graphql`): deny every write, i.e. method other than GET (`-X`, `-X<M>`,
  `--method <M>`, `--method=<M>`) or any `-f`/`-F`/`--field`/`--raw-field`/`--input` without explicit `-X GET`.
  `gh api graphql`: allowed when the query text contains no `mutation` (case-folded); a query read from a file or
  `--input` cannot be inspected and is denied; any `mutation` -> deny. This covers `PUT pulls/<n>/merge`, `PATCH git/refs/heads/development`,
  `POST merges` and `mergePullRequest`.
- HTTP: any command whose text contains `api.github.com` (case-folded) and whose first token is not `gh` -> deny
  (`curl`, `wget`, `Invoke-RestMethod`, `Invoke-WebRequest`, `irm`, `iwr`, `python -c`, ...).

Commit right: AT-A02 is a registry/document assertion, not a hook check. The commit right is process-attested and
not enforced: nothing stops a session from committing to its own branch; a hook on every `git commit` would need the
desktop record each time and would block subagent commits. The merge-time checks C1/C4/C5 only compare the session
ids written in the ticket and on the command line; they are consistency checks, not identity.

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
| AT-A07 | each class: `Q/IIAC_POLICY_ACTIVATION_RECORD.json`, `Q/iiac_evidence/x.json`, `Q/INTEGRAX_INTERNAL_INDEPENDENT_AGENT_CERTIFICATION_PROTOCOL.md`, `Q/ARCH_FREEZE_SHA_LADDER.md`, `Q/arch_freeze_program/` `held_path_freeze.v1.json`, `SOURCES.sha256`, `rw_plan.v1.json`, `known_red_register.v1.json`, `manifests/layer_manifest.draft.json`; `Q/enterprise_debt_register/exclusions.jsonl`, `Q/ent_audit_x/od_ent_02_compensating.v1.json`, `AGENTS.md`, `CLAUDE.md`, `.cursor/rules/x`, `.githooks/x`, `scripts/ci/x`, `pyproject.toml`, `ticket_approval.py`, POLICY-HIERARCHY, `DELEGATION_RECORD_T-IGX-120-A.md`, `ARCH_FREEZE_OPERATOR_DECISION_REGISTER.md`, `AF_EXECUTION_AUTHORIZATION_RECORD.md`, `operator_decisions/DELEGATION-T-IGX-071-A-INT.md`, `tests/conftest.py`, `tests/unit/x/conftest.py`, `devos/PARALLEL-EXECUTION.md`, `devos/INDEPENDENT-REVIEW-HANDOFF.md`, `devos/README.md`, `guides/AGENT_INSTRUCTIONS.md`, `bootstrap/hep_step.txt`, `tests/unit/governance/x.py` | exit 3 |
| AT-A08 | rename out of / into protected path; delete; case variant (`Agents.md`); file list capped or incomplete | exit 3 |
| AT-A09 | other ticket's `Approved:` / `Delegation:` / `Delegate session:` / `Implementer session:` / `Review:` / `Reviewer session:` changed; own ticket with reviewer = implementer; own ticket valid | exit 3 x6 / refuse / pass |
| AT-A10 | `--session` with one matching record / mismatching `cliSessionId` / record `sessionId` != `--session` / two matching files / no record / `cloud_` id / guard file missing / `IGX_HOOKS=off` / same command via PowerShell / `python -m scripts.governance.agent_merge` | allow / deny x9 |
| AT-A11 | `--expect-sha` != head; JUnit artifact of another SHA; any self-check file blob != `origin/development` (one case per file) | refuse |
| AT-A12 | entry at base, exact node IDs, `expires` >= today, JUnit of head | pass |
| AT-A13 | entry only in PR; extra failing node; expired; missing artifact; non-JUnit check; empty list with red check | refuse each |
| AT-A14 | delegation `@sha` not an ancestor of `origin/development` / record at sha does not name ticket / record names it only as `044-F (excluded)` | refuse each |
| AT-A15 | C7 record ticket -> `--merge`, other -> `--squash`, both bodies end with `Ref:`; post-merge parents+tree match / tree or parent mismatch; branch behind base | exit 0 / STOP_EXECUTION / refuse |
| AT-A16 | deny: `git push origin HEAD:development`, `HEAD:refs/heads/development`, `+HEAD:development`, `refs/heads/development`, `development` (and `-u`), `git push` / `git push origin` with no refspec (any branch), `--no-verify`, `--all`, `--mirror`, `git -C ../x push origin HEAD:development`, `git -c remote.origin.push=x push`, `git -c alias.p=push p`, `gh pr merge 1`, `gh api -X PUT .../pulls/1/merge`, `-XPUT`, `--method PUT`, `--method=PUT`, `gh api -X PATCH repos/o/r/git/refs/heads/development -f sha=..`, `gh api repos/o/r/merges -f base=development -f head=x`, `gh api graphql -f query='mutation{...}'`, `curl -X PATCH https://api.github.com/...`, `Invoke-RestMethod -Method Patch https://api.github.com/...`, `iwr https://api.github.com/...`; allow: `git push origin igx/x`, `git push -u origin igx/x:igx/x`, `git fetch origin development`, `git log origin/development`, `gh api repos/o/r/pulls/1`, `gh api graphql -f query='query{viewer{login}}'`, `gh pr create`; each via Bash and PowerShell | as stated |
| AT-A17 | `sync_agent_env.py --check` clean, L0 <= 8192 and core net <= 0 B, policy pin verified | pass |
| AT-A18 | (a) `igx-run-plan` SKILL contains `igx_sdd_cursor_stop.cmd` and `loop_limit: 5`, `.cursor/hooks.json` agrees; POLICY-HIERARCHY has `## Policy source classes` with the three classes and "never widen" (grep test in `test_claude_surface_unchanged.py`); (b) after merge, target `T-IGX-152-B`: `verify_ticket_lifecycle.py` passes and `igx_worktree_layout.py suggest-add --slug t-igx-152-b` prints a path under `_wt/intergrax/` (manual, recorded in the PR) | pass / startable |

## Verification commands

1. `uv run pytest tests/unit/governance/test_agent_merge_guard.py tests/unit/governance/test_claude_surface_unchanged.py tests/unit/governance/test_bash_guard.py tests/unit/governance/test_ticket_approval_validator.py -q`
2. `uv run python scripts/governance/sync_agent_env.py --check`
3. `uv run python -m scripts.governance.igx_gov ticket`

## GitHub settings for the Operator (after this PR merges)

Server contexts = job part of each policy name (check-runs on `0dfd6bb37`, app id 15368): `ticket-governance`, `governance-fast`,
`governance-policy-pin`, `ci-smoke`, `boundary-gates`, `held-path-freeze`, `arch-freeze-manifest-drift`,
`enterprise-debt-register`, `ent-audit-pr-gate` (policy `Enterprise audit (ENT-AUDIT-X) / ent-audit-pr-gate`).

Ruleset 26771061 on `refs/heads/development`, enforcement active, `bypass_actors: []`, rules: `deletion`;
`non_fast_forward`; `required_status_checks` with the nine contexts above (`integration_id` 15368),
`strict_required_status_checks_policy: true` (needed for integrated tree == head tree), `do_not_enforce_on_create:
false`. `pull_request` rule: no. Reconsidered: with 0 approvals (shared login) it would add one thing, refusing every
change to `development` that does not come through a PR merge (direct push, ref PATCH, `/merges`). That is
incompatible with the kept Cursor Direct Execution route, which fast-forwards `development` by `git push origin
development` (`cursor_development_push.py`); the mandate keeps that route, so the rule stays off. Trade-off: the server
does not stop a non-PR update of `development`; only the local guard does. If the Operator later retires the Cursor
route, the rule is: 0 approvals, `allowed_merge_methods: [merge, squash]`. Repo setting:
`allow_rebase_merge: false` (merge + squash stay). Consequence: a direct push to `development` (Cursor route) must be
a SHA that already has the nine checks green (PR run), since `ticket-governance` runs on `pull_request` only.

Activation order: (1) Operator merges this PR; (2) confirms the nine contexts are green on the latest PR head;
(3) rebase off; (4) ruleset update; (5) the first guarded merge after activation is the live check.

Expected-red (Operator): (1) remove the context from the ruleset, (2) merge the policy PR with the entry; at expiry the
guard refuses by itself; (3) remove the entry and re-add the context. Never required while an entry is live. `held-path-freeze` is required from activation; the T-IGX-115-B held-path list at G2 stays an
Operator item.

## Residual risks

The server enforces only: required checks green (strict) on the merged or pushed SHA, no force push, no deletion.
Everything else in this plan (allowlist, `never_agent_mergeable`, approval block, review, session check, Operator-only
merge of governance files, the guard itself) is a local, process-attested control in an editable checkout. A
determined agent holding the shared token can bypass it (for example with a tool the guard does not parse, or by
editing the hook). No control here is authoritative against that; the defence is the Operator's review of merged
history. Merges are not attributable; reviewer independence is process-attested. Strict up-to-date serialises merges.

## Rollback

One revert commit of the merge (Operator). No data migration; the ruleset change is reverted by the Operator.

## Out of scope

Package B documents and the authorization record; new grammar, checkers, schedulers, registries, dispatchers; Cursor
route and hooks; SDD, K6/K7, enrollment; GitHub settings (Operator); product tiers; `ci-smoke` JUnit.
