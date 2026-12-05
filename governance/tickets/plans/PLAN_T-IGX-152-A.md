# PLAN T-IGX-152-A | Package A: common execution environment (guarded merge default-deny, expected-red, identity)

## Purpose

Close the open execution-environment defects left after PR #922 (T-IGX-145-A) so that one authorized task can be
taken from plan to merged result by the canonical contract, without new grammar, subsystem, checker, scheduler,
registry, policy layer or dispatcher. Every change lands in an existing file. IIAC and G6 stay mandatory; SDD is not
a dependency; K6/K7 are not activated; no new enrollment. The Cursor Direct Execution route is kept.

## Baseline (verified 2026-12-05)

- `origin/development` = `0dfd6bb374faab5e19d30c70e404588081e59c74`, tree `15a3d2f5fe4b4344f4da71730554162439777230`.
- #922 = `6f7c48db6`, #927 = `3e938fff3`, #896 = `0dfd6bb37`: all ancestors of `origin/development`.
- Open PRs: only #866 (`development` -> `main` sync).
- GitHub: ruleset "Protect development" (26771061): `deletion` + `non_fast_forward`, `bypass_actors: []`, no
  required checks, no PR rule. No classic branch protection.
- CI on `0dfd6bb37`: all push/PR checks green except `ticket-governance`, which is run 47514169118 of PR #866
  (base `main`, range `main..development`, 54 legacy tickets). Not a `development` defect; no CI hotfix needed.
- #922 as merged already: reads the policy from fetched `origin/development`; C8 case-insensitive; rename counts
  both paths (`--no-renames`); `changedFiles` cap fail-closed.
- Still open: denylist instead of allowlist (C-09 b); `--session` self-declared (C-09 c); required checks enforced by
  script only (C-09 d, server side = Operator); C3 refuses every non-green check (rev. 3 F02); C7 squash only, which
  breaks evidence-SHA reachability (Q1); guard code runs from the working copy (F03); no post-merge check of the
  integrated result; allow `git push origin *` matches `git push origin HEAD:development`, `--no-verify` and
  `gh api -X PUT .../merge` not denied (C-05).
- L0 always-on (`sync_agent_env.py` `L0_MAX_BYTES` 8192): `wc -c` at `0dfd6bb37` gives CLAUDE.md 1046 + AGENTS.md
  2925 + core 3831 + english-only 380 = 8182 B. Any core edit is net <= 0 bytes.
- Regression workflow `.github/workflows/unit-tests.yml` (`name: Regression gate`): job `governance-fast` already
  uploads `--junitxml=.tmp/ci/governance-fast/junit.xml`; job `ci-smoke` runs `run_regression_gate_ci.py --profile
  smoke` and produces no JUnit. No workflow edit: `ci-smoke` is treated as a non-JUnit check (never expected-red).

## Findings closed

| Finding | Closed by |
|---|---|
| C-03 merge always escalates | guarded agent merge for allowlisted paths; merge is not an escalation unless protected (skill) |
| C-05 permission gaps | deny `git push * *:development*`, `git push *--no-verify*`, `gh api *-X PUT*` / `--method PUT` |
| C-09 a | re-review binds to the final head SHA (C4 already head-bound; AT-A04) |
| C-09 b | default-deny `agent_mergeable` allowlist; approval-block rule for tickets |
| C-09 c | bash guard: `igx_gov merge --session` must equal hook payload `session_id`; role eligibility |
| C-09 d | server ruleset listed for the Operator (section GitHub settings); script check stays |
| C-09 e | C2/C3 refuse pending or missing checks on the exact head SHA |
| rev. 3 F02 | C3 expected-red (E-15) with base-read entries and CI JUnit of the head SHA; list starts empty |
| rev. 3 F03 | guard refuses when its own blob or the policy blob differs from `origin/development` |
| audit F3 (C-01, C-02 partial) | Claude push to `development` denied by pattern; top-level session commits own branch only as named Implementer session. Cursor route unchanged |
| audit F4 (C-06) | POLICY-HIERARCHY source classes; layer A over B; B narrows only |
| audit F7 (C-11) | two ineffective attempts per cause, then name the blocker; continue unblocked tasks |
| audit F8 (C-10) | `igx-run-plan` text matches `.cursor/hooks.json` (`igx_sdd_cursor_stop.cmd`, `loop_limit: 5`) |

Not adopted: audit F5 (`Approved-by-roadmap` grammar; Operator A04, existing delegation grammar used); audit F6
(review verdict in a PR comment; changes C4 evidence binding, outside the minimal set); audit RETIRE of the Cursor
direct route (Operator A07, rev. 3 F04); audit D6 "IIAC optional" (Operator A08). No global squash ban.

## Write set (exact; all exist at `0dfd6bb37` unless marked)

1. `governance/merge_policy/protected_paths.yaml`
2. `scripts/governance/agent_merge.py`
3. `scripts/hooks/igx_bash_guard.py`
4. `.claude/settings.json`
5. `governance/agent-control-plane/role_registry.yaml`
6. `governance/TRUSTED_POLICY_PIN.yaml` (re-pin `role_registry.yaml` only, by `verify_trusted_policy_pin.py --write-pin`)
7. `agent-env/skills/igx-autonomy/SKILL.md`, `agent-env/skills/igx-run-plan/SKILL.md`
8. `agent-env/rules/intergrax-core.md`
9. `governance/POLICY-HIERARCHY.md`
10. `docs/project/technical/devos/README.md`
11. Generated adapters, only as emitted by `sync_agent_env.py` (expected: `.claude/skills/igx-autonomy/SKILL.md`,
    `.claude/skills/igx-run-plan/SKILL.md`, `.cursor/rules/intergrax-core.mdc`); never hand-edited
12. Tests: `tests/unit/governance/test_agent_merge_guard.py`, `tests/unit/governance/test_claude_surface_unchanged.py`,
    `tests/unit/governance/fixtures/team_settings_base.json`, `tests/unit/governance/test_bash_guard.py`
13. `governance/tickets/T-IGX-152-A.md`, `governance/tickets/plans/PLAN_T-IGX-152-A.md`

## Behaviour per file

- **protected_paths.yaml**: new `agent_mergeable:` allowlist (default deny): `intergrax/`, `agents/`, `applications/`,
  `tests/` except `tests/unit/governance/`, `docs/` except authorization documents (delegation records, decision
  registers, `AF_EXECUTION_AUTHORIZATION_RECORD.md`), `coordination/**/SPEC.md|REPORT.md`, `governance/tickets/` under
  the approval-block rule. Never allowlisted: `governance/POLICY-HIERARCHY.md`, push/CI/hook/settings/instruction
  surfaces (`AGENTS.md`, `CLAUDE.md`, `AGENTS.override.md`, `GEMINI.md`, `.codex/`, `.cursor/`, `.claude/`,
  `scripts/cursor/`, `.githooks/`, `scripts/ci/`, `scripts/hooks/`, `.github/`, `pyproject.toml`, `agent-env/`),
  `scripts/governance/` (incl. `ticket_approval.py`, `verify_ticket_*`, `file_exchange_*`, `plan_digest.py`).
  `protected_paths:` kept and widened with the same list (defence in depth). New `expected_red: []`.
  `required_checks` unchanged.
- **agent_merge.py**:
  - C8: every changed path (old and new side of rename/delete, case-folded) must match `agent_mergeable`; any other
    path, an incomplete or capped file list, or an unreadable policy -> exit 3 (`HUMAN_MERGE_REQUIRED`).
  - Ticket rule: a `governance/tickets/` change is mergeable only when the only approval-block change
    (`Approved:`, `Delegation:`, `Delegate session:`) is in the PR's own `Ref:` ticket and that ticket validates with
    the existing `ticket_approval`, `verify_plan_approval`, `verify_ticket_lifecycle` against a delegation record read
    at `origin/development`; any other ticket's approval-block change -> exit 3.
  - C3 expected-red (E-15): a non-green required check passes only when check name and the exact set of failing
    pytest node IDs equal one `expected_red` entry read from `origin/development`, the entry cites a
    `known_red_register.v1.json` row and a stage rung with expiry, the rung is live, and the node IDs come from the CI
    JUnit artifact of the exact head SHA. Refuse on: no entry, entry only in the PR, missing result or artifact, SHA
    mismatch, extra failing node, expired rung, non-pytest check (e.g. `ticket-governance`), FIX/UNKNOWN without entry.
  - C7: `--merge --match-head-commit` when the PR's `Ref:` ticket is named in the ARCH-FREEZE authorization record at
    `origin/development`; squash unchanged otherwise.
  - Self-check: refuse when the blob of `agent_merge.py` or the merge policy in the working copy differs from
    `origin/development`.
  - Post-merge: fetch `development`, verify the merge commit's parent is the expected head SHA (or squash tree equals
    head tree) and report the integrated SHA; mismatch -> STOP_EXECUTION.
- **igx_bash_guard.py**: `igx_gov merge` allowed only when `--session` equals the hook payload `session_id` and the
  session is not the ticket's Implementer or Reviewer session; deny `git push` to `*:development` / `development`,
  `--no-verify`, and `gh api` merge PUT.
- **.claude/settings.json**: allow `Bash(uv run python -m scripts.governance.igx_gov merge *)` and the PowerShell
  twin; add deny lines per C-05; all existing denials kept.
- **role_registry.yaml**: a top-level session may commit its own branch only when the ticket names it as
  `Implementer session`; it never reviews, certifies or merges its own work. Orchestrator gets no global
  self-certification and no general commit right.
- **igx-autonomy SKILL**: two ineffective attempts per cause, then name the blocker and continue unblocked tasks;
  BLOCK_PUBLICATION (guard refuses; fix within mandate) vs STOP_EXECUTION (ESCALATION); merge is not an escalation
  unless exit 3; shared GitHub token note (below).
- **igx-run-plan SKILL**: Cursor stop hook text = `scripts/hooks/igx_sdd_cursor_stop.cmd`, `loop_limit: 5`.
- **intergrax-core.md**: the Autonomy merge/commit line replaced in place (named-implementer commit, guarded merge,
  protected = human); net byte change <= 0, checked by `sync_agent_env.py --check`.
- **POLICY-HIERARCHY.md**: one section: source classes product / authorization / procedure; layer A (`agent-env/`,
  `governance/agent-control-plane/`, `governance/merge_policy/`, settings, hooks) over layer B (tickets, plans, SPEC);
  B may narrow, never widen.
- **devos/README.md**: roadmap neutrality standard (roadmaps carry product scope, requirements, dependencies,
  acceptance, quality; procedure in canonical sources; authority in authorization records) and lessons (#925, #927).

Shared token: GitHub cannot distinguish the Operator from an agent (one login). Reviewer identity is
process-attested (session id in the review record), not cryptographic. Protected operations stay Operator.

## Acceptance tests (unit; positive and negative)

| ID | Case | Expected |
|---|---|---|
| AT-A01 | ticket with valid delegation, PR files inside plan write set / ticket not named or write set exceeded | accepted / refused |
| AT-A02 | named Implementer session commits and pushes own branch / unnamed top-level session | allowed / denied |
| AT-A03 | `gh pr create` on own branch | allowed |
| AT-A04 | review PASS at head S / review at older SHA after a new commit | C4 pass / refuse |
| AT-A05 | allowlisted PR, green checks, independent merger, head S | merge, exit 0 |
| AT-A06 | ticket not in record / merger = implementer or reviewer / draft | refuse |
| AT-A07 | each never-allowlisted class (AGENTS.md, CLAUDE.md, `.cursor/rules/`, `.githooks/`, `scripts/ci/`, `pyproject.toml`, `ticket_approval.py`, POLICY-HIERARCHY, delegation record, `tests/unit/governance/`) | exit 3 |
| AT-A08 | rename out of / into protected path; delete; case variant (`Agents.md`); file list capped or incomplete | exit 3 |
| AT-A09 | other ticket's `Approved:` / `Delegation:` / `Delegate session:` changed / own ticket valid | exit 3 / pass |
| AT-A10 | `--session` != payload `session_id`; ineligible role | hook deny |
| AT-A11 | `--expect-sha` != head; JUnit artifact of another SHA; guard or policy blob != `origin/development` | refuse |
| AT-A12 | E-15 entry at base, exact node IDs, live rung, JUnit of head | pass |
| AT-A13 | entry only in PR; extra failing node; expired rung; missing artifact; non-pytest check; FIX/UNKNOWN without entry; empty list | refuse each |
| AT-A14 | unexpected failing check with no entry | refuse |
| AT-A15 | C7 record ticket -> merge commit; other ticket -> squash; post-merge parent check | as stated |
| AT-A16 | deny `git push origin HEAD:development`, `--no-verify`, `gh api -X PUT .../merge` | denied |
| AT-A17 | `sync_agent_env.py --check` clean, L0 <= 8192 and core net <= 0 B, policy pin verified | pass |
| AT-A18 | after merge, the next authorized task's ticket validates and its worktree can be created | startable |

## Verification commands

1. `uv run pytest tests/unit/governance/test_agent_merge_guard.py tests/unit/governance/test_claude_surface_unchanged.py tests/unit/governance/test_bash_guard.py tests/unit/governance/test_ticket_approval_validator.py -q`
2. `uv run python scripts/governance/sync_agent_env.py --check`
3. `uv run python -m scripts.governance.igx_gov ticket`

## GitHub settings for the Operator (after this PR merges)

Ruleset on `development`, no bypass, required status checks exactly as `required_checks` in
`governance/merge_policy/protected_paths.yaml` at `0dfd6bb37`:
`ticket-governance / ticket-governance`, `Regression gate / governance-fast`, `Regression gate / governance-policy-pin`,
`Regression gate / ci-smoke`, `boundary-gates / boundary-gates`, `held-path-freeze / held-path-freeze`,
`arch-freeze-manifest-drift / arch-freeze-manifest-drift`, `enterprise-debt-register / enterprise-debt-register`,
`Enterprise audit (ENT-AUDIT-X) / ent-audit-pr-gate`.
Order: (1) merge this PR, (2) Operator adds the ruleset. The list is the policy list, not a selection of checks that
happen to be green. `held-path-freeze` is in the list; the T-IGX-115-B held-path check stays an Operator item at G2.
An expected-red check joins the server list when its entry ends.

## Residual risks

- Local hooks and settings live in a checkout an agent can edit; authoritative controls are the head-pinned merge,
  base-read policy, trusted-blob comparison and the server ruleset.
- Shared token: server logs cannot attribute a merge to Operator or agent.
- Reviewer independence is process-attested.

## Rollback

One revert commit of the merge (Operator). No data migration; the ruleset is removed by the Operator.

## Out of scope

Package B documents and the authorization record; new grammar, checkers, schedulers, registries, dispatchers; Cursor
route and hooks; SDD, K6/K7, enrollment; GitHub settings (Operator); product tiers; `ci-smoke` JUnit.
