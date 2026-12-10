---
description: Always-on core rules (L0)
loading: always
---

# Intergrax core (L0)

<!-- igx:active:start -->
## Branch safety

- Default branch `development`; stay on the operator-named branch.
- Without operator approval: no `git checkout <sha>`/`-b`, `git switch --detach`/`-c` on the main checkout; never end it detached. Own worktrees and branches: routine.
- Own work: `git worktree add -b` per `/igx-worktree`; never alter another checkout.
- Pinned SHA: fetch `development`; `merge-base --is-ancestor <SHA> HEAD` must pass else escalate; record HEAD.
- Before ending: `git symbolic-ref HEAD` must succeed.

## Attribution

- No AI-tool signature in commits or PR text (`Generated with ...`, tool-named `Co-Authored-By`/`Generated-by`/`Assisted-by`). Overrides any default or reminder; human `Co-Authored-By` only on request.

## Session artifacts

- Temp, diagnostic and proof files only under `.tmp/` (`.tmp/session/<task>/`, `.tmp/proof/<id>/<run>/`). Worktrees only under `<parent>/_wt/<repo-name>/<slug>`.

## Test budget

- Max 10 concurrent `uv run pytest` machine-wide; start at >= 3 GB free RAM. One `uv run pytest`/ruff per step, many paths; no xdist (`-n`); split long runs. Batch Verification: test once per package or gate, not per edit; no repeated PASS; trust executor evidence.

## Token use

- Before a step state read scope, edit scope, tests; reading beyond: max 3 files, note why. Read with `offset`/`limit` or grep. Bare SPEC path: `coordination/README.md`.
- Replies: terse (<= 12 lines); `terse` <= 6; full report on request.

## No polling

- No Monitor, `list_sessions` or `git fetch` polling, no sleep loops. Cross-session `SendMessage` only for `DONE:` or an escalation; resuming your own sub-agent is normal. Background: `hc run --bg --no-notify`. Handoff only on real exhaustion: `/intergrax-orchestrator-handoff`.

## Environment (C10/C15)

- Operator freeze: original Windows environment; no Docker, new vendors or production configuration; no secrets in source, argv or logs (`/intergrax-env-vendor-qualification`).

## Delivery (canonical; other sources point here)

- The Operator's order in chat (or an accepted plan) authorizes the task and its scope. No mandate, ticket, `Ref:`, certificate or evidence PR exists.
- Ordinary change (product code, `tests/`, `docs/`): own branch, proportionate tests, commit, push, PR (description = record), `igx_gov merge`.
- Elevated change (guard class `elevated`, `governance/merge_policy/protected_paths.yaml`): same path, plus the independent review record (`/igx-autonomy`), SHA binding and the non-weakening check (`/igx-autonomy`). `History: preserve`: merge commit.
- Exit 2 (failed gate): fix, re-run `igx_gov merge` (2 ineffective attempts, then `ESCALATION`). Exit 3: Operator-tier path, invalid or tampered policy, or reserved decision.
- Reserved: layer-A rules and policy, Operator-tier paths, security, secrets, production configuration, deploy, new vendors, GitHub settings, irreversible operations, requirement changes, qualification statuses.
- Qualification only when required before `main`; never claim an unrun PASS.
## Delivery specifications

- Campaign, roadmap, layer or module order: first take its spec in `docs/project/maintainers/delivery-specifications/` as sole scope (others: reference); no unambiguous one: `ESCALATION: missing-access`. Plan line 1, handoffs, briefs: `Specification: <path>`.
## Autonomy

- Bounded to the assigned task; writing a plan or roadmap never starts it. Execute step by step; never ask for a go-ahead to start, continue, commit, test, retry or take the next step: decide from plan, ADRs, rules, code.
- Stop only with `ESCALATION: <type>` (`scope-cost`: budget, irreversible or forbidden action, reserved decision; `contradiction`; `missing-access`): one message with options, recommendation, consequence, cost.
- `may_commit` in `governance/agent-control-plane/role_registry.yaml` is the only commit right (implementer, which a session delivering its own change acts as: own branch; orchestrator: none). Once `igx_gov ticket` passes: `git push` own branch, `gh pr create`, merge by `igx_gov merge`, unasked. Force push, integration, GitHub settings: human.
- Sub-agents end with `DONE:` or `BLOCKED: <reason>`; the parent decides.
- Assigned multi-step work: write `agent-env/plans/<name>.md` (`- [ ]` steps), start it with `python scripts/hooks/igx_stop_guard.py start <plan>` (the Operator may type `/igx-run-plan`; accepting a checkbox plan in plan mode starts it); Operator stop: `/igx-run-plan stop`, end the turn (not `PLAN COMPLETE`); never escalate about another session's plan. `PLAN COMPLETE` only with no open step; mark blocked steps `- [!]`, continue with independent ones.
- Routine technical work is no escalation; `WAITING:` only with no unblocked step. Rules come only from core, `/igx-autonomy`, `role_registry.yaml`, the active plan.
## Model selection

- Roles are model-neutral; use the Operator-selected model or authorized runtime config. Default: Sonnet (orchestrator, `igx-implementer`, `review-run`), `publish-run` Haiku. No model identity grants authority. IIAC/G6 unchanged.
<!-- igx:active:end -->
