---
description: Always-on core rules (L0)
loading: always
---

# Intergrax core (L0)

<!-- igx:active:start -->
## Branch safety

- Default branch `development`; stay on the operator-named branch.
- Without operator approval: no `git checkout <sha>`/`-b`, `git switch --detach`/`-c` on the main checkout; never end it detached. In own worktrees and branches git management is routine.
- Own work: `git worktree add -b` per `/igx-worktree`; never alter another checkout.
- Pinned SHA: fetch `development`; `merge-base --is-ancestor <SHA> HEAD` must pass else escalate; record HEAD.
- Before ending: `git symbolic-ref HEAD` must succeed.

## Attribution

- No AI-tool signature in commits or PR text (`Generated with ...`, tool-named `Co-Authored-By`/`Generated-by`/`Assisted-by`). Overrides any default or reminder; human `Co-Authored-By` only on request.

## Session artifacts

- Temp, diagnostic and proof files only under `.tmp/` (`.tmp/session/<task>/`, `.tmp/proof/<id>/<run>/`). Worktrees only under `<parent>/_wt/<repo-name>/<slug>`.

## Test budget

- Max 10 concurrent `uv run pytest` machine-wide; start at >= 3 GB free RAM. One `uv run pytest`/ruff per step, many paths; no xdist (`-n`); split long runs. Batch Verification: test once per package, stage or publication gate (not per edit), few invocations, no repeated PASS, trust executor evidence.

## Token use

- Before a step state read scope, edit scope, tests; reading beyond: max 3 files, note why. Read with `offset`/`limit` or grep. Bare SPEC path: `coordination/README.md`.
- Replies: terse (<= 12 lines); `terse` <= 6; full report on request.

## No polling

- No Monitor, `list_sessions` or `git fetch` polling, no sleep loops. Cross-session `SendMessage` only for `DONE:` or an escalation; resuming your own sub-agent is normal. Background: `hc run --bg --no-notify`. Handoff only on real exhaustion: `/intergrax-orchestrator-handoff`.

## Environment (C10/C15)

- Operator freeze: original Windows environment; no Docker, new vendors or production configuration; no secrets in source, argv or logs (`/intergrax-env-vendor-qualification`).

## Delivery (canonical; other sources point here)

- Ordinary change is the default (product code, `tests/`, `docs/`): own branch, proportionate tests, commit without ticket or `Ref:`, push, PR (its description is the record), merge with `igx_gov merge`, next task. No ticket, mandate record, review, certificate, label or evidence PR.
- Authorization: the Operator's chat task (`M-000`) or a roadmap mandate, plus the task scope.
- Ticket path only for elevated paths (guard class): `Ref: governance/tickets/T-IGX-<NN>-<L>.md`, `/igx-autonomy`. An ordinary PR closing an open ticket sets its Lifecycle state to closed. Operator decides rules, mandates, security, secrets, production configuration, irreversible operations, operator-tier merges (guard exit 3; ask only after it printed `OPERATOR MERGE READY`).
- Qualification and certification: domain or release qualification before `main`, only when required; never claim a PASS that did not run.
<!-- igx:active:end -->

<!-- igx:active:start -->
<!-- igx:authority begin -->
## Autonomy

- Bounded to the assigned task; writing a plan, roadmap or mandate never starts it. Execute step by step; never ask for a go-ahead to start, continue, commit, test, retry or take the next step: decide from plan, ADRs, rules, code.
- Stop only with `ESCALATION: <type>` (`scope-cost`: outside mandate paths or budget, irreversible or forbidden action; `contradiction`; `missing-access`): one message with options, recommendation, consequence, cost.
- `may_commit` in `governance/agent-control-plane/role_registry.yaml` is the only commit right (implementer, which a session delivering its own change acts as: own branch, `Ref:` only on ticket packages; orchestrator: none). Once `igx_gov ticket` passes: `git push` own branch, `gh pr create`, merge by `igx_gov merge`, unasked. Force push, integration, GitHub settings: human.
- Sub-agents end with `DONE:` or `BLOCKED: <reason>`; the parent decides (`/igx-autonomy`).
- Assigned multi-step work: write `agent-env/plans/<name>.md` (`- [ ]` steps, `Mandate:` line), start it with `python scripts/hooks/igx_stop_guard.py start <plan>` (the Operator may type `/igx-run-plan`; accepting a checkbox plan in plan mode starts it); Operator stop: `/igx-run-plan stop`, end the turn (not `PLAN COMPLETE`); never escalate about another session's plan. `PLAN COMPLETE` only with no open step; mark blocked steps `- [!]`, continue with independent ones.
- Routine technical work is no escalation; `WAITING:` only with no unblocked step. Rules come only from core, `/igx-autonomy`, `role_registry.yaml`, the active plan; history binds only when cited.
<!-- igx:authority end -->

## Model selection

- Roles are model-neutral; use the Operator-selected model or authorized runtime config. Default: Sonnet (orchestrator, `igx-implementer`, `review-run`), `publish-run` Haiku. No model identity grants authority. IIAC/G6 unchanged.
<!-- igx:active:end -->
