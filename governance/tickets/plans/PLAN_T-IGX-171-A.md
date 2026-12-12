# PLAN T-IGX-171-A - EXEC-ENV wave flow guide (agent-merge pilot)

Base: `development` @ 4c497f5c5daeb9f384ed720b4f8e814ed7a9d762. Source: EXEC-ENV decision wave 1
(`governance/tickets/plans/PLAN_T-IGX-170-A.md`, step X4, DoD-1). Docs only: no product path, no `scripts/`, no
`.github/`, no merge policy change.

## Step-0 facts (at 4c497f5c5)

- `docs/project/technical/guides/EXEC_ENV_WAVE_FLOW.md` does not exist yet.
- The path is agent-mergeable per `governance/merge_policy/protected_paths.yaml`: it matches `agent_mergeable`
  entry `docs/` and no `never_agent_mergeable` entry (`docs/project/technical/guides/agent_*.md`,
  `docs/*delegation*`, `docs/*decision_register*`, `docs/*authorization_record*` and `docs/project/technical/devos/`
  do not match) and no `protected_paths` entry.
- The ticket file matches `governance/tickets/T-IGX-*.md` (agent-mergeable; approval-block rule of
  `scripts/governance/agent_merge.py` C8).

## Change

One new guide, under 80 lines, English, describing the EXEC-ENV wave flow:

1. Wave record: one Operator-merged record under `docs/project/maintainers/qualification/` names each ticket by
   exact ID under `## Authorized tickets` (table row and `Authorized:` line), with its plan digest; the wave's
   ticket scaffolds and plans ride in the same Operator-merged PR.
2. One PR per ticket, in this order: delegate approval commit (strict `operator-delegate` block, lifecycle
   `plan_approved`, by the designated delegate session) -> implementation commits (Implementer session) ->
   `Review: PASS @ <sha>` plus `Reviewer session:` in the ticket `## Review` (a session other than the
   implementer) -> lifecycle `closed` (ticket-only commits after the reviewed sha are allowed).
3. Merge: `uv run python -m scripts.governance.igx_gov merge --dry-run` first, then the real merge, by a session that
   is neither the implementer nor the reviewer of the ticket.
4. Human-merge causes (exit 3 or C4 failure), from section 1 of the wave plan: delegation and decision records
   (`docs/*delegation*`, `*decision_register*`, `*authorization_record*`); an approval-only PR without review
   (C4); a new plan whose write set is not yet on `origin/development`; a changed approval block (re-approval); a
   ticket without `Implementer session:` or `## Review`; plus any path outside `agent_mergeable` or the plan write
   set.

## Write set

- `docs/project/technical/guides/EXEC_ENV_WAVE_FLOW.md`
- `governance/tickets/T-IGX-171-A.md` (approval block by the delegate session, review lines, lifecycle, checkpoint)

## Tests (light only)

- `uv run python scripts/governance/verify_ticket_approvals.py --ticket governance/tickets/T-IGX-171-A.md`
- `uv run python scripts/governance/verify_commit_ticket_refs.py --mode push`
- `uv run python -m scripts.governance.igx_gov merge --dry-run` on the PR (exit 0) before the real merge.

## Acceptance

- The pilot PR is merged by `igx_gov merge` with exit 0 (DoD-1); `gh pr view` shows the agent merge route; the
  merging session differs from the implementer and the reviewer.
- No change to `scripts/governance/agent_merge.py`, `governance/merge_policy/protected_paths.yaml` or
  `scripts/governance/ticket_approval.py` between the wave PR and the pilot merge (DoD-3).

## Out of scope

Product paths, `scripts/`, `.github/`, `governance/merge_policy/`, rulesets and GitHub settings, other guides.
