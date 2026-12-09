---
name: igx-devos-parallel-orchestration
description: When to use Task subagents vs worktrees for parallel InterGRAX delivery work.
---

# Parallel orchestration

| Situation | Action |
|-----------|--------|
| Read-only exploration | `Explore` / `igx-researcher`, max 2–3 parallel |
| Isolated code attempts | `best-of-n-runner` or separate git worktree |
| Single batch | One agent in the task scope |

**Commit SSOT:** `may_commit` in `governance/agent-control-plane/role_registry.yaml`. An `igx-implementer` subagent may commit on its own worktree branch (`Ref:` only on ticket packages). The orchestrator may not commit or integrate branches; it may push a committed sub-agent branch and open its PR, and merges only via `igx_gov merge` (`may_merge: guarded`), delegating with `igx_gov publish-run` when it is an implementer of the ticket. No subagent declares G6 PASS or closes the batch. The parent reviews `DONE` against git.

Optional advisory lock: `uv run python scripts/governance/ticket_lock.py acquire T-IGX-NNN-L --holder <session>`.

See `docs/project/technical/devos/PARALLEL-EXECUTION.md`.

## Limits

- One `uv run pytest` (or `igx_gov doctor`) per verification step (end of a package or stage, never a single edit; the orchestrator reuses executor evidence, `/igx-batch-verification`); do not parallelize edits to the same manifest or registry file.
- `max_parallel` in `governance/agent-control-plane/role_registry.yaml` is the upper bound per orchestrator, not a target. Choose the number of implementers from the independent product packages, host resources and real benefit; parallel packages keep their own worktrees and disjoint write sets.
- No subagent declares PASS or flips certification flags.
