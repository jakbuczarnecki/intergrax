# Agent architecture (Delivery DevOS)

Summary of the roles and control plane of layer A. Full description:
[AGENT-OPERATING-LAYER.md, section 4](./AGENT-OPERATING-LAYER.md#4-roles-and-control-plane) and
[section 3](./AGENT-OPERATING-LAYER.md#3-skills-and-subagents).

## Control plane SSOT

- [`role_registry.yaml`](../../../../governance/agent-control-plane/role_registry.yaml) - eight roles, `default_role: orchestrator`, `subagent_role_map`.
- [`skill_routing_registry.yaml`](../../../../governance/agent-control-plane/skill_routing_registry.yaml) - ten `igx-devos-*` skills mapped to a role and a path under `agent-env/skills/`.
- [`task_lifecycle.yaml`](../../../../governance/agent-control-plane/task_lifecycle.yaml) - ticket lifecycle (a mandate ticket starts at `in_progress`; `plan_*` states are legacy).

Generated matrix: [`MATRIX.md`](../../../../governance/agent-control-plane/MATRIX.md) via `generate_control_plane_matrix.py`.

## Role catalog

| Role | `may_commit` | `may_merge` | Notes |
|------|--------------|-------------|-------|
| orchestrator | no | guarded | Routes intent, spawns subagents; merges only via `igx_gov merge` |
| architect-planner | no | - | Package scope, write set |
| implementer | yes | - | Own branch, `Ref:` trailer, write-set-bound |
| tester | no | - | Verification checkpoint |
| reviewer | no (`review_record_only`) | guarded | Writes only via `igx_gov review-record`; not G6 |
| delivery-closure | no | guarded | PR creation, batch checklist |
| independent-quality-auditor | no | - | Separate session; `declares_g6_pass: false` |
| integrator | yes (own integration branch) | - | Cursor runtime only |

## Subagent map

| Subagent | Maps to | Max parallel | Worktree |
|----------|---------|--------------|----------|
| `igx-researcher` | architect-planner | 3 | no |
| `igx-implementer` | implementer | see role registry | required |
| `igx-reviewer` | reviewer (advisory only) | 1 | no |
| `igx-architect` | architect-planner | 1 | no |
| `igx-integrator` | integrator (Cursor) | 1 | required |

`general-purpose` is denied in Claude Code (settings) and Cursor (`igx_subagent_guard.py`).

## Cursor and Claude Code integration

- Rules: `/intergrax-agent-roles`, `/intergrax-independent-audit` (Claude Code skills) or `@` mentions in Cursor.
- Skills: `agent-env/skills/igx-devos-*/SKILL.md`.
- Token use is part of the always-on core rule `agent-env/rules/intergrax-core.md` (the old `intergrax-token-budget` rule is retired).

## Verification

```powershell
uv run python scripts/governance/verify_agent_control_plane.py
uv run python scripts/governance/verify_control_plane_consistency.py
uv run python scripts/governance/verify_agent_skills.py
uv run python -m scripts.governance.igx_gov doctor
```
