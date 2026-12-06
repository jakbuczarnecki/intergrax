---
description: InterGRAX Delivery DevOS agent roles and handoff routing
loading: auto
---

# Agent roles (Delivery DevOS)

SSOT: [`governance/agent-control-plane/role_registry.yaml`](../../governance/agent-control-plane/role_registry.yaml).

| Operator intent | Role | Load skill |
|-----------------|------|------------|
| Unclear / multi-step | `orchestrator` | `@igx-devos-qc-orchestrator` |
| Plan or scope only | `architect-planner` | `@igx-devos-role-architect` |
| Implement package | `implementer` | `@igx-devos-package-delivery` |
| Verify / pytest | `tester` | `@igx-devos-role-tester` |
| Review diff | `reviewer` | `@igx-devos-role-reviewer` |
| Open PR | `delivery-closure` | `@igx-devos-github-pr-workflow` |
| G6 / audit campaign | `independent-quality-auditor` | `@intergrax-independent-audit` |

**Handoff chain:** mandate + traceability record → in_progress (implementer) → quality_gate (tester checkpoint) → independent review (`Review: PASS`) → guarded merge. A G6 audit only when the mandate or a protected path requires it.

Subagents: follow `subagent_role_map` and `@igx-devos-parallel-orchestration`. Parent owns commits and `Ref:` trailers.

Default session role when unspecified: **orchestrator** (see root `AGENTS.md`).
