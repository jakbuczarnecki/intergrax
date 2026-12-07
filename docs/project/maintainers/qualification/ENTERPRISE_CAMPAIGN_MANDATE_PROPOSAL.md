# Enterprise Campaign: mandate proposal (not in force)

**This file grants nothing.** It is a draft for the Operator. A mandate exists only as a file in `governance/mandates/` on `origin/development`, published by the Operator, in the schema described in [`governance/mandates/README.md`](../../../../governance/mandates/README.md). It is not part of the product roadmap.

## Operator decision packet

| # | Decision | Recommendation | If not decided |
|---|---|---|---|
| D1 | Issue one EC mandate (draft below) after the roadmap is merged. | Issue. | No autonomous EC product work is authorized. |
| D2 | Budget limit text. | Same as M-002: no separate money cap, inside the existing plan and shared environment policy, pause at the usage limit, no paid overage or new vendor. | Mandate cannot be completed. |
| D3 | Validity window. | From signature to 2027-06-30 (as M-002). | Mandate cannot be completed. |
| D4 | Strict GCA production governance behaviour: logging, alerting, blocking actions in that order; history window 20; default execution policy without thresholds. | Accept as the initial production behaviour, thresholds to follow as a separate product decision. | EC-07 cannot be accepted. |
| D5 | Recorded EC-06 limits (UAEP post-run governance unarmed, no replay steps from persisted traces, no default thresholds, terminal event before verdict, no artifact metadata). | Close the UAEP and terminal-ordering gaps inside EC, because they weaken fail-closed governance; accept the other three with owners. | EC-07 cannot be accepted. |
| D6 | EC-19 follows the original R19 text ("Governance and publication"), not the inferred wording adopted earlier; the owner-binding condition is retained. | Accept. | R19 stays formally open. |
| D7 | Held-back items (A4-040, T-IGX-052-E and related parts). | Keep not started. | Same. |

Decisions that arise only from results (evidence-debt owners and exceptions, BLOCKS impact changes, accepted limitations, scope exclusions) are listed in roadmap section 11 and are not pre-granted.

## Draft mandate

Placeholders in `<>` are the Operator's. The two `version` values are the merge commit on `development` that first holds these roadmap files; every listed path must exist at that commit. The identifier assumes M-003 is still free.

```yaml
schema: intergrax.mandate.v1
id: M-003
requirements:
  - path: docs/project/maintainers/qualification/ENTERPRISE_CAMPAIGN_ROADMAP.md
    version: <40-hex sha>
  - path: docs/project/maintainers/qualification/ENTERPRISE_CAMPAIGN_REQUIREMENT_TRACE.md
    version: <40-hex sha>
  - path: docs/project/maintainers/qualification/ENTERPRISE_CAMPAIGN_CLOSURE_CRITERIA.md
    version: <40-hex sha>
product_scope: >-
  All Enterprise Campaign product work EC-01 to EC-26 of the listed roadmap: implementation,
  tests, defect fixes, documentation and evidence, up to the closure conditions of its section 12.
  Functionality owned by ARCH-FREEZE or another roadmap is reused, not reimplemented. Decisions
  reserved in roadmap section 11 are not delegated.
allowed_paths:
  - intergrax/
  - agents/
  - applications/
  - tests/
  - scripts/
  - .github/
  - docs/
  - governance/tickets/
  - "[p]yproject.toml"
  - "[u]v.lock"
excluded_paths:
  - agent-env/
  - .claude/
  - .cursor/
  - .codex/
  - AGENTS.md
  - CLAUDE.md
  - governance/mandates/
  - governance/agent-control-plane/
  - governance/merge_policy/
  - scripts/hooks/
  - scripts/governance/agent_merge.py
  - scripts/governance/igx_gov/
  - scripts/governance/mandate.py
  - scripts/governance/sync_agent_env.py
  - docs/project/maintainers/qualification/ARCH_FREEZE_ROADMAP.md
  - docs/project/maintainers/qualification/ARCH_FREEZE_OPERATOR_DECISION_REGISTER.md
  - docs/project/maintainers/qualification/arch_freeze_program/AF_EXECUTION_AUTHORIZATION_RECORD.md
operations:
  - implement
  - test
  - push
  - open_pr
  - guarded_merge
budget:
  policy: agent-env/rules/intergrax-core.md
  limits: <D2>
valid_from: <D3>
valid_until: <D3>
authorization:
  by: Operator
  decided_at: <ISO 8601>
  statement: <Operator's own words>
```

The guarded merge stays subject to the repository merge policy: protected paths are merged by the Operator. `scripts/` and `.github/` are listed because EC gate corrections may need them; the ARCH-FREEZE G2 path freeze still applies.
