# Enterprise Campaign: mandate proposal (not in force)

**This file grants nothing.** It is a draft for the Operator. A mandate exists only as a file in `governance/mandates/` on `origin/development`, published by the Operator, in the schema described in [`governance/mandates/README.md`](../../../../governance/mandates/README.md). It is not part of the product roadmap.

## Operator decision packet

| # | Decision | Proposed | Effect if refused |
|---|---|---|---|
| D1 | Issue one mandate M-003 for the whole Enterprise Campaign. | Issue after the roadmap is merged. | No autonomous EC work is authorized. |
| D2 | Budget. | As M-002: no separate money cap, inside the existing plan and shared environment policy, pause at the usage limit, no paid overage or new vendor. | Mandate cannot be completed. |
| D3 | Validity. | From signature to 2027-06-30. | Mandate cannot be completed. |
| D4 | Initial strict GCA governance behaviour (written into EC-07). | Logging, alerting, blocking; history window 20; no default thresholds. Blocking happens only on an actual `BLOCK` decision. | EC-07 must be redefined. |
| D5 | EC-06 design limits. | Close the UAEP and terminal-event-ordering gaps (in EC-06); keep the other three under the conditions in roadmap section 6. | EC-06 must be redefined. |
| D6 | R19. | Original definition kept as source; product conditions separated from historical procedure (trace); owner bindings retained. | R19 classification stays open. |
| D7 | Held-back items. | Keep A4-040 and the GCA strict serving command held under ARCH-FREEZE. T-IGX-052-E is not held: it is already delivered (PR #993). | See below. |

D7 and the final goal: A4-040 is a mandatory Campaign B finding. While it is held, EC product work (EC-01 to EC-25) can complete with A4-040 recorded as an exact external blocker, but **EC cannot be closed** (EC-26, C01-C03) until ARCH-FREEZE delivers the fix or the Operator accepts an exception. This mandate does not authorize that work. EC closure also waits for external FRZ evidence (C06), IIAC in force (C19) and the ARCH-FREEZE final and freeze candidates.

Decisions that arise only from results (evidence-debt owners and exceptions, BLOCKS impact changes, accepted limitations, scope exclusions) are listed in roadmap section 11 and are not pre-granted.

## Draft mandate

Placeholders in `<>` are the Operator's. Every `version` is the merge commit on `development` that first holds these files; each listed path must exist at that commit. `M-003` is free on `development` as of `2675decd5`. The requirement documents and acceptance records are excluded, so the work they judge cannot change them. The one exception is the evidence-debt register, which EC-14 must update: its closure conditions are read at the pinned version.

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
  - path: docs/project/maintainers/qualification/enterprise_quality_oversight/eqo_closure/EC04_SOURCE_REQUIREMENTS.md
    version: <40-hex sha>
  - path: docs/project/maintainers/qualification/enterprise_quality_oversight/eqo_closure/runs/ec_acceleration_03_4dc76c0e/W4_186_ACCOUNTING.jsonl
    version: <40-hex sha>
  - path: docs/project/maintainers/qualification/enterprise_quality_oversight/eqo_closure/runs/ec_acceleration_03_4dc76c0e/COMPAT_EXACT_DELTA.json
    version: <40-hex sha>
  - path: docs/project/maintainers/qualification/enterprise_quality_oversight/eqo_closure/runs/ec_acceleration_03_4dc76c0e/REPLAY_UNSCOPED_PATHS.jsonl
    version: <40-hex sha>
  - path: docs/project/maintainers/qualification/enterprise_quality_oversight/eqo_closure/runs/ec_acceleration_03_4dc76c0e/REPLAY_SUMMARY.json
    version: <40-hex sha>
  - path: docs/project/maintainers/qualification/enterprise_quality_oversight/campaign_a/findings/FINDINGS.jsonl
    version: <40-hex sha>
  - path: docs/project/maintainers/qualification/enterprise_debt_register/register.jsonl
    version: <40-hex sha>
product_scope: >-
  All Enterprise Campaign product work EC-01 to EC-26 of the listed roadmap: implementation,
  tests, defect fixes, documentation and evidence, up to the closure conditions of its section 12.
  Functionality owned by ARCH-FREEZE or another roadmap is reused, not reimplemented. Not covered:
  the decisions the roadmap reserves to the Operator, any change of the listed requirement
  documents (other than recording evidence-debt dispositions and triage fields in the register, EC-14), A4-040 and the GCA strict production serving command.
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
  - scripts/governance/
  - docs/project/technical/devos/
  - docs/project/technical/guides/AGENT_*
  - docs/project/maintainers/bootstrap/
  - docs/project/technical/guides/CURSOR_TOKEN_SETUP.md
  - docs/project/technical/guides/ENTERPRISE_QUALITY_WORKFLOW.md
  - docs/project/maintainers/plans/*ROADMAP*.md
  - docs/project/overview/*ROADMAP*.md
  - docs/project/maintainers/qualification/scenario_factory_x/r2/SFX_R2_COMMERCIALIZATION_ROADMAP.md
  - docs/project/maintainers/qualification/platform_domain_completeness/PDC_ROADMAP_CLOSURE_TEXT.md
  - docs/project/maintainers/qualification/enterprise_quality_oversight/eqo_closure/runs/ec_acceleration_03_4dc76c0e/W4_186_ACCOUNTING.jsonl
  - docs/project/maintainers/qualification/enterprise_quality_oversight/eqo_closure/runs/ec_acceleration_03_4dc76c0e/COMPAT_EXACT_DELTA.json
  - docs/project/maintainers/qualification/enterprise_quality_oversight/eqo_closure/runs/ec_acceleration_03_4dc76c0e/REPLAY_UNSCOPED_PATHS.jsonl
  - docs/project/maintainers/qualification/enterprise_quality_oversight/eqo_closure/runs/ec_acceleration_03_4dc76c0e/REPLAY_SUMMARY.json
  - docs/project/maintainers/qualification/enterprise_quality_oversight/campaign_a/findings/FINDINGS.jsonl
  - docs/*ARCH_FREEZE*
  - docs/*arch_freeze_program/*
  - docs/project/maintainers/qualification/ENTERPRISE_CAMPAIGN_*.md
  - docs/project/maintainers/qualification/enterprise_quality_oversight/eqo_closure/EC04_SOURCE_REQUIREMENTS.md
operations: [implement, test, push, open_pr, guarded_merge]
budget:
  policy: agent-env/rules/intergrax-core.md
  limits: >-
    No separate Enterprise Campaign money cap. Work runs inside the Operator's existing Claude plan
    and the shared environment policy (test budget, concurrency). At a platform usage limit work
    pauses and resumes in the next window; no paid overage, extra plan or new vendor without a
    separate Operator decision.
valid_from: "<date of signature>"
valid_until: "2027-06-30"
authorization:
  by: Operator
  decided_at: <ISO 8601 with offset>
  statement: <Operator's own words, naming decisions D1-D7>
```

The guarded merge stays subject to the repository merge policy: protected paths are merged by the Operator. `scripts/` and `.github/` are listed because EC gate corrections may need them; the ARCH-FREEZE G2 path freeze still applies.
