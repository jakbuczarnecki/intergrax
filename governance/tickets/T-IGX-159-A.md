# T-IGX-159-A | DXA-03 Public README redesign

## Scope

Documentation-only delivery of DXA-03 of the INTERGRAX - DEVELOPER EXPERIENCE & ADOPTION Master Roadmap v1.0: a
redesigned root `README.md` (Quick Start in the first 40 lines, honest evidence examples, differentiators with stated
boundaries, scenario status, compact navigation, current status, licence and community routes) and the directly
relevant onboarding and licence-consistency corrections (LKW Quick Start permission notice, Builder Quick Start branch
baseline, obsolete licence headers of PROOFS.md and WHY_INTERGRAX.md), with the matching status-register update in the
roadmap. No LICENSE, product code, CI, governance policy or repository-setting change. Exact write set and tests are in
the plan.

## Plan digest

Plan digest: 881c56c62f4b0e2acd787a7c7cbfaa33626698eefe796568d27acabba7f0ccb2
Plan: governance/tickets/plans/PLAN_T-IGX-159-A.md

## Approved

Approved: operator @ 2026-12-06T11:40:00+01:00
Recorded by delegate session dxa03-approval (local_c54f8880-90ec-4b9d-8aa6-62f2104d0a9f) on the Operator's chat instruction of 2026-12-06 ("Approve plan", the Operator's reply button in the orchestrator chat after the plan digest was presented), for plan digest 881c56c62f4b0e2acd787a7c7cbfaa33626698eefe796568d27acabba7f0ccb2.

Implementer session: local_d58eeb51-8944-4d84-a3b7-b8b38f7859ee


## Content relocation map

Old README sections (at `development` 4c497f5c5) removed or reduced, and where the content lives.

| Old README section | Canonical destination |
| --- | --- |
| Choose your path | README "Choose your route" |
| Why this matters | README "Why Intergrax?" and `docs/project/overview/WHY_INTERGRAX.md` |
| Explore Intergrax | README "Choose your route" and "Explore the Intergrax Platform" |
| Real problems. Executable evidence. / Featured scenario / Scenario Factory | README "Real-world scenarios"; `docs/project/proofs/PROOF_LIBRARY.md` |
| Local Knowledge Workspace (product workflow, Product and Governed Evidence Quick Starts) | README "Quick Start" and "See Intergrax in action"; `applications/local_workspace_application/docs/product/QUICKSTART.md`; `applications/local_workspace_application/docs/proof/GOVERNED_HYBRID_KNOWLEDGE_PROOF.md` |
| Try LKW / LKW routes / proof families | README "Quick Start" and "Choose your route"; `docs/project/proofs/PROOFS.md` |
| Explore the Intergrax Platform (long domain map) | README compact domain table; `docs/project/architecture/ARCHITECTURE_OVERVIEW.md` |
| One execution model across the platform | `docs/project/architecture/UNIFIED_EXECUTION_ARCHITECTURE.md` |
| Decision quality before execution | `docs/project/architecture/DECISION_SYSTEM.md` |
| AI execution should not be a black box | `docs/project/architecture/GOVERNED_EXECUTION.md`; `docs/project/architecture/OBSERVABILITY.md` |
| Responsibility model | README intro ("product owns meaning; platform owns enforcement"); `docs/project/overview/WHY_INTERGRAX.md` |
| Platform capabilities / Future strategic directions | kept in README (anchors preserved) |
| North Star: Autonomous Organization | `docs/project/architecture/AUTONOMOUS_WORK.md`; residual: long narrative dropped from the README |
| License and collaboration | README "Community and licence" |

## Test contract

- `uv run python scripts/governance/sync_agent_env.py --check`.
- `uv run python -m scripts.governance.igx_gov ticket`.
- `git -c core.whitespace=cr-at-eol diff --check origin/development...HEAD`.
- Link, image-path and anchor check of the changed files; launcher-path and expected-marker check.
- `uv run pytest tests/unit/governance/test_pdc_x_inventory.py` and the README/builder contract tests against the
  baseline failure list.

## Out of scope

DXA-04..DXA-13, LICENSE, other licence headers, broader navigation, recorded demos, flagship selection, repository
homepage and GitHub settings, product code, architecture documents, `.github/`, governance policies, hooks, role
registry, agent configuration, GitHub settings, any field of another ticket.

## Lifecycle state

plan_approved
