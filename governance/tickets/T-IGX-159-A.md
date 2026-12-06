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
