# PLAN T-IGX-122-A — Collect ADAS unit and integration tests on pull request and push CI

## 0. Basis

- Batch W1-B04 of the AHE roadmap execution plan (`AHE_ROADMAP_EXECUTION_PLAN.md`), launch gate LG-03, OQ-08 option a.
- Operator decisions, relayed by the AHE orchestrator session (2026-12-04): D-03 a) run W1-B04 now as its own pull request to `development`; D-04 a) R-07 closes with push CI green plus an owner disposition of the red nightly Enterprise audit recorded in the ticket; a green nightly run is not required.
- Pin: `ababd286a82b53515adcb4c871914636a7658914`.
- R-08 at the pin: no push or pull request job selects the ADAS tests (explicit path lists; push run `47291823485` lists no ADAS node).

## 1. Change

Append one job, `adas-tests`, at the end of `.github/workflows/unit-tests.yml`. The diff is purely additive.

- Triggers: pull request, push to `main` or `development`, and `workflow_dispatch` with profile `smoke` (same condition as `ci-smoke`).
- Selection: directories `tests/unit/runtime/adaptive/agent_design_search` and `tests/integration/runtime/adaptive/agent_design_search`; subdirectories such as a later `security/` are collected automatically. No marker, ignore or module filter.
- Node IDs appear in the log (`-v`); JUnit is uploaded as an artifact.
- The job fails if any test is skipped or if either tier has no executed test case.
- Pinned action SHAs are the ones already used in the workflow.

## 2. Write set

- `.github/workflows/unit-tests.yml`
- `governance/tickets/T-IGX-122-A.md`
- `governance/tickets/plans/PLAN_T-IGX-122-A.md`

## 3. Test contract

- Local: YAML parse of the workflow and dry run of the assert step against synthetic JUnit files; `uv run python -m scripts.governance.igx_gov ticket`. The ADAS suite is not run locally.
- Pull request CI: job `adas-tests` succeeds and lists ADAS node IDs from both tiers.
- Push CI after merge: same job succeeds on the published SHA; record run id, SHA and test count.

## 4. Stop rule

If `adas-tests` is red, stop and classify. A fix belongs to the ADAS owner under a separate scope. No skip, xfail, deselection or `continue-on-error`.

## 5. Out of scope

Any existing job, trigger or filter; any test, conftest, `pyproject.toml`, script or product change; branch protection and integrator profile settings; the nightly Enterprise audit itself.
