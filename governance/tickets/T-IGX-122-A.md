# T-IGX-122-A — CI: collect ADAS unit and integration tests on pull request and push

## Scope

Batch W1-B04 under Operator launch gate LG-03. CI workflow only; AHE is the requester. Closes residual R-08. Canonical plan: [`plans/PLAN_T-IGX-122-A.md`](plans/PLAN_T-IGX-122-A.md).

Write set:

- `.github/workflows/unit-tests.yml`
- `governance/tickets/T-IGX-122-A.md`
- `governance/tickets/plans/PLAN_T-IGX-122-A.md`

## Plan digest

Plan digest: fd8c27fd08ea6596ebceac3e3bdddc559564b914216bb36a821fa493ef85057e

Plan: governance/tickets/plans/PLAN_T-IGX-122-A.md

## Test contract

- YAML parse of the workflow and dry run of the assert step; `uv run python -m scripts.governance.igx_gov ticket`.
- Job `adas-tests` green on the pull request and on the push run after merge, with ADAS node IDs from both tiers and zero skips.

## Residual disposition

- R-08: closed when the push run lists the ADAS node IDs.
- R-07 (Operator decision D-04 a, relayed 2026-12-04): closes with push CI green for this change plus an owner disposition of the red nightly Enterprise audit (last read run `47261452041` at `0f842fab6`) recorded here. A green nightly run is not required.
- Owner disposition of the nightly Enterprise audit: pending.

## Out of scope

Any existing job, trigger or filter; tests, conftest, scripts, product trees; skip, xfail or deselection; the nightly Enterprise audit itself.

## Approved

Pending - reserved for the Operator.

## Lifecycle state

plan_pending
