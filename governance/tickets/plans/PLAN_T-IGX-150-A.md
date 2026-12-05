# PLAN T-IGX-150-A | II-W0-05 prerequisites: P03 long paths and the qdrant extra in CI

## Purpose

Remove two known, non-candidate causes of red qualification rows before a new II-W0-05 candidate is frozen
(`PLAN_T-IGX-079-E.md`, Amendment 01).

## Causes (observed 2026-12-05)

1. `testing_support/change_safety/evidence/p03.py::show_bytes` runs `git show <sha>:<path>`. On Windows without
   long-path support git stats repository root plus that spec; at 266 characters it exits 128
   (`Filename too long`) and the verifier reports `artifact missing @ evidence HEAD`. At 251 it reads the blob.
   The same command with `-c core.longpaths=true` exits 0. The node
   `test_mode_a_automation_first_scoped_final_passes` fails this way from a long worktree root.
2. `.github/workflows/unit-tests.yml`, job `gate-governance-tier`, syncs `--extra dev-ci` only, so
   `check_application_production_gates.py` has no `qdrant-client` (ENT-A-PRD-01 exit 1). With
   `--extra vector-qdrant` alone the gate exited 0 at `20cfb16b8`.

## Write set (exact)

- `testing_support/change_safety/evidence/p03.py`
- `tests/qualification/evol_x/gates/test_evol_x_p03_integrity.py`
- `.github/workflows/unit-tests.yml`
- `tests/unit/runtime/architecture/test_unit_certification_environment_contract.py`
- `scripts/ci/run_regression_gate_ci.py`
- `governance/tickets/T-IGX-150-A.md`
- `governance/tickets/plans/PLAN_T-IGX-150-A.md`

## Changes

1. `p03._git` runs `["git", "-c", "core.longpaths=true", *args]`. No other behaviour change; a non-zero git exit is
   still reported as before (fail-closed).
2. The sync step of `gate-governance-tier` becomes `uv sync --extra dev-ci --extra vector-qdrant --frozen`.
   No other job, no `pyproject.toml` or `uv.lock` change.
3. The local mirror `_gate_governance_tier_job` in `scripts/ci/run_regression_gate_ci.py` uses a tier-specific sync
   step with the same extras; the shared `_uv_sync()` helper and other jobs are unchanged.

## Tests (RED before the change, GREEN after)

| Test | RED before |
|------|------------|
| `test_p03_git_reader_enables_long_paths`: capture the argv of `p03.show_bytes`; it starts with `git -c core.longpaths=true` | every platform |
| `test_p03_show_bytes_reads_blob_beyond_max_path`: temporary repository with nested directories where root plus path is about 240 characters and root plus `<sha>:<path>` exceeds 270; `show_bytes` returns the committed bytes | Windows without long-path support; Linux passes both before and after |
| `test_governance_tier_job_syncs_vector_qdrant`: the `gate-governance-tier` job text contains the new sync line | every platform |
| `test_local_governance_tier_job_syncs_vector_qdrant`: the sync step of `_gate_governance_tier_job()` contains `--extra vector-qdrant`, `_uv_sync()` does not | every platform |

## Verification commands

1. `uv run pytest tests/qualification/evol_x/gates/test_evol_x_p03_integrity.py tests/unit/runtime/architecture/test_unit_certification_environment_contract.py tests/qualification/ebh_7/test_ebh_7_b6_junit_skip_disposition_gates.py -q`
   from a worktree whose root path is at least 37 characters on Windows.
2. `uv sync --extra dev-ci --extra vector-qdrant --frozen`, then
   `uv run --frozen python scripts/gates/check_application_production_gates.py` and
   `uv run --frozen python scripts/maintenance/check_environment_conformance.py --profile ci`.
3. `uv run python -m scripts.governance.igx_gov ticket`.

## Acceptance

- The four new tests are shown RED before and GREEN after (the Windows-only one on Windows).
- All P03 integrity nodes pass from the long worktree root.
- Both checks of command 2 exit 0 and `uv.lock` is unchanged.
- `gate-governance-tier` runs only on `workflow_dispatch` with profile `full`, so pull requests skip it. A green
  dispatch run on the PR or merged head is required before `closed`; until observed it is recorded as an open item
  and CI evidence is not claimed.
- Independent read-only review of the diff.

## Out of scope

`intergrax/`, `agents/`, `applications/`, other workflow jobs, long paths in test helpers that run `git add`,
global or repository git configuration, `LongPathsEnabled`, qualification predicates, EVOL-X baselines,
II-W0-05 candidate freeze, G6.

## Rollback

Revert the single implementation commit.
