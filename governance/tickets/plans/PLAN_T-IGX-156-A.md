# PLAN T-IGX-156-A - governance-fast speed-up (B: B1 single scan, A: pytest-xdist)

Base: `development` @ 56df0c42f54dd964ff18268f1810e5345cfaf02b. Source analysis (read-only, untracked):
`.tmp/session/governance-fast-scope/REPORT.md` (2026-12-06). Environment layer only: no product path
(`intergrax/`, `agents/`, `applications/`), no test removed or deselected, no marker filter, required check name
`governance-fast` unchanged, no ruleset or GitHub settings change, no history rewrite.

## Step-0 facts (at 56df0c42f)

- Job `governance-fast` in `.github/workflows/unit-tests.yml:160-216`, `ubuntu-24.04` (4 vCPU, public repo),
  `timeout-minutes: 15`; the suite step (lines 196-198) runs
  `uv run --frozen pytest tests/unit/governance/ -q --tb=line --junitxml=...` serially (no `-n`).
- Last 30 runs: job median 662 s, max 835 s (65 s under the 900 s timeout); the pytest step is 96% (median 636 s);
  setup about 20 s.
- Collection: 2558 tests in 75 files (junit: 2558 run, 2 skipped).
- Top 3 files take 656 s of 799 s test time: `test_arch_freeze_b1_closed_world_inventory.py` 337 s,
  `test_evol_x_real_repo_fresh_clone.py` 232 s, `test_iiac_g0_inventory.py` 87 s.
- B1 (`tests/unit/governance/test_arch_freeze_b1_closed_world_inventory.py:50-79`): `test_report_only_cli_exits_zero`
  runs the CLI `scripts/governance/arch_freeze_b1_closed_world_inventory.py --report-only` (subprocess) and
  `test_inventory_summary_sha_fields` calls `b1.run_scan(...)` in process: the same full closed-world scan twice
  (about 168 s each). The CLI with `--report-only` calls `run_scan` with the default
  `--audit-baseline-sha` (`DEFAULT_AUDIT_BASELINE_SHA`) and `strict_certify=False`, and writes the same payload to
  `arch_freeze_b1_inventory_summary.json` (`arch_freeze_b1_closed_world_inventory.py:352-353, 394-422`).
- Both test names are cited by records (`IIAC_GLOBAL_AUTHORITY_IMPACT_MATRIX.json`, AF qualification docs) and the
  file by `verify_arch_freeze_plan_traceability.py:974`: names and file path must stay.
- `pytest-xdist>=3.6,<4` is already in the `dev-ci` extra (`pyproject.toml:313`); `evol-x-b4-preflight` already runs
  with `-n auto` (`unit-tests.yml:255`).

## Changes

1. B `tests/unit/governance/test_arch_freeze_b1_closed_world_inventory.py`: one module-scoped fixture runs the CLI
   once (`--report-only`, `--output-dir` in `tmp_path_factory`) and returns the completed process and the parsed
   summary JSON. `test_report_only_cli_exits_zero` asserts `returncode == 0` and `inventory_implementation_sha`;
   `test_inventory_summary_sha_fields` asserts, on the same summary, every field it asserts today
   (`execution_sha`, `inventory_implementation_sha`, `audit_baseline_sha == b1.DEFAULT_AUDIT_BASELINE_SHA`,
   `inventory_digest`, `production_eligible_unverified` present). Both keep `@pytest.mark.slow` and their names.
   No other test changes.
2. A `.github/workflows/unit-tests.yml` (suite step of job `governance-fast` only): add `-n auto --dist loadfile`
   to the pytest command. `loadfile` keeps each module on one worker, so module-scoped fixtures (B1 scan, evol-x
   clones) run once per module as today. Nothing else in the workflow changes; `timeout-minutes` stays 15.

Expected: job about 11 min -> about 3-4 min with the same tests and the same required check name.

## Write set

- `tests/unit/governance/test_arch_freeze_b1_closed_world_inventory.py`
- `.github/workflows/unit-tests.yml` (one line, protected path `.github/`: Operator merge)
- `governance/tickets/T-IGX-156-A.md` (lifecycle, checkpoint)

## Tests (light only)

- `uv run pytest tests/unit/governance/test_arch_freeze_b1_closed_world_inventory.py -q` (one file; runs the B1
  scan once, about 3 min locally).
- `uv run pytest tests/unit/governance/ --collect-only -q -n 0` count stays 2558 (collection only).
- `uv run python scripts/governance/verify_commit_ticket_refs.py --mode push`.
- No directory-wide run and no `igx_gov ticket` regression gate locally; the PR's own `governance-fast` run is the
  proof of A.

## Acceptance

- PR CI: `governance-fast` green, its junit shows 2558 tests and 2 skipped (same as before), job duration recorded
  in the ticket checkpoint (target <= 5 min).
- A second CI run (re-run of the job) also green and with the same counts (isolation check of xdist).
- If xdist shows any shared-state failure: revert change 2 in the same PR and record the fallback (sharded jobs
  behind an aggregator named `governance-fast`) as a follow-up ticket; change 1 stays.

## Out of scope

Skipping tests by path, `-m "not slow"`, moving tests to non-required jobs, timeout changes, `evol-x-b4-preflight`,
`ent-audit-fast`, ruleset edits, other workflows.
