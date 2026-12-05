# PLAN T-IGX-144-A - Make the held-path freeze git-failure test location-independent

Base: `development` @ 93d1efd89. Branch: `igx/t-igx-143-a-freeze-test-hotfix`.
CI hotfix for the push Regression gate run 47490452874 (job `governance-fast`).

## Evidence (2026-12-05)

- `tests/unit/governance/test_pfp_post_freeze_policy_gate.py::test_git_failure_is_an_error` failed with
  `INACTIVE: the held-path freeze is not active; nothing is compared` instead of exit code 2.
- The test expects `tmp_path / "plain"` to be outside any git repository. The repo conftest places pytest basetemp
  under `build/pytest/<id>/` inside the checkout, so `git -C plain rev-parse ...` discovers the parent repository,
  reads its committed INACTIVE record and the guard exits 0.
- The guard `scripts/governance/verify_held_path_freeze.py` is correct and strips `GIT_*` variables, so
  `GIT_CEILING_DIRECTORIES` cannot isolate the fixture.

## Steps

1. Test fixture only: write a `.git` file containing `gitdir: missing-gitdir` into `plain`. Git discovery stops at
   that file and fails with "not a git repository" regardless of where basetemp lives. The assertion (exit code 2)
   is unchanged; the guard is not touched.

## Verification

`uv run pytest tests/unit/governance/test_pfp_post_freeze_policy_gate.py -q`;
`uv run python -m scripts.governance.igx_gov ticket`.
