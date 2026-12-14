# AHS-W1-02 CI collection record

Specification: `docs/project/maintainers/delivery-specifications/ADAPTIVE_HARNESS_DELIVERY_SPECIFICATION.md` (AHS-W1-02). PR #1940.

The `adas-tests` job collects the two ADAS tiers and the four adjacent W1 families of `w1_regression_inventory.json` (adaptive_runtime, experiments, evaluation, execution_budget). `test_w1_regression_inventory.py` binds every file of those families to the job selection in `.github/workflows/unit-tests.yml`.

| Run | Commit | Result | Tests | Duration |
|---|---|---|---|---|
| Positive | `059cc2d93` | success | 1280 collected, 1280 passed | pytest 37.78 s; job 1 m 9 s (timeout 10 min) |
| Negative | `a6c6e1730` | failure | 1281 collected, 1 failed, 1280 passed | pytest 37.04 s; job 1 m 7 s |

- Positive run: https://github.com/jakbuczarnecki/intergrax/actions/runs/49226719901 (job 151440778689).
- Negative run: https://github.com/jakbuczarnecki/intergrax/actions/runs/49227375307 (job 151442904762). A deliberate failing test `test_ahs_w1_02_deliberate_red_temporary` was added to `tests/unit/eval/test_eval_report_renderer.py` (evaluation family); the job went red on it. The temporary commit was then reverted by a new commit, no force push.
- Local red check of the binding test: removing `tests/unit/eval/test_eval_runner.py` from the workflow selection made `test_new_families_are_in_the_adas_tests_ci_selection` fail.
- Timing: about 1 m 9 s against the 10-minute job timeout, so the timeout is not a concern.
