# WP-H addendum: G-24 at T4 `277d417a70050850833c078bab1818be92d36145` (AFS-W7-05-P323)

Recorded from the independent row auditor's reply (item id in the title).

**Verdict: G-24 is CLOSED (satisfied) at T4 `277d417a70050850833c078bab1818be92d36145`.** It moves from NOT DETERMINABLE (class E) to evidenced. My verdict file is unchanged.

**Basis** (run 52013211953, job `g24-single-process`, success):
- The job log shows `HEAD is now at 277d417a7` and `SHA under test: 277d417a70…`, followed by a frozen `uv sync`.
- It ran `uv run pytest tests/qualification/compat_x tests/contract/core --junitxml=g24.xml` with no `-n`: `collected 465 items`, 465 passed.
- `g24.xml` shows 465 tests with 0 failures, errors or skips. It covers all 27 `compat_x` test files and the one `tests/contract/core` file (30 cases).
- The digest you gave (`sha256:f084f806e6b614522549143ae6372fd47e32d97e7bd476bba025fc7708a83805`) matches both the upload step's log line and the artifact API.
- My own diff of T3..T4 outside `docs/` shows four files: three under `compat_x` (one of them a fixture) and the `prod_q` test. No product, script or workflow file changed.

**Against my T3 requirement:** the command matches, with `--junitxml` added. The `IGX_OPERATOR_HEAVY_TESTS=1` prefix only applies to the local guard, so CI does not need it.

The red I recorded at T3 is gone at T4: `rp4_pin_negatives` passes 8 of 8 and `p7_repin_delta` 26 of 26. The same run covers the 15 `compat_x` files I had not run.

**What differs or limits the claim** (none of these changes the verdict):
- **Order:** only one order was run, and `contract/core` ran last (cases 435–464). This meets the single-process run I asked for, but does not show that any order is safe.
- **Environment:** the run used Linux with Python 3.12.3 and provider extras, not the original Windows environment or a `dev-ci`-only sync. My T3 file did not require either.
- **Run wrapper:** the run as a whole concluded `failure` because `reg07-delta` had 2 failed tests, which is outside G-24. I did not assess them.
- **Workflow source:** `arch-freeze-m3-evidence` is a `pull_request` run from branch `afs-w7-m3-evidence-run` (head `70ea1ad6bd`), not `ci full`. The job itself checks out T4 and asserts the SHA.

**Not verified:**
- I did not re-hash the downloaded files against the digest.
- I reran no tests.
- I did not re-rule the 26 rows or re-audit their carry-forward from T3 beyond the file list above.
- The record beside KR-15 that my T3 file asked for (the run identifier) is not written, since I was told to commit nothing.

DONE: G-24 CLOSED at T4 `277d417a70` on run 52013211953 (465 passed, one process); nothing committed
