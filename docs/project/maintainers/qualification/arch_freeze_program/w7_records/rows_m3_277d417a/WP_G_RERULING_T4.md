# WP-G addendum: FRZ-SEC-05 at T4 `277d417a70050850833c078bab1818be92d36145` (AFS-W7-05-P322)

Recorded from the independent row auditor's reply (item id in the title).

**FRZ-SEC-05 at T4: PASS** (architecture part). The E2B, Modal and Daytona part stays `NOT_CLAIMED` (OD-AF-18, X-2). With this, my WP-G rows read SEC 10/10 and TEN 12/12, taking your carry-forward audit for the other rows.

**Basis**
- **Run:** 52013211953, job `physq-replay`, attempt 1, success. The log prints `SHA under test: 277d417a70…`, and `environment.txt` records the same SHA.
- **Result:** `physq.xml` shows 12 tests, 0 failures, 0 errors, 0 skipped, including `test_physical_egress_causal_proof_end_to_end`. It ran under `sudo` on `ubuntu-24.04`.
- **Causal proof:** the control phase reaches both hosts. With the policy applied, the allowed host is reachable, the denied host is not, the redirect does not escape and attestation correlation is `PASS`. All three sessions were destroyed.
- **Digest:** the GitHub artifact API and the job log both give `sha256:a630c96d9661411cd57f007266847f685bc942232802b19d25d9b107dd8a3527`, matching yours.
- **Rest of the row:** the admission, isolation and logical deny-all results carry from T3. `git diff --stat ef79ae447d 277d417a70 -- . ':!docs'` lists only 4 files under `tests/` (`compat_x` with its fixture, and `prod_q`), none of them sandbox files.

**Against my T3 closing condition**
The substance is met: the named test file ran once at this pin, as root, on a GitHub Ubuntu runner. These points differ:
1. The proof branch is not "M3 plus the workflow file". Head `70ea1ad6bd` is not a descendant of T4 and differs from it in docs and tests as well. The job checks out T4 explicitly, so the tested content is T4.
2. The trigger was `pull_request` on PR #2348 (open, "do not merge"), not a `workflow_dispatch` run from `development`. The workflow has not been added to `development`, although OD-AF-41 ruling 7 says it "is added after M3 under the `.github/` allowlist".
3. The run as a whole concluded `failure` because job `reg07-delta` failed. That does not affect this job.
4. OD-AF-41 ruling 7 authorises **one** replay. Runs 51959818443 and 51960467859 had already replayed at `ef79ae447d` (80 tests, 0 failed, 0 skipped, causal proof passed), so this is at least the third since that M3 candidate. Whether the authorisation covers this is for you or the Operator to settle; OD-AF-82 does not.
5. T4 ran only the qualification file, not `test_reference_substrate_lifecycle.py`. My condition did not require it. The `ef79ae447d` runs executed more tests (80), and the sandbox paths are unchanged to T4.

**Not verified**
- I did not recompute the artifact digest from the zip, as only extracted files are on disk.
- I read the workflow file at `70ea1ad6bd`, not at the pull request's merge ref that GitHub actually runs.
- I did not download the `ef79ae447d` replay artifacts (log lines only) or confirm which files made up their 80 tests.
- I reran no tests and did not check the other jobs or rows.

DONE: FRZ-SEC-05 PASS at 277d417a70 (provider part NOT_CLAIMED, X-2); replay-count point (4) flagged for decision
