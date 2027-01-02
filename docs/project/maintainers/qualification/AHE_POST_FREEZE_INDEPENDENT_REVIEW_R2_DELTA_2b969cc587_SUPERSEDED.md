# Adaptive Harness publication package: delta confirmation of the round 2 review

| Item | Value |
|---|---|
| Verdict | **STANDS WITH CONDITIONS.** The round 2 `PASS` on product code, held paths and governance stands. Commit `2b969cc587dd74fac1efe9bb36cf8ba9e033028b` itself must not be merged while finding D-1 is open |
| Audited SHA of round 2 | `c599277e982c94a8bd885cd4385eba4e3d45ed73` |
| Report added in | `1a1b51c09bb2c0bbec46d0963384ba655222e55b` |
| Candidate | `2b969cc587dd74fac1efe9bb36cf8ba9e033028b` (pull request 2461) |
| Base | `development` at `8bc5728e1caf56bc30034f9d2b6da116d8e67add`, fully contained in the candidate |
| Specification | `docs/project/maintainers/delivery-specifications/ADAPTIVE_HARNESS_DELIVERY_SPECIFICATION.md` |
| Date | 2027-01-02 |
| Reviewer | An automated agent (`independent-quality-auditor`) in a separate session. Not a human and not an external organisation. It implemented nothing in this package |

Scope: only the change from the audited SHA to the candidate, and the state of the GitHub checks at the candidate. Round 2 is not repeated.

## 1. The delta

- The history is linear: `c599277e98`, `1a1b51c09b`, `2b969cc587`. Three files differ: the review record (+146), the ADAS test file (-38) and the new adapter test file (+55).
- The review record is byte-identical to the round 2 report, SHA-256 `eb09fdce24e950a61f4e2dee6cfb379302bac2062b134bea83fb67036c4c1532`.
- `2b969cc587` changes nothing in `intergrax/`, `agents/`, `applications/`, `scripts/`, `.github/`, `governance/` or `docs/`. No held path, `HPX-0001` entry, gate or guard changed. The freeze record names neither test file.
- An AST comparison shows that the moved function is identical and that nothing else in the old file changed. The marker is now `unit` instead of `integration`.

## 2. Judgement of the moved test

The move is accepted.

- `adas-tests` installs only `dev-ci`, which has no `anthropic` SDK. The test always skipped there, so it never gave evidence in that job. The zero-skip demand itself is unchanged.
- The implementer could not run the test with the SDK. I did, with `anthropic` 0.76.0 from an existing environment and an in-process transport: 1 passed, also with the selection `-m "gate and not no_ci"`.
- The price values stay asserted in `tests/unit/runtime/execution/budget/test_ahs_xp_02_price_table_and_durable_owner.py`, which `adas-tests` runs.

**D-2, MINOR.** Only the moved test checks that the real Claude adapter records usage under the priced route. It now runs with the SDK only in the integrations shard of the manually dispatched `full` profile. An ordinary pull request does not exercise this link. It did not before either, so the move loses nothing.

## 3. Finding D-1, MAJOR: a blocking CI test depends on wall-clock timing

**Fact.** `adas-tests` at the candidate (run 53217224139) ended with 6 failed and 2553 passed. All 6 are in `tests/integration/runtime/adaptive/agent_design_search/test_ahs_w8_04_scenario_runner.py`. At `1a1b51c09b`, with the same product code and the same file, all 23 tests of that file passed (run 53215239170), and the job failed only on its zero-skip proof. The result is therefore nondeterministic. The moved test did not cause it.

**Cause, reproduced.** The reference run compares real elapsed time. The LAB host tolerates a 20% rise of mean or p95 latency over the baseline. The fake model holds that margin with a fixed pause of 0.3 s on the first answer for each case. One slow execution of a candidate uses the margin up, the comparison abstains, and no proposal is prepared.

| Experiment: one delay on one candidate execution in the measured search | Result |
|---|---|
| 0 s and 0.25 s | candidate selected, proposal prepared |
| 0.6 s, 1.0 s and 2.0 s | `the search abstained (safety_failure)`, no proposal: the message seen on GitHub |
| 1.0 s, real test file run by pytest | 6 failed, 17 passed: the same 6 tests as on GitHub |

In the stored report of the run with the 1.0 s delay, the comparison of the good candidate abstained (`comparison_abstained`, search decision `comparison_evidence_insufficient`) and no failed case is recorded for it. The label `safety_failure` comes from a different, weak candidate that fails in healthy runs too. It does not mean that the good candidate was unsafe.

**Limit of the proof.** The GitHub log holds no latency values. That a slow runner caused this particular failure is an inference from the identical message and the identical set of tests. Without an injected delay, 21 of 21 local runs succeeded.

**Judgement.**

- This is not a product defect. The run fails safely: it abstains, prepares no proposal and activates nothing. `docs/project/maintainers/qualification/ahe_w8/AHS_W8_04_SCENARIO_RUNNER.md` already says that latency noise can cause an abstention.
- It is MAJOR as a test defect. `adas-tests` runs on every pull request and on every push to `development`. It is not in `informational_checks` of `governance/merge_policy/protected_paths.yaml`, so a red result blocks merging. This test file is not on `development` yet. Publishing it as it is would make a blocking check fail at random for unrelated work.
- I missed this in round 2. That report listed Linux and full CI as not checked, but did not name the timing dependence of this test as a risk.

A rerun that happens to be green does not close D-1.

## 4. Other red checks at the candidate

- `governance-fast`: 8 failed. The same 8 tests fail on `development` at `8bc5728e1c` (run 53200523827). Pre-existing, and informational under the merge policy.
- `arch-freeze-manifest-drift`: red because `layer_manifest.json` differs from its regeneration. It is green on `development` today, so this merge turns it red there. The package discloses this, and the check is informational. The delta does not cause it.
- Green: `held-path-freeze`, `conformance`, `enterprise-debt-register`, `ent-audit-pr-gate`, `governance-changes`, `governance-policy-pin`, `ci-smoke`, `boundary-gates`.

## 5. What was run at the candidate

| Check | Result |
|---|---|
| Held-path guard, real and simulated | exit 0, 119 held paths changed, 0 without a valid exception |
| `tests/integration/runtime/adaptive/agent_design_search/test_ahs_w7_lab_host_path.py` | 46 passed, 0 skipped |
| `tests/unit/llm_adapters/test_claude_usage_pricing_contract.py` | 1 skipped without the SDK, 1 passed with it |
| `tests/unit/runtime/execution/budget/test_ahs_xp_02_price_table_and_durable_owner.py` | 31 passed |
| `test_pfp_post_freeze_policy_gate.py` | 64 passed |
| Em dash ratchet | 3 passed |
| `ruff check` and `ruff format --check` on both changed test files | pass |
| W8-04 reference run, repeated without a delay | 21 of 21 succeeded |
| W8-04 reference run with an injected delay | section 3 |

Not checked: full CI, a local run on Linux, other test files for the same kind of timing dependence, W7 holdout data.

## 6. Conditions

The round 2 `PASS` applies to a later head only if all of these hold:

1. D-1 is fixed by a change in `tests/` only. The fix does not skip, delete, deselect or automatically rerun a test, does not weaken an assertion, and does not change the product tolerance. A change in `scripts/` or another held path needs a new exception and a new review.
2. The fix is demonstrated: the file passes completely with a delay of 2 s injected into one candidate execution of the measured search.
3. Somebody other than the implementer of the fix confirms points 1 and 2.
4. `adas-tests` is green at the exact head to be merged, with zero skips.
5. At that head the held-path guard exits 0 and the policy gate test passes completely.
6. Apart from that fix, this file added verbatim, and a conflict-free merge of `development` within the limits of section 7 of the round 2 report, nothing else changes.
7. The other limits of that section stay in force, including no squash and no rebase.

If any point fails, the verdict does not stand for that head.

This report approves no merge and grants no exception. It changes no gate: AHE-G4 stays `FAIL`, and production activation stays prohibited.

**Verdict: `STANDS WITH CONDITIONS`. Open BLOCKER: none. Open MAJOR: D-1. Open MINOR: D-2 and those carried from round 2 (N-2, N-3, N-4, N-6, N-8, R2-1 to R2-7).**
