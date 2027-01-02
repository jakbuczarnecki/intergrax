# Adaptive Harness publication package: delta confirmation of the round 2 review

| Item | Value |
|---|---|
| Verdict | **PASS.** The round 2 verdict stands for the final SHA below |
| Audited SHA of round 2 | `c599277e982c94a8bd885cd4385eba4e3d45ed73` |
| Final SHA | `0456563dab88b0c4981c6dd1aa65a8de9418f8f0` (head of pull request 2461) |
| Commits between | `1a1b51c09bb2c0bbec46d0963384ba655222e55b`, `2b969cc587dd74fac1efe9bb36cf8ba9e033028b` |
| Base | `development` at `8bc5728e1caf56bc30034f9d2b6da116d8e67add`, fully contained in the final SHA |
| Specification | `docs/project/maintainers/delivery-specifications/ADAPTIVE_HARNESS_DELIVERY_SPECIFICATION.md` |
| Date | 2027-01-02 |
| Supersedes | My delta report for `2b969cc587` (`STANDS WITH CONDITIONS`, MAJOR D-1 open), SHA-256 `da97e66db2dbb6474f7906d907887b6128a96ac77e07e45a945a29c1b1dbc772` |
| Reviewer | An automated agent (`independent-quality-auditor`) in a separate session. Not a human and not an external organisation. It implemented nothing in this package |

Scope: only the change from the audited SHA to the final SHA, and the GitHub checks at the final SHA. Round 2 is not repeated.

## 1. The delta

- The history is linear, three commits. Four files differ: the review record (+146) and three test files.
- The review record is byte-identical to the round 2 report, SHA-256 `eb09fdce24e950a61f4e2dee6cfb379302bac2062b134bea83fb67036c4c1532`.
- Nothing changes in `intergrax/`, `agents/`, `applications/`, `scripts/`, `.github/` or `governance/`. No held path, `HPX-0001` entry, gate or guard changed.

## 2. The moved Claude adapter test (`2b969cc587`)

Accepted. An AST comparison shows an identical function. It needs the `anthropic` SDK, which `adas-tests` does not install, so it always skipped there and gave no evidence. I ran it with the SDK (0.76.0, in-process transport) at `2b969cc587`: 1 passed. The file is unchanged since.

**D-2, MINOR, open.** Only this test checks that the real Claude adapter records usage under the priced route, and an ordinary pull request does not run it with the SDK. This was so before the move. The price values themselves are asserted in a test that `adas-tests` runs.

## 3. D-1 (MAJOR): closed by `0456563dab`

At `2b969cc587` the `adas-tests` job failed 6 tests of `tests/integration/runtime/adaptive/agent_design_search/test_ahs_w8_04_scenario_runner.py`. The test compared real elapsed time, so one slow call could make the search abstain. I reproduced this: a stall of 1 s in one candidate execution gave the same 6 failures. GitHub recorded no latencies, so a slow runner as the cause of that one failure is an inference.

The fix replaces real pauses with a virtual clock that only the fake model moves. I checked each claim of the implementer myself:

| Point | How checked | Result |
|---|---|---|
| Scope | AST comparison with `2b969cc587` | The set of 64 assertions and the 7 `pytest.raises` are identical. No test function was added, removed, skipped or marked. Only the fake adapter, the `_lab` helper and one test's fake answers changed |
| Count | pytest, and the GitHub log | 23 tests, 23 passed |
| Robust against a slow machine | My own injection: a real stall of 2 s in the second answer for one search case, the same call that broke the old version | 23 passed |
| Robust elsewhere | My own injection: real stalls of 0.7 s at a random 4% of all model calls, including tasks outside the search | 23 passed |
| Still sensitive to a real regression | My own injection: 2 s on the virtual clock at the same call | 6 failed, the same 6 tests. The latency comparison is still exercised |
| Tolerance still in effect | 0.05 s on the virtual clock, below 20% | 23 passed |
| Reach of the clock | Code reading | It replaces only the name `time` in `canonical_execution_adapter`, under `monkeypatch`. That module uses it only for the two readings of scenario latency. Its deadline uses `request.clock`. Leases and expiry are not touched |

The holdout latency in `scripts/qualification/ahe_w7/lab_host.py` is still measured in real time. The second injection shows no effect on these tests. `test_ahs_w7_lab_host_path.py` already used the same method for its search test, so the fix introduces no new practice.

## 4. GitHub checks at the final SHA

| Check | Result |
|---|---|
| `adas-tests` (run 53222480778) | pass: 2559 passed, 0 skipped. The zero-skip proof step passed |
| `held-path-freeze`, `conformance`, `ci-smoke`, `boundary-gates`, `governance-changes`, `governance-policy-pin`, `enterprise-debt-register`, `ent-audit-pr-gate` | pass |
| `governance-fast` | fail: 8 failed, 4993 passed, 2 skipped. The same 8 tests fail on `development` at the base SHA (run 53200523827). Pre-existing and informational |
| `arch-freeze-manifest-drift` | fail: `layer_manifest.json` differs from its regeneration. Caused by the package, disclosed, informational. It is green on `development` today and turns red there with this merge |

"Informational" means listed in `informational_checks` of `governance/merge_policy/protected_paths.yaml`.

## 5. What I ran at the final SHA

| Check | Result |
|---|---|
| Held-path guard, real and simulated | exit 0, 119 held paths changed, 0 without a valid exception |
| `tests/unit/governance/test_pfp_post_freeze_policy_gate.py` | 64 passed |
| `test_ahs_w8_04_scenario_runner.py` | 23 passed, plus the four injections of section 3 |
| `test_ahs_w7_lab_host_path.py` and `test_claude_usage_pricing_contract.py` | 46 passed, 1 skipped (the moved test, no SDK) |
| `ruff check`, `ruff format --check` on the changed test file | pass |

Not checked: full CI, a local run on Linux, every other test file for timing dependence, W7 holdout data.

## 6. Validity

The verdict holds for `0456563dab88b0c4981c6dd1aa65a8de9418f8f0`. It also holds for a later head whose only further changes are:

- this file, added verbatim under `docs/project/maintainers/qualification/`, and
- a conflict-free merge of `development` within the limits of section 7 of the round 2 report.

At such a head the guard must exit 0, the policy gate test must pass completely and `adas-tests` must be green with zero skips. The other limits of that section stay in force, including no squash and no rebase. Any other change voids this verdict.

This report grants no exception and changes no gate. AHE-G4 stays `FAIL`, and production activation stays prohibited.

**Verdict: `PASS`. Open BLOCKER: none. Open MAJOR: none. Open MINOR: D-2 and those carried from round 2 (N-2, N-3, N-4, N-6, N-8, R2-1 to R2-7).**
