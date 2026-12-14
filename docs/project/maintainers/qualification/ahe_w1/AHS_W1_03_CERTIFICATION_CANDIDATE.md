# AHS-W1-03: certification candidate with dispositioned red checks

Specification: `docs/project/maintainers/delivery-specifications/ADAPTIVE_HARNESS_DELIVERY_SPECIFICATION.md` (AHS-W1-03; contracts C-DEC, C-RUN; evidence V-RUN, V-DEC).
Sources: `W1_W2B01_CURRENT_STATE.md` sections 3 and 5; `AHE_EXECUTION_REGISTER.md` section 5; owner roles from `../ahe_w0/AHS_W0_02_OWNERSHIP_TABLE.md`.

This record names a certification **candidate** only. It claims no certification PASS; W1-CERT belongs to AHS-W1-05.

## Candidate

- Candidate SHA: `cf0c61d6d2697d0711f81437c2c8c1b599a693e4`, tree `8978dc5526402ba1728f4deb8897f2d31c29df5a` (AHS-W1-02, PR #1940), the `origin/development` head when this record was written.
- Ancestry proof, `git merge-base --is-ancestor cf0c61d6d origin/development`: exit code 0 (ancestor; here the SHA equals the tip).
- Check data: `gh api repos/jakbuczarnecki/intergrax/commits/cf0c61d6d/check-runs` and `gh run list`, read after the runs finished.
- Required checks: the `development` ruleset (id 26771061) holds only `deletion` and `non_fast_forward` rules, so GitHub lists no required status contexts. The guard policy `governance/merge_policy/protected_paths.yaml` (lines 327-347) defines the required checks as `Regression gate / ci-smoke` and `boundary-gates / boundary-gates`, and lists `ent-audit-fast`, `governance-fast` and `evol-x-b4-preflight` as informational. The set used here (all Regression gate jobs plus `adas-tests`, and the guard's `boundary-gates`) is a superset of the guard's required set. The REG section 5 requirement "Green regression gate and enterprise audit on a certification SHA" (`AHE_EXECUTION_REGISTER.md:146`, AUD-09) is a precondition of AHS-W1-05 and is **not met** here: the enterprise audit has no completed result on this SHA.

## Check table (push run on the candidate SHA)

| Check | Result | Run |
|---|---|---|
| Regression gate (workflow) | success | https://github.com/jakbuczarnecki/intergrax/actions/runs/49229948828 |
| adas-tests | success | https://github.com/jakbuczarnecki/intergrax/actions/runs/49229948828/job/151451280569 |
| governance-fast | success | https://github.com/jakbuczarnecki/intergrax/actions/runs/49229948828/job/151451280457 |
| evol-x-b4-preflight | success | https://github.com/jakbuczarnecki/intergrax/actions/runs/49229948828/job/151451280032 |
| governance-policy-pin | success | https://github.com/jakbuczarnecki/intergrax/actions/runs/49229948828/job/151451280328 |
| ci-smoke | success | https://github.com/jakbuczarnecki/intergrax/actions/runs/49229948828/job/151451280284 |
| boundary-gates | success | https://github.com/jakbuczarnecki/intergrax/actions/runs/49229948723 |
| held-path-freeze | success | https://github.com/jakbuczarnecki/intergrax/actions/runs/49229948817 |
| enterprise-debt-register | success | https://github.com/jakbuczarnecki/intergrax/actions/runs/49229948807 |
| arch-freeze-manifest-drift | success | https://github.com/jakbuczarnecki/intergrax/actions/runs/49229948668 |

All other jobs of the run (gate-tests, gate-closeout, qualification jobs and similar) concluded `skipped` by their own conditions; skipped is not green evidence and is not claimed as such.

## Non-green results on the same SHA

| Item | Result | Run |
|---|---|---|
| Regression gate, pull_request event (run on `cf0c61d6d2697d0711f81437c2c8c1b599a693e4`, branch `development`, not on the PR #1940 head `75a06265083f4b46e088f560404bc4de6a72f2c2`): `evol-x-b4-preflight` | cancelled (not failed); `adas-tests`, `governance-fast`, `governance-policy-pin`, `ci-smoke` success in that run. The push-run job of the same name passed | https://github.com/jakbuczarnecki/intergrax/actions/runs/49229960899 |
| Enterprise audit (ENT-AUDIT-X), pull_request event (run on `cf0c61d6d2697d0711f81437c2c8c1b599a693e4`, not on the PR #1940 head): `ent-audit-fast` | cancelled (not failed); `ent-audit-pr-gate` success | https://github.com/jakbuczarnecki/intergrax/actions/runs/49229960736 |
| Dependabot Updates | failure (dependency-update automation, not a gate job) | https://github.com/jakbuczarnecki/intergrax/actions/runs/49229984363 |

## ADAS tests

`adas-tests` (all ADAS unit and integration tests, the adjacent W1 regression families per AHS-W1-02, and the budget-gate files `ue_8b1`, `ue_8b2`, `test_check_budget_enforcement`) is green, with the skip assertion, in both the push and the pull_request run. No ADAS test is red at the candidate SHA; no product or test fix was needed in this PR.

## Red-job disposition table

No required job is red at the candidate SHA. The red items of W1Q section 1 (Regression gate: `governance-fast`, `evol-x-b4-preflight`; Execution failures) are no longer red here:

| Item (W1Q) | State at candidate | Disposition |
|---|---|---|
| Regression gate red (`governance-fast`, `evol-x-b4-preflight`) | success in the push run | Passing at this SHA after intervening development changes; no single PR is attributed here |
| `ue_8b1`, `ue_8b2`, `check_budget_enforcement` | inside `adas-tests`, success | Passing at this SHA; owner domain Execution (W0-02 row 1) |
| `test_tool_loop_integration` orphan basis | not re-verified here; not in a required job | PENDING_OWNER_DISPOSITION (item 2 below) |
| Cancelled `evol-x-b4-preflight` (PR event) | cancelled, push counterpart green | Not a failure; no result is taken from that run |
| Cancelled `ent-audit-fast` (PR event) | no completed result on this SHA | PENDING_OWNER_DISPOSITION (item 1 below) |
| Dependabot Updates failure | failure, not a required job | PENDING_OWNER_DISPOSITION (item 3 below) |

### PENDING_OWNER_DISPOSITION (count 3)

1. `ent-audit-fast` has no completed result on the candidate SHA (REG section 5 asks for a green enterprise audit on a certification SHA). Owner: governance owner of the Enterprise audit workflow. Recommendation: re-run the audit on the candidate SHA or on a later development SHA and record its result before AHS-W1-05.
2. `tests/integration/runtime/test_tool_loop_integration.py::test_orphan_raw_evidence_basis_rejected_before_second_tool` (W1Q section 3, owner Execution / tool loop). It is not in a required job, so its current state is unverified here. Owner: Execution (W0-02 row 1). Recommendation: the Execution owner confirms pass or classifies it as non-ADAS. W1Q section 3 already assigns this test to the Execution / tool loop owner, not to ADAS.
3. Dependabot Updates failure. Owner: dependency or repository-automation owner (no module owner record covers it). Recommendation: classify as a non-required, non-ADAS automation failure.

No owner approval is recorded or implied; no waiver exists or is invented.

## Limits

- Candidate only; no certification PASS (AHS-W1-05).
- Required checks derive from the Regression gate plus `adas-tests`, since the ruleset lists no status contexts; it is a superset of the guard's required checks. The REG section 5 green enterprise audit condition stays open for AHS-W1-05.
- Cancelled pull_request runs are not results; the candidate rests on the push run.
- LAB evidence only; nothing is STRICT or PRODUCT qualified. AUD-08, AUD-11, AUD-12, R-11 and other W1Q section 3 items are outside this task.
