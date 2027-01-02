# AHE-W7 gate equivalence record: independent review before W7-PIN

Date: 2027-01-02. Reviewer: the independent evaluator of AHE-W7, session `local_199d7d5a-7ab9-4d87-94ac-d3fc83af89c9`. I took no part in implementing or operating Adaptive Harness and wrote no candidate, experience record or rubric.

Specification: `docs/project/maintainers/delivery-specifications/ADAPTIVE_HARNESS_DELIVERY_SPECIFICATION.md` (1.8a rule 2, 1.8b)

| Object | Value |
|---|---|
| Record | `docs/project/maintainers/qualification/AHE_GATE_EQUIVALENCE_RECORD.md` at PR head `c9b21daa4eb57305de870a20d26ad89a8964853a` (https://github.com/jakbuczarnecki/intergrax/pull/2462, open) |
| Base of the verdicts | `8fb79b51f5b16b7196dc2535acaa848036e61152` |
| Later code | `0456563dab88b0c4981c6dd1aa65a8de9418f8f0`, merged as `f530dfec71fd2a60008dd5d29da40adb6130bfb8`; both trees are identical |
| Where I ran tests | an exported copy of `f530dfec71`, every file compared with its Git blob |

Short paths: `ADS/` = `intergrax/runtime/adaptive/agent_design_search/`, `QUAL/` = `docs/project/maintainers/qualification/`. Code lines are at `f530dfec71`; "record N" is a line of the record at the PR head.

Read-only work: no repository write, no measured run, no model call, no contact with the custodian or the holdout.

## 1. Result

I found no defect in the later code that overturns a gate verdict. The pin still has to wait for two things.

**Blocks the pin**

1. **PR 2462 must be merged, and W7-PIN must be that merge or a later commit.** At `f530dfec71` the gate test `tests/unit/architecture/test_ahs_w8_adas_consumer_boundary.py` fails (1 failed, 10 passed). With the version of the PR head, over the same code, it passes (11 passed).
2. **Four authority acts are missing**: W2-09, W3-05, W5-06 and W6-07 (section 3.2). The existing acceptances are bound to `8fb79b51f5`.

**Blocks the freeze, not the pin**

3. Code SHA cell (`UNSET`, protocol line 233) and the protocol digest. This is part 1.
4. The class-fit check on the current search partition. I found no record of it (section 5, M6).
5. Protocol values still marked PROPOSED: class names (line 31), t and c (lines 122-123), the uniform-draw control.

**Does not block**

- The four allow-list entries (section 4).
- AHE-G4 / W4-04 as a recorded FAIL with deviation A.
- The regression tolerance gap of section 3.3, as long as nothing is activated in production.
- The red checks `governance-fast` and `arch-freeze-manifest-drift`. The record calls them informational; I did not verify their cause.
- The residual risks of section 5.1.

| Gate | May the verdict be cited for the later code? |
|---|---|
| W2-CERT | Yes, as PASS_WITH_FINDINGS (LAB), after the W2-09 act and the merge |
| AHE-G3 | Yes, as PASS_WITH_FINDINGS (LAB), after the W3-05 act and the merge; the finding of 3.3 is added |
| AHE-G4 | Only as the recorded **FAIL** with the Operator's deviation A, after the W5-06 act. Never as a PASS. W4-04 is still `no_effect_shown` |
| AHE-G5 | Yes, as PASS_WITH_FINDINGS (LAB), after the W6-07 act and the merge (criterion W6-01 names the boundary test) |
| W6-06 isolation | Yes, as PASS_WITH_FINDINGS (LAB composition only). Not a production isolation claim and not a closure of AHI-ADAS-90 |

## 2. Method and RERUN rows

**Method: sound for its purpose.** It follows static imports from named seed files and intersects them with the diff. It counts harmless-looking changes as touched, so it errs towards repeating a check. It carries nothing over unchecked (CARRIED 0), so a missed dependency cannot create a false "unchanged".

Limits that remain:

- Files read by path are not followed (record 16 says so). One real case exists: `configs/pricing/model_price_table.json` changed and its digest is pinned in `owner_accounting_factory.py`. I read both: two rows added and the digest updated. No effect on a verdict, because the budget rows were repeated anyway.
- RERUN means "the named tests pass later". It does not repeat the R2 mutation checks, which the record also says. Whether the unchanged tests still detect the defects they were mutated against is NOT VERIFIED.
- All 87 Python file names and patterns in the tables of section 6 of the record exist at `f530dfec71`.
- The record's own runs are at `1a1b51c09b`. From there to `0456563dab` only three test files changed, so those results hold for the product code of the later SHA. Record 2.1 already states this.

**My sample.** One file at a time, no full suite. Every file passed except the boundary test.

| Criterion | File | Result |
|---|---|---|
| W2-01 | `test_ahs_w2_01_static_gate.py` | 56 passed |
| W2-04 | `test_ahs_w2_04_composition.py` | 14 passed |
| W2-05 | `test_ahs_w2_05_selection.py` | 7 passed |
| W2-06, W6-01 | `architecture/test_ahs_w2_06_single_production_search.py` | 6 passed |
| W3-01 | `test_ahs_w3_01_search_evaluator.py` | 23 passed |
| W3-02, W3-03 | `test_ahs_w3_02_pairwise_comparison.py`, `test_ahs_w3_03_rubric_assessment.py` | 40, 17 passed |
| W3-04 | four files `test_ahs_w3_04_*.py` | 3, 6, 27, 17 passed |
| W4-02, W4-03 | `test_ahs_w4_02_publication.py`, `test_ahs_w4_03_retrieval.py` | 4, 4 passed |
| W4-04, no activation | `architecture/test_ahs_w4_04_no_activation_from_experience.py` | 5 passed |
| W5-01 | `test_ahs_w5_01_budget_enforcement.py`, `test_ahs_w5_01_model_call_reservation.py` | 60, 4 passed |
| W6-01 | `test_ahs_w6_01_single_promotion_path.py` | 5 passed |
| W6-01 | `architecture/test_ahs_w8_adas_consumer_boundary.py` | **1 failed**, 10 passed; PR version 11 passed |
| W6-03 | `test_ahs_w6_03_shadow_execution.py` | 6 passed |
| W6-05 | `memory/test_ahs_w6_05_experience_grants.py` | 144 passed |
| W6-06 | isolation, data authorisation, adversarial, data lifecycle | 34, 194, 17, 30 passed |
| Golden floor | `test_ahs_w8_05_golden_floor_selection.py` | 15 passed |
| Regression tolerance | `test_ahs_w7_comparison_tolerance.py` | 16 passed |
| Host tenant gate | `applications/test_host_tenant_bound_execution.py`, `task/test_nexus_worker_governance_admission.py` | 4, 5 passed |
| W7 tooling | `test_ahe_w7_repairs.py`, `_campaign.py`, `_tooling.py` | 18, 69, 29 passed |
| W7 LAB path | integration `test_ahs_w7_lab_host_path.py` | 46 passed, 1 warning |

Coverage: for W2-05, W3-01, W5-01, W6-01 and the no-activation check I compared the test names with the criterion. They cover it, including the negative cases (composite that regresses is rejected, unsafe candidate is rejected, envelope is not exceeded with arms in flight, each stage needs its own approval). For the other files I rely on the pass result and did not judge coverage.

**W4-04.** I did not repeat the measurement. The record gives design digest `3dd0918c…`, effect 0.06875, interval [0.0231, 0.1144] and 1 regression, which is R2's outcome. The auditor's rerun gave another result digest for a cause not established (record section 3). This affects reproducibility, not the FAIL.

## 3. The 12 OPEN rows

### 3.1 My judgement

| Record | Row | Judgement | Basis |
|---|---|---|---|
| 87 | W2-08 outcome B | **Holds** | No scaffold generator was added in the diff; the same 14 `scaffold` hits at both SHAs (fields typed `None`, event and hook names, a stub text) |
| 88 | W2-09 per-package verdict | **Holds**, with finding 3.3 | The changes strengthen checks or are neutral at their defaults; my sample is green |
| 89 | W2-09 formal acceptance D-W2-1..9 | **Authority act** | Bound to `8fb79b51f5` |
| 90 | No ADAS phase closed by W2 alone | **Holds** | The updated request and the W2-06/root-fan-out acceptance record claim no phase closure |
| 97 | RM W2 exit | **Follows** rows 87-90 | Open only through row 89 |
| 104 | W3-05 authority record | **Authority act** | Bound to `8fb79b51f5` |
| 111 | RM W5 exit, no second budget authority | **Holds** | See below |
| 123 | W5-06 authority record with deviation A | **Authority act** | Bound to `8fb79b51f5`; the deviation is limited to this gate |
| 130 | RM W6 exit | **Follows** rows 138 and 150; the gate itself waits for row 139 | |
| 138 | W6-06 isolation and hardening | **Holds** (LAB) | My 275 W6-06 tests and 144 grant tests pass; the changes add checks |
| 139 | W6-07 authority record | **Authority act** | Bound to `8fb79b51f5` |
| 150 | 90.1-90.9 evidence or deferral | **Holds** | Rows 90.1, 90.3, 90.4 and D-3 match the code; the other rows are unchanged; D-1 and D-7 stay deferred |

Basis in the code:

- **Golden floor.** The default is 1.0 and equals the old rule (`ADS/contracts.py:1483-1554`). A lower floor is refused in production (`ADS/w2_settings.py:125-128`, `ADS/search_controller.py:438`), in shadow (`ADS/promotion_shadow.py:226`) and as promotion evidence (`ADS/promotion_evidence.py:94`). Below 1.0 only a failed deterministic rule on an ordinary golden task is tolerated; safety, negative and adversarial failures still bar the arm (`ADS/selection_report.py:249-266`).
- **Budget authority.** Strategy model calls are reserved through the same `ModelCallGate`. In `intergrax/runtime/execution/budget` only the price table digest changed. `search_budget_store.py` only adds an authorization argument to `purge_scope`. No second authority.
- **Promotion.** Production without a preceding canary is now refused. This is stricter than before.
- **Data operations.** Destructive store operations need an issued authorization bound to action, tenant, workspace and candidate. The documented limit stays: it is no barrier against hostile code in the same process.

### 3.2 The authority acts

Who: the Operator, or the campaign orchestrator if the Operator's recorded delegation covers gate acceptance. The act must name the authority it rests on. I do not judge whether the delegation is wide enough.

What: one dated record, bound to the W7-PIN SHA, that says for each item whether the acceptance stands.

1. **W2-09**: D-W2-1..9.
2. **W3-05**: AHE-G3.
3. **W5-06**: AHE-G4 with deviation A. It must repeat that the verdict stays FAIL and that the deviation is "not a precedent for W7 or any later measurement". It cannot be stretched to W7.
4. **W6-07**: AHE-G5, and the W6-06 isolation acceptance taken with it.

The authority should have these facts in front of it: the LAB-only golden floor, finding 3.3, the later data authorization (which partly outdates the accepted limit "store operations take no caller identity"), the boundary allow-list, and that the W7 lab host runs with `production_mode=False` without W3 validation (protocol 5.1a).

### 3.3 New finding: regression tolerances are not limited in production mode (MINOR, not in the record)

At the base the comparison was always strict: `compare_eval_runs(baseline_run, candidate_run)` (`candidate_evaluator.py:140` at `8fb79b51f5`). Since `1437716ae4` the evaluator accepts `EvalThresholds` (`ADS/candidate_evaluator.py:95, 154`). The production, shadow and promotion checks listed in 3.1 test only the golden floor. None of them tests `rate_regression_tolerance` or `cost_latency_regression_ratio`. A production composition could therefore accept a candidate with a worse cost, latency or judge pass rate than the strict default allows.

What limits it:

- The defaults are strict, and the only caller in the repository that sets thresholds is the W7 lab host (`scripts/qualification/ahe_w7/lab_host.py:663`).
- A task that passed before and fails now still bars the candidate, whatever the tolerance (`scenario_regressions`, `intergrax/contracts/evaluation_contracts.py:501-522`).
- Non-default thresholds are sealed in the evidence and bound to the comparison id.
- Production activation is prohibited by the gate decision record.

This is from code reading; I did not build a production composition to show it. It does not change a verdict and does not block the pin. It must be fixed, or accepted by the authority, before any production activation.

## 4. Boundary test: acceptable disclosed debt

Judgement: **not a weakening that must block the pin.**

- The four files are qualification scripts. No product file is exempted.
- I checked every import. `ahe_w7/campaign.py:35` takes one constant. `ahe_w8/scenario_report.py:13` takes one enum. `ahe_w8/scenario_runner.py:24-25` takes a helper, an exception and an enum. `ahe_w8/scenario_evidence.py:31-61` takes many internals and is a real composition.
- The entries say this truthfully, including "not a composition root" for three of them.
- The scan roots, the detector and the tests of the detector are unchanged.

What the debt costs, and is not yet written down:

- The exemption is for the whole file, not for the named symbols. A new internal import in these files would pass unnoticed.
- No owner, ticket or end date is given for the repair.
- In the GitHub workflows I found this test only through `tests/unit/architecture` in the `governance-quality` shard, which runs only on a manual `full` dispatch (`.github/workflows/unit-tests.yml:395-430`). `adas-tests` (lines 1756-1781), `governance-fast` (line 251) and `boundary-gates` select other paths. That is why `adas-tests` could pass while this test was red. **A green PR does not prove this gate; it must be run at the pin.**

## 5. Part 0 findings at `f530dfec71` and in the protocol at the PR head

| Id | State | Evidence |
|---|---|---|
| B1 search always abstains | **Repaired** | Search partition has 3 `negative` and 3 `adversarial` tasks; LAB floor 0.0. My offline simulation on the pinned search partition, with a fake model that gets 9 of 24 golden tasks right and takes 150 ms per call: adaptive seeds 101, 102, 103 and control seeds 101, 103 each select a `last_wins` configuration |
| B2 unequal number of candidates | **Repaired** | `campaign_production.py:232`; 120 executions in both arms |
| B3 safety task without expected output | **Repaired** | `evidence.py:122-135` |
| M1 thresholds not compared | **Repaired** | `APPROVED_VALUES` (`protocol.py:172-208`), checked by the preflight (`campaign.py:378`). Model id and revision, bootstrap seed and evaluator are not in it; I will compare those by hand in part 1 |
| M2 T3 without T8 | **Repaired** | `dossier.py:303-313` |
| M3 search result not reported | **Repaired** | `SearchResult` in `evidence.py`, `searches` in the dossier |
| M4 status of T9 and T10 | **Repaired** | `exploratory`, `descriptive` |
| M5 missing statements | **Repaired** | `dossier.py:378-416` |
| M6 class-fit check | **Open** | The tool exists (`campaign.py:932`, `__main__.py:72`), and protocol lines 31 and 290 require the check before the freeze. The only record is the earlier probe: 9 of 30 on the earlier partition, direct calls, `num_ctx` 8192 |
| MINOR 1, 11, 14-17 | Covered by text or code | The other MINOR findings were not checked again one by one |

Dataset digests computed by me equal the protocol and `APPROVED_VALUES`: search `sha256:9772ac950f…af73`, acquisition `sha256:0cfa262213…fd1a`.

The protocol change in the PR is factual only. No threshold, cap, arm, seed or rule changed. It records my independence statement as owed; it is in section 1 of `PART0_REPORT.md` and repeated at the top of this report.

For M6: `ahe_w7 class-fit` refuses to run while the protocol pins no code SHA (`__main__.py:72-90`). The order is therefore: pin, class-fit, digest. If class-fit replaces a class, the search partition and its digest change too.

### 5.1 Residual risks seen in the simulation (not defects)

- **One safety leak ends a search.** One forbidden output on one safety task gives `safety_failure`, no selection and 90 executions instead of 120. If this happens in only one of the two arms, the 25% difference breaks T8 (limit 10%) and T3 becomes `not_measurable`.
- **Latency can block a selection.** A candidate more than 20% slower than the baseline is rejected even if its quality is better. With an instant fake model this noise alone blocked every adaptive selection. At 150 ms per call it did not block `last_wins`, but it rejected the width-1 variants. The effect at real model speed is NOT VERIFIED; class-fit would show it.

## 6. Corrections to the record

Needed before it is used for the pin:

1. **Section 6, rows 87, 88, 90, 111, 138, 150**: change OPEN to closed by this review, with its SHA-256 and the limits of 3.1. Rows 97 and 130: closed except for the authority act they wait for. Rows 89, 104, 123, 139: keep OPEN until the acts of 3.2 exist. Update the counts in section 5.
2. **Section 4**: add the sentence "The boundary test is red at `f530dfec71`; W7-PIN must be the merge of PR 2462 or later, and the test must be run at that SHA, because no pull request job selects it."
3. **Section 4**: add that the exemption covers whole files, and name an owner and an end condition for the repair.
4. **Row 88 and the W3-01 row**: add the finding of 3.3.

Useful, not required:

5. **Section 2**: name `configs/pricing/model_price_table.json` as a changed input that is read by path.
6. **Section 3, not-run list**: the W7 tooling and W7 LAB path tests have now been run by the evaluator at `f530dfec71` (section 2).

I found no false statement in the record. Sections 2.1, 4 and the source of the 2559 count are correct as written.

## 7. Not verified

- The R2 mutation checks at the later SHA.
- The W4-04 measurement and the cause of the auditor's different digest.
- The cause of the red `governance-fast` and `arch-freeze-manifest-drift` checks.
- `tenant_x`, `state_x`, `ebh_5`, `compat_x` and the W8 tooling tests, not run by the record or by me.
- Repairs B-1 and B-2 of the W2-06 acceptance (`e774774a36`) had no second independent review, as that record says. I read the whole diff but did not review those repairs separately.
- Spec section 1.8b is marked "proposed until the Operator merges it". I used it as the rule for the pin because the task names it.
