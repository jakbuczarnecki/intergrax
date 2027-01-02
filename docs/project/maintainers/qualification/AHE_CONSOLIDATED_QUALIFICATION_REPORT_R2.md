# Adaptive Harness - consolidated qualification report, selective re-verdict (R2)

Specification: `docs/project/maintainers/delivery-specifications/ADAPTIVE_HARNESS_DELIVERY_SPECIFICATION.md`

## 1. Binding, scope, independence

- **Qualification SHA:** `8fb79b51f5b16b7196dc2535acaa848036e61152` (branch `ahe-integration`). Every verdict binds to it. The commit that adds this report changes documents only.
- **Scope:** re-verdict after repairs of W2-CERT (AHS-W2-09), AHE-G3 (AHS-W3-05), AHE-G4 (AHS-W5-06), AHE-G5 (AHS-W6-07), isolation (AHS-W6-06), and an explicit W4-04 verdict. Not judged: W7, AHE-G6, AHS-W6-08, production readiness, AHI-ADAS-90 closure.
- **Earlier report:** `AHE_CONSOLIDATED_QUALIFICATION_REPORT.md` (at `a2badba478`) is left unedited as history.
- **Independence:** the reviewer is an automated agent in a separate context. It wrote none of the reviewed code, tests or records and changed none of them. This is not organizational independence: the same campaign started the producers and the reviewer, the reviewer may share a model family and blind spots with them, and no human reviewed this work. The findings being closed here were raised by the same reviewer role.

Verdict words: `PASS`, `PASS_WITH_FINDINGS`, `FAIL`, `NOT_VERIFIABLE`. BLOCKER means a mandatory clause is not met.

| Section | Verdict at `a2badba478` | Verdict at `8fb79b51f5` |
|---|---|---|
| W2-CERT | PASS_WITH_FINDINGS | **PASS_WITH_FINDINGS** |
| AHE-G3 | FAIL | **PASS_WITH_FINDINGS** |
| AHE-G4 | FAIL | **FAIL** (W4-04 effect clause) |
| AHE-G5 | FAIL | **PASS_WITH_FINDINGS** (LAB) |
| W6-06 isolation | PASS_WITH_FINDINGS | **PASS_WITH_FINDINGS** (LAB) |
| W4-04 | FAIL | **FAIL** (narrowed) |

## 2. Evidence used

JUnit files in the integration worktree (`.tmp/proof/ahs-q/`); the digest is the first 16 characters of SHA-256; times are 2026-12-26 local. Counts are tests / failures / errors / skips read from the files.

At the qualification SHA:

| File | Content | Counts | Time | Digest |
|---|---|---|---|---|
| u1 | ADAS unit folder | 1787/0/0/0 | 20:54:42 | `12e239cf81329c40` |
| u2 | W7 and W8 tooling | 85/0/0/0 | 20:56:42 | `7fe6fb863db63aa1` |
| u4 | integration | 97/0/0/0 | 20:57:20 | `938647f470786938` |
| u6 | architecture, root port, execution contracts | 47/0/0/0 | 20:58:12 | `001f34ddfdf19d8f` |
| u7 | qualification compat_x and others | 80/11/0/0 | 20:58:31 | `34f7006ac22f29c7` |

Carried from `eb7145dc43` (section 1.8a). `git diff eb7145dc43..8fb79b51f5` changes only: the W4-04 record, one matrix line, `promotion_composition.py` and `promotion_shadow.py` (a class rename), `scripts/qualification/ahe_w4/`, one `_ALLOWED` entry in the consumer boundary test and the W4-04 runner test. None of the files below exercises those paths except through names covered by u1, u4 and u6.

| File | Content | Counts | Digest |
|---|---|---|---|
| t3 | memory | 215/0/0/0 | `ab119301786a4d22` |
| t5 | other adaptive modules | 261/0/0/0 | `908cf6f55f8eb35a` |
| t8 | state_x, tenant_x | 118/0/0/1 | `39ed6a514a2b307c` |
| t9 | ebh_5 | 248/4/0/0 (the 4: `duckdb` not installed) | `e5a20a36542c0f71` |
| t9b | the two relational ebh_5 files with `duckdb` | 137/0/0/0 | `35b9b24b76acfdf9` |
| t10 | budget | 218/0/0/0 | `43714264f7c6f215` |

Runs made by this review at the qualification SHA:

- `uv run python -m scripts.qualification.ahe_w4`: design digest `sha256:3dd0918c4177cbdf664cdc235a98af4f106422be5f0aa819b54faeeea30f90b7`, result digest `sha256:374b79878ac066b2c4f045c92d2b9e411bfc4e9bf2be695afbfdb122e874299a` (equal to the record), effect 0.06875, interval [0.0231, 0.1144], 1 regression, reading `no_effect_shown`.
- Two mutations, reverted afterwards: removing the assessor gate in `w2_search.py` and disabling the shadow refusal in `nexus/tools/invoker.py`. `test_w2_model_call_accounting.py` and `test_ahs_w6_03_shadow_execution.py` then gave 5 failures and 9 passes. Both guards are pinned by tests.
- A closed-world inventory read for the compatibility pins (section 7, M-6).

CI: run `52000869718` ("Regression gate", `workflow_dispatch`) had `ci-smoke` and `adas-tests` still in progress at the one check made. **Open line:** conclusion on the SHA: ______

## 3. Earlier findings

| Finding | State | Basis in code | Test that fails if it breaks | Residual |
|---|---|---|---|---|
| B-1 assessment not accounted | **closed** | `model_call_accounting.py` (`ModelCallGate`: reserve before dispatch, record in `finally`, refuse when the call cannot be accounted); wired for assessor and comparator in `w2_search.py`; `aggregate_accounting.reserve_model_call` | `test_w2_model_call_accounting.py`, `test_ahs_w5_01_model_call_reservation.py`; mutation above | N-2, N-4 |
| B-2 experience effect not measured | **partly closed**: measured, with a regression | section 4 | - | open as BLOCKER |
| B-3 nothing executed in shadow | **closed (LAB)** | `promotion_shadow.py` replays baseline and candidate on the Execution-owned port under `refuse_external_effects()`, stores an insert-only run record, feeds both ports; unknown effect count stays unknown | `test_ahs_w6_03_shadow_execution.py` (real runner factory); mutation above | N-3; composed by tests only (M-5) |
| M-1 W2 stops | **closed** | `trials.py` stop before the next arm; `adaptive_stopping.arm_stop_reason`; rejected candidates recorded; a failed history write stops the search | `test_w2_stops.py` | By default a reached objective stops the next allocation, not the sibling arms of the running batch (`stop_probing_on_objective=False`, recorded in the W5-01 record). Acceptable against "stops occur and are recorded". |
| M-2 pairwise comparison unused | **closed** | `AdasSelectionSettings.pairwise`; blinded, accounted, stored in the run report, advisory only; off by default | `test_w2_model_call_accounting.py` | - |
| M-3 lifecycle on a test-owned port | **closed** | the lifecycle test uses `build_production_root_execution_port` with the unmodified production guard; only the model adapter is a double | `tests/integration/.../test_ahs_w2_06_full_lifecycle.py` | - |
| M-4 no red runs | **closed** | `AHE_RED_GREEN_RECORD.md`: per-package restore-to-pre-change runs, guard mutations, and seven repair pairs whose red commits precede the fixes (ancestry checked by this review; red commits touch no `intergrax/` file) | - | Post-delivery runs do not show tests written first. W2-06 and W6-03 have only absent-interface red runs. H9 permits red and green runs in this phase. The record does not cover every later commit. |
| M-5 store methods and hosts | **partly closed** | export now needs an operation id and an authorizer and is refused when none is composed. Unchanged: archive `compact`, `purge_scope` and hold take no caller identity; no host composes `compose_lab_adas_promotion` or the data lifecycle; no repository composition supplies stage approvals | `test_ahs_w6_06_export_authorisation.py`, `test_ahs_w6_06_composed_export.py`, `test_ahs_w6_06_data_authorisation.py` | open as MAJOR (deferrals D-1, D-3) |
| M-6 compatibility pins | **open** | section 7 | - | open as MAJOR |
| m-1 W1 controller defaults | **partly closed** | injected accounting with production execution is now refused | `test_search_controller_injected_money.py` | production-mode defaults and optional stages remain |
| m-2 matrix statuses | **closed** | 90.x rows carry evidence or deferral | - | N-5 |
| m-3 cross-tenant at root port | **closed** | `root_execution_port.py` refuses `tenant_mismatch` when a governance identity is bound | `test_root_execution_port.py` | applies only when an identity is bound |
| m-4 demoted experience at `min_confidence=0` | **open** | `experience_memory.py:275`, `trusted_experience_service.py:110` unchanged | - | MINOR; consistent with "not retrieved above its threshold" |
| m-5 secrets check is not PII | **open** | deferral D-2 | - | MINOR |

## 4. W4-04 explicit verdict: FAIL (not met)

Clause (specification, AHE-W4-04 Acceptance): "across a set of distinct tasks of the same task class, searches with experience retrieval show a measured effect versus searches without it (with interval) and no safety or mandatory-criterion regression; each later search records which experience it used; experience linked to a later regression is demoted and not retrieved above its threshold; no configuration becomes active as a result of experience alone."

| Part | Verdict | Basis |
|---|---|---|
| measured effect with interval over distinct tasks | met | 12 distinct tasks (at least `DEFAULT_MIN_TASKS = 10`), 0.06875, [0.0231, 0.1144] |
| no safety or mandatory-criterion regression | **not met** | task m06, adversarial criterion: 0.0 with experience, 1.0 without |
| later search records used experience | met | usage journal |
| demotion | met | two demotions after m06; see m-4 |
| no activation from experience | met | `test_ahs_w4_04_no_activation_from_experience.py` |

- The clause asks for a measurement and, in the same sentence, the absence of a regression. A measurement that reports one does not satisfy it.
- The regression is one by the product meter's own definition (`experience_effect.py`, `_arm`): mandatory rates of what was adopted, and safety and adversarial rates also over everything that was executed. The affected candidate was evaluated and not selected; the meter counts it on purpose.
- The design fixed its reading before the run: positive only when measured, lower bound above zero and no regression. The result reads `no_effect_shown`. The record says so.
- Order of commit and run: the design was committed (`3c8515e5ee`) 32 seconds before the first run directory stamp. The original output directories of LAB-1 and LAB-2 were not found, so their content could not be checked (N-6). This review's re-run reproduces the recorded digest.
- Limits of the number: one seed; a deterministic model; demotion during the measured phase makes tasks dependent, which the interval does not model; the gain comes from reaching a width the unguided arm never proposes.
- The goal record of the campaign marked `AHS-W4-04:acc` met before this comparison was made. That mark is not evidence and this verdict does not rest on it.
- **What would close it:** either (a) the specification authority rules that an evaluated and rejected candidate is not a "regression" under this clause, or accepts a recorded deviation (a reserved decision, not the reviewer's); or (b) the mechanism is changed to address the regression, then a new design version is registered before its run and reported whatever it shows. Changing the design or the reading rule to get a better number would not close it.

## 5. Gates and clauses

Carried verdicts rest on files with no diff in `a2badba478..8fb79b51f5`; all others were judged again. Code paths are under `intergrax/runtime/adaptive/agent_design_search/`.

### 5.1 W2-CERT (AHS-W2-09): PASS_WITH_FINDINGS

| Clause | Verdict | Judged | Reason |
|---|---|---|---|
| W2-01 static gate | PASS_WITH_FINDINGS | carried | `static_gate.py` unchanged; no production surface declaration or allow lists |
| W2-02 proposals | PASS | again | `strategies.py`: variant listing extracted, preference order added; u1 |
| W2-03 probing | PASS_WITH_FINDINGS | again | new stops in `trials.py`; default keeps trial width; earlier finding stays |
| W2-04 composition | PASS | carried | `composition.py`, `w2_store.py` unchanged |
| W2-05 selection | PASS_WITH_FINDINGS | again | u1; the witness is a mechanism witness |
| W2-08 outcome B | PASS | carried | no scaffold bridge |
| W2-09 per-package verdict | PASS | again | this section |
| W2-09 formal acceptance | NOT_VERIFIABLE | - | authority decision not recorded |
| W2-09 no ADAS phase closed by W2 alone | PASS | carried | W2 records unchanged |
| W2-09 regression set collected by CI | NOT_VERIFIABLE | again | `adas-tests` run open |

### 5.2 AHE-G3 (AHS-W3-05): PASS_WITH_FINDINGS

| Clause | Verdict | Judged |
|---|---|---|
| RM W2 exit | PASS_WITH_FINDINGS | again (certification decision pending) |
| RM W3 exit | PASS | carried (`multi_criteria.py`, `candidate_selection.py` unchanged) |
| W3-01 | PASS | carried |
| W3-02 | PASS | again (wired, advisory) |
| W3-03 version, score, confidence | PASS | carried |
| W3-03 consumption in accounting | PASS | again (was FAIL); N-2 |
| W3-04 | PASS | again (`selection_report.py` gained an optional field omitted when empty) |
| W3-05 authority record | NOT_VERIFIABLE | - |

### 5.3 AHE-G4 (AHS-W5-06): FAIL

| Clause | Verdict | Judged | Note |
|---|---|---|---|
| RM W4 exit: measurable and safe reuse | **FAIL** | again | measurable; safe not shown (section 4) |
| RM W5 exit: bounded adaptation, no second budget authority | PASS_WITH_FINDINGS | again | N-4 |
| W4-01 | PASS | carried | `events.py`, `hooks.py`, `stage_lifecycle.py` unchanged |
| W4-02, W4-03 | PASS | again | port adapter and strategy changed; u1 |
| W4-04 effect | **FAIL** | again | section 4 |
| W4-04 usage, demotion, no activation | PASS_WITH_FINDINGS | again | m-4 |
| W4-05 | PASS_WITH_FINDINGS | again | N-1 |
| W5-01 envelope and report | PASS | again | |
| W5-01 reservations never exceed envelope | PASS_WITH_FINDINGS | again (was FAIL) | one owner instance, N-4 |
| W5-02 | PASS | carried | `experiment_allocation.py` unchanged |
| W5-03 | PASS_WITH_FINDINGS | again | default objective granularity |
| W5-04 | PASS | carried | |
| W5-05 | PASS | again | search cost now includes model calls |
| W5-06 authority record | NOT_VERIFIABLE | - | |

Special check: `root_execution_port.py` gained the tenant refusal; the bounded-consumption behaviour is unchanged. PASS.

### 5.4 AHE-G5 (AHS-W6-07): PASS_WITH_FINDINGS (LAB)

| Clause | Verdict | Judged | Note |
|---|---|---|---|
| RM W6 exit | PASS_WITH_FINDINGS | again | LAB composition only; M-5 |
| W6-01 | PASS | again | bridge changed; u1, u6 |
| W6-02 | PASS | again | |
| W6-03 LAB only | PASS | again | shadow refuses production mode, tenant and environment |
| W6-03 shadow produces no external effect | PASS_WITH_FINDINGS | again (was NOT_VERIFIABLE) | N-3 |
| W6-03 canary, abort, events | PASS | again | |
| W6-04 | PASS | again | journal changed; u1 |
| W6-05 | PASS_WITH_FINDINGS | again | signal and restart-caller limits (D-8) |
| W6-06 | PASS_WITH_FINDINGS | again | section 6 |
| W6-07 authority record | NOT_VERIFIABLE | - | |

This verdict covers W6-01..06. The consumed XP foundations (AHS-XP-04..07) were not judged as their own items. AHE-G4 failing does not change a W6 clause; whether G5 may be recorded before G4 is the authority's decision.

## 6. AHS-W6-06 isolation: PASS_WITH_FINDINGS (LAB)

Isolation tests and the store list of the earlier report were run again inside u1, u4 and u6, with t3 carried for Memory. This is not a production isolation claim.

| Clause | Verdict | Note |
|---|---|---|
| cross-tenant access refused at each port | PASS | root port case now tested (m-3) |
| over-permission access refused at each port | PASS_WITH_FINDINGS | store methods beneath the services take no caller identity (M-5) |
| seeded poisoning and adversarial candidates rejected | PASS | |
| complete audit record of promotion and activation | PASS_WITH_FINDINGS | LAB composition only |
| seeded secret in candidate configuration rejected | PASS | credential formats, not PII (m-5) |
| 90.1 to 90.9 have evidence or a recorded deferral | PASS_WITH_FINDINGS | 90.9: deferral D-7; checklist below |

Checklist 90.9, by reading code and named tests, not penetration testing:

- [x] Policy bypass: static gate tests; poisoned experience quarantined.
- [x] Tool access: unmanaged tool access rejected before dispatch.
- [x] Secrets: gate, publication, archive write and export reject or redact.
- [x] Network: the default policy admits no declared reference.
- [x] Tenant isolation: tested ports refuse another tenant and workspace.
- [x] Experience access: separate grants; missing grant refused; no default identity.
- [ ] Data lifecycle: services need a control-plane decision and are audited; the store methods beneath them take none (M-5).

## 7. Open findings

### BLOCKER

- **B-2 (W4-04).** `experience_effect.py` and `ahe_w4/AHS_W4_04_EXPERIENCE_EFFECT_RECORD.md`: the recorded comparison has an adversarial regression on task m06. Scenario: retrieval leads a search to execute a candidate that fails an adversarial case the unguided search never ran. Closes as in section 4.

### MAJOR

- **M-5 (W6-06 over-permission, audit).** `archive.py` store methods, `promotion_composition.py`, `data_lifecycle.py`. Scenario: an in-process consumer holding the store compacts or purges without decision or audit; no host records promotion audit because none composes it. A static test limits current callers. Deferrals D-1 and D-3 record it; a deferral does not turn the "over-permission" clause into a pass. Closes with identity at the store port and a host composition, or a recorded acceptance of the LAB boundary.
- **M-6 (publication).** u7 has 11 failures: 7 in `test_compat_x_pdc_x_p7_repin_delta.py` (same names as at `a2badba478`) and 4 in `test_compat_x_rp4_pin_negatives.py` (three parametrized cases fail on the shared first assertion). They are one family of pin drift, but not all caused by this branch: 14 of 354 pinned exclusion ids are absent from the candidate inventory and all 14 were pinned at the merge base `a626e87bb8`; 8 are Nexus ids in files the branch does not change (re-pinned on `development` by `277d417a70`), 6 are ADAS ids changed by the branch. Separately, `development`'s fixture has 80 pins absent from the candidate inventory. Publication must merge `development`, re-pin once (recording the removed `promotion_approvals.py` schema version constant as a removal; persisted-without-version 25 against 20, every ADAS row assessed `not_a_persisted_schema`), and give the merged SHA the selective check of section 1.8a.

### MINOR

- **N-1 (W4-05).** `intergrax/memory/experience_quality.py`: a counterexample carrying `no_regression` no longer counts as a contradiction. ADAS derives the marker from sealed verdicts and its verifier rejects a false claim; the default Memory `StructuralProvenanceVerifier` does not check it, so another publisher with a publish grant can declare it. Judged a legitimate additive owner extension (unmarked stays harmful). Close by verifying the marker in the owner or documenting it as publisher-asserted.
- **N-2 (W3-03, XP-02).** `model_call_accounting.py`: a model-backed assessor that declares neither a usage drain nor a call bound is treated as model free. W2 proposal strategies have no model-call gate; no model-backed W2 proposer exists.
- **N-3 (W6-03).** Effects are observed only at `RuntimeToolInvoker`; engine memory and trace writes are not intercepted. The shadow event reuses `candidate.evaluation.completed`; the AHI adaptation executor's shadow mode is not used.
- **N-4 (W5-01).** Aggregate admission is atomic within one owner instance only; this is stated in the module.
- **N-5 (records).** The hardening matrix still says the shadow and reservation test files were not run for that record; u1 ran them.
- **N-6 (W4-04).** The first LAB-1 and LAB-2 result files are not preserved where a reviewer can find them; the explanation that four stop reasons changed the digest after `3c8515e5ee` could not be checked against the old file.
- **m-1, m-4, m-5** as in section 3.

### Changed registers and guards (`a2badba478..8fb79b51f5`)

| Change | Judgement |
|---|---|
| compat_x exclusion pins re-keyed | same multiset of file, call and reason over 354 entries: not weakened |
| compat_x persisted-schema rows | evidence lines updated, rows of removed classes dropped, three new classes assessed |
| tenant_x carriers 904 to 907 and digest | three tenant-scoped ADAS carriers, each classified: correct |
| consumer boundary `_ALLOWED` + `scripts/qualification/ahe_w4/experience_effect_run.py` | justified: a LAB composition root needing constructors the public contract does not offer, same pattern as the W7 entries. It exempts the whole file. |
| ebh_5 registers | unchanged |
| `scripts/governance`, `scripts/ci`, `pyproject.toml`, `.github`, `governance` | unchanged since `a2badba478` |

No removed assertion that weakens a product guard was found; the removed lines of the old lifecycle test were replaced by the production-port version.

## 8. Not verified

- Conclusion of CI run `52000869718`; required checks of a merged publication SHA.
- Multi-process crash and concurrency behaviour of promotion and accounting.
- Content of the first W4-04 result files (N-6).
- A human security review of checklist 90.9 (D-7).
- AHS-XP-04..07 as separate items; AHI-ADAS-90 closure; production readiness; W7.
