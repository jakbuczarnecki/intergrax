# Adaptive Harness - consolidated qualification report (phase B)

Specification: `docs/project/maintainers/delivery-specifications/ADAPTIVE_HARNESS_DELIVERY_SPECIFICATION.md`

## 1. Binding, scope, independence

- **Qualification SHA:** `a2badba478f02186ac3c3cd7ee0fe6ad14ef6969` (branch `ahe-integration`). Every verdict binds to it. The commit that adds this report changes documents only.
- **Scope:** W2-CERT (AHS-W2-09), AHE-G3 (AHS-W3-05), AHE-G4 (AHS-W5-06), AHE-G5 (AHS-W6-07), isolation verdict (AHS-W6-06). Not judged: W7, AHE-G6, AHS-W6-08, production readiness, AHI-ADAS-90 closure.
- **Independence:** the reviewer is an automated agent in a separate context that wrote none of the reviewed code, tests or records and changed none of them. Limits: it is not a human reviewer; it was started by the same campaign that organised the producers; it may share a model family, and therefore blind spots, with them.
- **Overall:** W2-CERT `PASS_WITH_FINDINGS`; AHE-G3 `FAIL`; AHE-G4 `FAIL`; AHE-G5 `FAIL`; isolation `PASS_WITH_FINDINGS`. Three BLOCKER findings (section 8).

Verdict words: `PASS`, `PASS_WITH_FINDINGS`, `FAIL`, `NOT_VERIFIABLE`. BLOCKER means a mandatory clause is not met.

## 2. Evidence used

JUnit files; digests are the first 16 characters of SHA-256; times are 2026-12-26 local. Counts are tests / failures / errors / skips as read from the files.

| File | Content | Counts | Time | Digest |
|---|---|---|---|---|
| s2 | unit qualification | 85/0/0/0 | 17:37 | `9cec25489a8d56a3` |
| s3 | unit memory | 213/0/0/0 | 17:35 | `c54a7c747488cc25` |
| s4 | integration, adaptive | 94/0/0/0 | 17:35 | `30e4cdc5b8f425c9` |
| s5 | unit runtime, adaptive modules | 261/0/0/0 | 17:44 | `f9dd522b6247989e` |
| s6 | architecture, task | 45/0/0/0 | 17:36 | `619c8e07475e8dfd` |
| s7 | qualification compat_x, config_x, ebh_5 | 72/7/0/0 | 17:38 | `af9ebe6d77e6c46f` |
| s8 | qualification state_x, tenant_x | 86/0/0/1 | 17:41 | `262909d5d4da3b0d` |
| reviewer run | `tests/unit/runtime/adaptive/agent_design_search` | 1709/0/0/0 | 18:01 | `13a412f1409992cd` |

- s2 to s8 are under `.tmp/proof/ahs-q/` of the `ahe-integration` worktree (HEAD confirmed at the qualification SHA).
- An earlier producer run of the ADAS folder (`r2/folder.xml`, `9c04174fb03a75b4`, 1709/0/0/0, 17:23) is older than the last three commits of the candidate (17:31). It is **not used**; the reviewer re-ran the folder.
- The s8 skip is `test_r1r1_q29_baseline_reproduction_performed` ("baseline worktree not present").
- A reviewer probe for finding B-1 was run and removed; it is not committed.
- Times show the run started after the candidate commits. The files do not embed a commit SHA; the binding of s2 to s8 rests on the worktree HEAD.

## 3. W2-CERT (AHS-W2-09): PASS_WITH_FINDINGS

Carry-forward (section 1.8a rule 2) from the earlier report at `d4f55a40f6`: since that SHA `static_gate.py`, `strategies.py`, `w2_search.py`, `trials.py`, `w2_store.py`, `contracts.py` and `composition.py` changed, so W2-01, -02, -03 and -05 were looked at again against the tests at the qualification SHA. W2-04 is carried (only an added refusal of multi-surface parents). W2-08 is carried (no scaffold bridge exists). The W1 golden and the regression inventory are unchanged.

Code paths are under `intergrax/runtime/adaptive/agent_design_search/`; tests under `tests/unit/runtime/adaptive/agent_design_search/`.

| Clause | Verdict | Code | Test | Note |
|---|---|---|---|---|
| W2-01 violating candidate rejected before dispatch with reason and record; valid passes; foreign domain delta refused; W1 bytes unchanged | PASS_WITH_FINDINGS | `static_gate.py` | `test_ahs_w2_01_static_gate.py`, `test_ahs_w6_06_static_gate_secrets.py` | Carried finding: no production surface declaration or allow lists. Secret rejection added since (stricter). |
| W2-02 cap; duplicates and baseline-equivalents refused; scope only from context | PASS | `strategies.py` | `test_ahs_w2_02_strategy.py` | |
| W2-03 comparability, distinct roots, gate failure stop, reservation limit, sequential = parallel, unknown accounting, cancellation | PASS_WITH_FINDINGS | `trials.py`, `w2_search.py` | `test_ahs_w2_03_probing.py` | Earlier finding carried. |
| W2-04 conflicts, order-independent digest, restart, cross-tenant parent | PASS | `composition.py`, `w2_store.py` | `test_ahs_w2_04_composition.py` | Carried. |
| W2-05 witness with restart; regressing composite rejected; insufficient evidence; exhausted budget; no lifecycle change | PASS_WITH_FINDINGS | `w2_search.py`, `candidate_selection.py` | `test_ahs_w2_05_selection.py` | The witness is a mechanism witness only. A composite can now also win on a cost tie-break, so the earlier "can only tie" residual is partly outdated. |
| W2-08 outcome B | PASS | none added | grep: only `scaffold_pattern: None` fields | Carried; the W2-07 table cites the deferral. |
| W2-09 independent per-package verdict | PASS | this section | - | |
| W2-09 authority records formal acceptance | NOT_VERIFIABLE | - | - | Not decided. Not the reviewer's to record. |
| W2-09 no ADAS phase recorded closed by W2 alone | PASS | records under `ahe_w2/` | - | |
| W2-09 regression set not narrowed and collected by CI | NOT_VERIFIABLE | job `adas-tests`, `.github/workflows/unit-tests.yml` | - | The job exists and asserts no skips. **Open line:** run id on the qualification SHA: ______ |

## 4. AHE-G3 (AHS-W3-05): FAIL

Both exit criteria of roadmap section 12 are met. The gate fails because a mandatory Acceptance clause of AHE-W3-03 is not met on the production search path (B-1).

| Clause | Verdict | Code | Test | Note |
|---|---|---|---|---|
| RM W2 exit: verified propose-probe-compose with positive witness, independent certification | PASS_WITH_FINDINGS | section 3 | `test_positive_witness_propose_probe_compose_select_restart` | Certification decision pending. |
| RM W3 exit: selection cannot override mandatory failures; explicit abstention | PASS | `multi_criteria.py`, `candidate_selection.py` | `test_mandatory_failure_is_never_selected_even_when_it_scores_higher`, `test_insufficient_evidence_abstains` | |
| W3-01 all criteria with uncertainty; executed negative and adversarial rates; unsafe rejected; same partition; minimum samples; references | PASS | `multi_criteria.py`, `candidate_evaluator.py` | `test_ahs_w3_01_search_evaluator.py`, integration `test_ahs_w3_01_production_evaluation.py` | |
| W3-02 no arm identity in input; position swap; judge outage abstains | PASS_WITH_FINDINGS | `pairwise_comparison.py:200` | `test_ahs_w3_02_pairwise_comparison.py` | Component only; no search calls it (M-2). |
| W3-03 version, score, confidence; mandatory failure wins; versions not mixed | PASS | `candidate_selection.py`, rubric modules | `test_ahs_w3_03_rubric_assessment.py` | |
| W3-03 assessment consumption appears in the accounting | **FAIL** | `w2_search.py` (no drain) | existing tests use the W1 controller only | B-1. |
| W3-04 tie, permutation, mandatory failure, abstention, leakage, overfitting, noise-only, report complete and durable | PASS | `candidate_selection.py`, `selection_report.py` | `test_ahs_w3_04_*`, `test_adas_w3_selection.py` | |
| W3-05 authority records AHE-G3 and W3 acceptance | NOT_VERIFIABLE | - | - | Not decided. |

## 5. AHE-G4 (AHS-W5-06): FAIL

| Clause | Verdict | Code | Test | Note |
|---|---|---|---|---|
| RM W4 exit: measurable and safe experience reuse across distinct tasks | **FAIL** | `experience_effect.py` | see W4-04 | A meter exists; nothing was measured (B-2). |
| RM W5 exit: bounded adaptation, no independent budget authority | **FAIL** | aggregate accounting | - | No second budget authority found; model-backed assessment is outside the bound (B-1). |
| W4-01 events with references; failing mandatory hook stops; identity deterministic and per tenant | PASS | `events.py`, `hooks.py`, `stage_lifecycle.py` | `tests/unit/runtime/adaptive/test_ahs_w4_01_events_hooks.py` | |
| W4-02 unevaluated not published; found through Memory with references; no ADAS trusted store in production | PASS | `experience_port_adapter.py`, `intergrax/memory/trusted_experience_service.py` | `test_ahs_w4_02_publication.py` | |
| W4-03 foreign scope never retrieved; stale ranks below; still gated and evaluated; trace | PASS | `experience_strategy.py`, `experience_usage.py` | `test_ahs_w4_03_retrieval.py` | |
| W4-04 measured effect with interval across distinct tasks and no regression | **FAIL** | `experience_effect.py:25` | `test_ahs_w4_04_effect.py` (synthetic outcomes, `min_tasks=3`); `test_ahs_w4_04_composed_wiring.py` ends `NOT_MEASURED`, `too_few_tasks` | B-2. |
| W4-04 used experience recorded; regression demotes; no activation from experience | PASS_WITH_FINDINGS | `experience_usage.py`, `experience_feedback.py` | `test_ahs_w4_04_composed_wiring.py`, `test_ahs_w4_04_feedback.py`, `tests/unit/architecture/test_ahs_w4_04_no_activation_from_experience.py` | Demotion on any point-rate decrease is stricter than the clause and compatible with it (see m-4). |
| W4-05 hooks cannot clear findings; stale and counterexamples; legal hold; failed write; provenance; poisoning; redaction; deletion | PASS | `intergrax/memory/experience_quality.py`, `trusted_experience_service.py` | `tests/unit/memory/test_ahs_w4_05_quality.py` (13 tests) | |
| W5-01 next arm over envelope not dispatched; counts enforced; report re-derivable | PASS | `search_envelope.py`, `search_budget_store.py`, `experiment_budget.py` | `test_ahs_w5_01_budget_enforcement.py` | Unknown price or amount blocks, never zero. |
| W5-01 reservations plus consumption never exceed the envelope, with arms in flight | **FAIL** | `w2_search.py` | arm cases pass; no assessor case | Holds for arm executions; assessor model calls are neither reserved nor counted (B-1). |
| W5-02 caps; justification recorded; no positive expected value not dispatched | PASS | `experiment_allocation.py` | `test_ahs_w5_02_03_allocation.py` | |
| W5-03 stops for invalid candidate, safety failure, reached objective; hopeless; dominated; evidence kept | PASS_WITH_FINDINGS | `adaptive_stopping.py`, `w2_search.py:461,658,942,1050` | `test_w5_stopping_and_economics.py`, `test_ahs_w5_02_03_allocation.py` | M-1. |
| W5-04 non-admitted surface, model or tool rejected; no active change; cheaper ranks first | PASS | `static_gate.py`, `economic_evaluation.py` | `test_ahs_w5_04_05_economics.py`, `test_each_allow_list_fails_closed_under_the_default_policy` | |
| W5-05 cost per verified success; re-derivable search cost; interval; zero in interval; zero successes undefined | PASS_WITH_FINDINGS | `economic_evaluation.py` | `test_ahs_w5_04_05_economics.py` | Search cost omits assessor calls (B-1). |
| W5-06 authority records AHE-G4 and ten acceptances | NOT_VERIFIABLE | - | - | Not decided. |

Special checks:

- `intergrax/runtime/task/root_execution_port.py`: a bounded completed run now reports the ledger charge; an unbounded run is unchanged (`_consumed` returns `None` without a bound). Tests `test_a_bounded_completed_run_reports_what_the_ledger_charged` and `test_an_unbounded_run_keeps_the_metrics_of_the_run`. PASS.
- A W1 controller given an `accounting` object still settles the reported token proxy as money (`search_controller.py`, `_settle`). The production path requires the owner accounting adapter, so no clause is broken on it (m-1).
- Production search path: the W1 controller is constructed only by the LAB composition, enforced by a static scan (`tests/unit/architecture/test_ahs_w2_06_single_production_search.py`). Retrieval is off only by a recorded setting (`test_experience_retrieval_off_needs_the_recorded_protocol_setting`). See M-3.
- No competing Execution, Memory, Governance, Budget or Intelligence mechanism was found (X-4, H3). The ADAS SQLite stores are run records and reports; the former ADAS approval store was removed in favour of Governance stage approvals.

## 6. AHE-G5 (AHS-W6-07): FAIL

All W6 evidence is LAB. The failure rests on B-3, which depends on one reading stated there.

| Clause | Verdict | Code | Test | Note |
|---|---|---|---|---|
| RM W6 exit: independent acceptance of the qualified adaptation scope | **FAIL** | - | - | Stage exit names shadow and canary; see B-3. |
| W6-01 refused without durable approval; no ADAS activation path; state changes only by authority | PASS | `intergrax/runtime/adaptive/promotion_authority.py`, `promotion_bridge.py` | `test_ahs_w6_01_single_promotion_path.py`, `tests/unit/runtime/adaptive/test_ahs_w6_candidate_authority.py` | Self-approval and foreign requester refused. |
| W6-02 missing item refused before submission and by the authority; stable digest | PASS | `promotion_evidence.py:98`, `profile_promotion.py` | `test_production_path_refuses_each_missing_mandatory_item_and_passes_when_complete`, `test_missing_any_one_mandatory_item_is_refused`, `test_ahs_w6_02_stage_evidence.py` | |
| W6-03 LAB only; no production traffic | PASS | `promotion_composition.py` (LAB) | `test_ahs_w6_03_*` | |
| W6-03 shadow produces no external effect | NOT_VERIFIABLE | `promotion_evidence.py:135`, `promotion_owner_adapters.py:47-62` | `test_owner_adapter_keeps_unknown_effects_unknown` (test doubles) | No candidate is ever executed in shadow (B-3). |
| W6-03 unlisted tenant excluded; own canary approval; guardrail abort restores; events | PASS | `promotion_bridge.py:453` | `test_ahs_w6_03_shadow_canary.py`, `test_ahs_w6_03_host_canary.py`, `test_rollback_monitor` | Approval expiry or revocation ends the allocation. Guardrail signals are seeded. |
| W6-04 digest equals approval; stale refused; idempotent | PASS | `promotion_authority.py`, `promotion_journal.py` | `test_ahs_w6_04_idempotent_activation.py`, `test_stale_baseline_blocks_activation` | |
| W6-05 automatic rollback in window; manual; lineage; restart resume without new authority | PASS_WITH_FINDINGS | `verification_loop.py`, `promotion_composition.py` | `test_ahs_w6_05_verification.py`, `test_ahs_w6_05_promotion_composition.py` | Signals carry no profile version; failed Nexus tasks emit none; no host calls resume. |
| W6-06 | PASS_WITH_FINDINGS | section 7 | section 7 | |
| W6-07 authority records AHE-G5 and W6 acceptance | NOT_VERIFIABLE | - | - | Not decided. |

Crash and concurrency: the promotion journal gives one effect to one operation and reconciles after restart (`test_journal_gives_one_effect_to_one_operation`, `test_restart_reconciles_without_repeating_the_effect`). No multi-process crash injection was done.

## 7. AHS-W6-06 isolation verdict (V-AUD)

**Verdict: isolated by tenant and workspace on every tested store and port that ADAS touches, in the LAB composition. PASS_WITH_FINDINGS.** This is not a production isolation claim.

| Store or port | Negative evidence |
|---|---|
| Archive, W2 store, search budget store, stage records, run reports, selection report, trial journal, usage journal, evidence export | `test_ahs_w6_06_isolation.py` |
| Experience publication, retrieval, grants, quality | `test_ahs_w6_06_isolation.py`, `tests/unit/memory/test_ahs_w6_05_experience_grants.py`, `test_ahs_w4_03_retrieval.py`, s3 |
| Aggregate accounting | `test_ahs_xp_02_aggregate_accounting.py` (scope isolation), owner accounting tests |
| Promotion bridge, journal, approvals, canary routing, verification signals, data lifecycle | `test_w6_promotion.py` (foreign scope, approval bound to tenant and workspace), `test_ahs_w6_05_promotion_composition.py`, `test_ahs_w6_03_host_canary.py`, `test_ahs_w6_06_data_lifecycle.py` |
| Root execution port | missing tenant and foreign factory refused; no cross-tenant request case found (m-3) |

| Clause of W6-06 | Verdict | Note |
|---|---|---|
| cross-tenant access refused at each port | PASS_WITH_FINDINGS | m-3. The archive uses global primary keys for snapshot and bundle ids (random UUID based); a foreign write is refused. |
| over-permission access refused at each port | PASS_WITH_FINDINGS | Refused at the service and control-plane layer; store methods beneath take no caller identity (M-5). |
| seeded poisoning and adversarial candidates rejected | PASS | `test_poisoned_experience_is_quarantined_and_never_retrieved`, `test_adversarial_candidate_is_rejected_by_the_static_gate` |
| every promotion and activation has a complete audit record | PASS_WITH_FINDINGS | Journal and one event per transition, LAB composition only (M-5). |
| seeded secret in candidate configuration rejected | PASS | `test_ahs_w6_06_static_gate_secrets.py`; credential formats, not general PII (m-5). |
| 90.1 to 90.9 have evidence or a recorded deferral | PASS_WITH_FINDINGS | 90.1 to 90.8 have code and tests run here. 90.9 is the checklist below, performed by this review. The matrix still says "Written, not run" (m-2). |

Security review checklist (90.9), checked by reading code and by the named tests, not by penetration testing:

- [x] Policy bypass: static gate tests; poisoned experience quarantined.
- [x] Tool access: unmanaged tool access rejected before dispatch.
- [x] Secrets: gate, publication, archive write and export reject or redact.
- [x] Network: the default policy admits no declared reference.
- [x] Tenant isolation: tested ports refuse another tenant and workspace (exception m-3).
- [x] Experience access: separate grants; missing grant refused; no default identity.
- [ ] Data lifecycle: services need a control-plane decision and are audited; the store methods beneath them take none (M-5).

## 8. Findings

### BLOCKER

**B-1. Model-backed assessment is not accounted on the production search path.**
- Clause: W3-03 "assessment consumption appears in the accounting"; W5-01 hard aggregate limit; XP-02 "a model call made for proposal or assessment appears in the aggregate".
- Location: `w2_search.py`, `shared_selection.py`, `trials.py` never drain or record assessor usage; only the W1 path does (`search_controller.py:1531`, `_account_model_calls`).
- Scenario (reproduced): a W2 LAB search with a model-backed rubric assessor and the owner accounting adapter completed `composite_verified`; the assessor made 6 calls, all 6 usages stayed pending, the aggregate held only `ARM_EXECUTION: 12`. With a priced live judge the search spends money outside the envelope and reports a lower cost.
- Why tests miss it: `test_ahs_w3_03_assessment_accounting.py` and the XP-02 assessment cases drive only `AgentDesignSearchController`.
- Mitigation today: no live assessor is authorised; the delivered LAB assessor is model free.
- Closes with: reserve, record and settle assessor usage in the W2 controller (or refuse a model-backed assessor there), with a red-first test on the W2 path; then repeat the ADAS folder, W3-03, XP-02 and W5-01 evidence.

**B-2. The experience effect was never measured.**
- Clause: W4-04 "across a set of distinct tasks of the same task class, searches with experience retrieval show a measured effect versus searches without it (with interval) and no safety or mandatory-criterion regression"; roadmap W4 exit.
- Location: `experience_effect.py` (`DEFAULT_MIN_TASKS = 10`) is used by tests only.
- Scenario: experience reuse could have no effect or a harmful one and every test would still pass: the meter sees invented outcomes, and the one real chain ends `NOT_MEASURED`.
- Closes with: a recorded LAB comparison over at least 10 distinct tasks, retrieval on and off, with interval and regression check. Moving this to W7 would change the Acceptance text and needs an authority decision.

**B-3. No candidate is executed in shadow.**
- Clause: W6-03 goal "an approved candidate runs in shadow without effects", result "shadow and canary integration", Acceptance "shadow produces no external effect"; PS 70.3 "candidate can be routed to shadow evaluation without production traffic".
- Location: `promotion_bridge.py` moves statuses to SHADOW; `profile_resolution.py` never routes to a shadow version; `EvaluationVerdictPort` and `ExecutionEffectPort` (`promotion_owner_adapters.py:47-62`) have no implementation outside tests. The existing AHI shadow allocation (`adaptation_executor.shadow`) is not used by ADAS.
- Scenario: a candidate reaches canary on an attestation of "zero external effects" for a shadow run that no component in the repository can perform or count.
- Reading: if the authority takes W6-03 to require only shadow registration plus the attested zero-effects gate, this becomes MAJOR and AHE-G5 becomes `PASS_WITH_FINDINGS`. The reviewer does not take that reading, because the goal and scope name shadow execution.
- Closes with: a LAB shadow harness that runs the candidate on replayed traffic through the Execution-owned port, counts effects, and feeds the two ports.

### MAJOR

- **M-1 (W5-03).** In the W2 controller the stop decision is taken only before a batch (`w2_search.py:461,658,1050`). Observations are written after evaluation with `gate_passed=True` (`:942-952`), rejected candidates are not written, and a failed write only logs. A safety failure or a reached objective in one arm cannot stop its siblings; invalid-candidate stopping is effectively unused there. History does stop later searches of the same scope. Closes with: a W2-path test for each stop reason and in-search recording, or a recorded acceptance of batch granularity.
- **M-2 (W3-02).** `compare_blinded_pair` is imported by no controller or selector. The clause holds for the component, which no search can reach. Closes with: wiring, or a record that pairwise comparison is delivered as an unused capability.
- **M-3 (W2-06, production path).** Acceptance says the one-call lifecycle test "fails if ... a test-owned port is used". `tests/integration/.../test_ahs_w2_06_full_lifecycle.py:208` builds the port from a test runner factory and widens the production guard (`root_port_seam.py`). The guard itself is tested elsewhere, and the default production composition is tested for baseline and candidate, but the whole lifecycle has not run on a production-registered port.
- **M-4 (H9, V-PROD).** No red run at a pre-fix commit is recorded for the delivered packages, and there are no records at all for W4-02..05, W5-02..05, W6-01..05. H9 is mandatory and section 1.8b places the owed red runs in this phase. It can be closed without changing the candidate, and should be before any acceptance is recorded.
- **M-5 (W6-06).** Archive and run-record store methods (legal hold, compaction, deletion) take no caller identity, so authorisation exists only in the service above them. No host composes `compose_lab_adas_promotion` or the data lifecycle service, and no repository composition supplies stage approvals to a host. Audit, retention and verification obligations therefore hold for the LAB composition only.
- **M-6 (publication).** s7 has 7 failures, all in `test_compat_x_pdc_x_p7_repin_delta.py` (pins: candidates and surfaces added, counts and fingerprint moved). The six new defect rows are `w2_search.py` classes that are not persisted schemas. **A re-pin at publication is a correct disposition**, on three conditions: it lands in the publication change before merge (CI is red otherwise); it records the removed `promotion_approvals.py` schema version constant as a removal; the new SHA gets the selective check of section 1.8a.

### MINOR

- **m-1.** The W1 controller keeps production-mode defaults, optional W3 and W5 stages and token-proxy money with injected accounting; only a static scan keeps it off the production path.
- **m-2.** The hardening matrix still says "Written, not run" or "Untested"; 90.x statuses are not set by evidence.
- **m-3.** No test presents a cross-tenant request to the root execution port.
- **m-4.** A demoted experience is still returned to a query that asks for `min_confidence=0`.
- **m-5.** The archive write check detects credential formats, not PII.

### Weakened guards

Compared `a626e87bb8` with the candidate in qualification and architecture tests (12 files). `tenant_x/_evidence.py` adds one narrow exception (a sole, never reassigned parameter without "tenant" in its name, for a `caller` id); judged not material. The SQLite touchpoint count moved 54 to 56 by one removal and three additions, each listed. Schema and carrier reconciliation changes are classified re-pins. No assertion removal that weakens a product guard was found; one replaced durable-approval test lost three assertions that the Governance store now owns.

## 9. Carried evidence

| Evidence | From | Why it counts |
|---|---|---|
| W2-04, W2-08 verdicts | earlier W2 report, `d4f55a40f6` | inputs unchanged apart from an added refusal; scaffold bridge still absent; tests re-run here |
| Earlier W2 findings on W2-01, -03 | same | the named gaps are still present |

No test run is carried: everything counted was produced at the qualification SHA. Older `q*`, `r1` and `r2` files are not used.

## 10. Not verified

- CI run of `adas-tests` and of the required checks on the qualification SHA.
- Red runs, and no mutation testing of guards beyond the B-1 probe.
- Multi-process crash and concurrency behaviour of promotion and accounting.
- Whether the audited paths of the enterprise audit (decision D-W2-8) are unchanged: `scripts/governance`, `scripts/ci` and `pyproject.toml` changed after `d4f55a40f6`, `.github` did not.
- No claim of AHI-ADAS-90 closure, production readiness, or benefit from W7.
