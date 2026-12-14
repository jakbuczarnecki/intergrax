# AHS-W2-09: W2 independent certification report (C-AUD)

Specification: `docs/project/maintainers/delivery-specifications/ADAPTIVE_HARNESS_DELIVERY_SPECIFICATION.md` (AHS-W2-09; contracts C-AUD, C-RUN; evidence V-AUD, V-RUN, V-DEC).
Sources read: RM sections 9 W2, 12 (`ADAPTIVE_HARNESS_EVOLUTION.md`); the records `AHS_W2_01_STATIC_GATE_RECORD.md`, `AHS_W2_02_STRATEGY_RECORD.md`, `AHS_W2_03_PROBING_RECORD.md`, `AHS_W2_04_COMPOSITION_RECORD.md`, `AHS_W2_05_COMPOSITE_SELECTION_RECORD.md`, `AHS_W2_07_DEFERRED_TREATMENT_TABLE.md` (the AHS-W2-08 record, see section 6); `../ahe_w1/AHS_W1_05_W1_CERTIFICATION_REPORT.md` (format model); `.github/workflows/unit-tests.yml` job `adas-tests`.

Role: independent certification auditor. The auditor implemented no W2 package and changed no product code or test. This report certifies nothing by itself: formal acceptance (C-DEC) belongs to the authority and is requested in `AHS_W2_09_FORMAL_ACCEPTANCE_REQUEST.md`. Verdicts rest only on what was run or read, and say which.

## 1. W2-CERT SHA and overall verdict

- **W2-CERT SHA:** `d4f55a40f6fe446c329af9e14aede1cb1e73de89` (origin/development; merge of PR #1973, AHS-W2-05). Confirmed with `git rev-parse HEAD` in the test worktree. It descends from the W1-CERT SHA `cf0c61d6d` (`merge-base --is-ancestor` passed).
- **Overall verdict: PASS_WITH_FINDINGS** (LAB scope only). Every executed witness passed (1218 passed, 0 failed, 0 skipped); CI collected the ADAS tests on the same SHA (1587 passed). The findings are carried residuals (section 5) and one condition that rests on indirect evidence (section 4).
- No ADAS phase is recorded closed by W2 alone, and AHI-ADAS-90 is not claimed.

## 2. W2 qualification run (C-RUN, V-RUN)

- Worktree: the harness worktree at `d4f55a40f` (clean), `uv sync --extra dev-ci --frozen`, Windows. No xdist, no provider calls.
- Command (one run, one shell, both ADAS tiers):
  `uv run --frozen pytest tests/unit/runtime/adaptive/agent_design_search tests/integration/runtime/adaptive/agent_design_search -q -rs --tb=short --junitxml=.tmp/proof/AHS-W2-09/run-1/adas-junit.xml`
- Result: **1218 passed, 0 failed, 0 skipped, 1 warning**, 158.76 s, exit 0. Evidence: `.tmp/proof/AHS-W2-09/run-1/adas-junit.xml` and `.tmp/session/tasks/w2cert-unit.log` in the report worktree (untracked session artifacts).
- A first attempt that included `-p no:cacheprovider` aborted with `Unknown config option: cache_dir` (exit 4, no test ran); it is not a result and was rerun without that flag.
- The goal-ledger `test-claim` / `test-record` verbs were not used: this sub-agent has no open goal.

Per-family and per-witness results, from the junit file (all passed):

| Family or witness | Cases passed |
|---|---|
| `test_ahs_w2_01_static_gate.py` | 56 |
| `test_ahs_w2_02_strategy.py` | 36 |
| `test_ahs_w2_03_probing.py` | 131 |
| `test_ahs_w2_04_composition.py` | 14 |
| `test_ahs_w2_05_selection.py` (positive witness `test_positive_witness_propose_probe_compose_select_restart` plus 6 negatives) | 7 |
| `test_w2_search.py` | 23 |
| W1 families (`test_contracts` 85, `test_archive` 265, `test_sqlite_archive` 12, `test_w1_regression_inventory` 17, `test_w1_witness_matrix` 6, audit witnesses 43, section 5.30 witnesses 10, gap closure 9) | all passed |
| Tenant-isolation and foreign-scope negatives (60 cases whose name contains foreign, cross_tenant or tenant; includes `test_cross_tenant_parent_is_refused_without_exposing_contents`, `test_w2_foreign_*`, `test_w2_search_foreign_scope_never_reaches_the_strategy`, `test_domain_delta_for_another_task_class_or_tenant_is_refused`, `test_aud07_foreign_*`) | 60 |
| W6-control negatives: foreign scope `test_w6_promotion::test_foreign_scope_policy_denial_and_tampering_are_rejected`; poisoned draft/evidence `test_w6_promotion::test_missing_or_poisoned_evidence_fails_closed` and `test_experience::test_poisoned_memory_records_never_influence*`; gate bypass `test_hooks::test_hook_cannot_bypass_a_failed_gate_or_mutate_the_callers_result` and `test_w6_gap_closure::test_rollback_monitor_does_not_bypass_authorization` | all passed |
| AUD-08 type witness `test_w1_aud08_type_witness.py` | 5 |

The W1 pre-W2 digest golden comparison `test_w1_serialized_records_and_bundle_digests_match_the_pinned_baseline` (AHS-W2-01 acceptance, OQ-07) is in `test_ahs_w2_01_static_gate.py` and passed; it tolerates exactly the four additive null keys named in the W2-01 record and fails on any other difference.

Limit: "W6-control negatives" are matched by the tests' own names, not by a W6 matrix (none is named in the specification); adequacy of the node choice is not independently audited. The AUD-08 witness passes; pyright itself was not run (same position as W1 section 7: the product write set residual of 11 baselined errors is guarded against growth, not cleared).

## 3. Package verdicts AHE-W2-01..05 (and AHS-W2-08)

Verdict: PASS, PASS_WITH_FINDINGS, FAIL.

| Package | Verdict | Basis (ran or read) |
|---|---|---|
| AHE-W2-01 static gate (AHS-W2-01, PR #1945) | PASS_WITH_FINDINGS | Ran: 56 cases. Every seeded violation is rejected before dispatch, with structured reason and archive record; valid candidate passes; foreign task class, tenant and workspace deltas refused; W1 digest golden passed. Findings (read, record "Limits"): no production proposal path declares a surface and no production composition supplies a non-empty allow-list policy (gate complete for what a draft can declare, not exercised end to end in production); baseline arm dispatches before candidate gating; reference checks are syntactic; the scaffold half of 20.6, 20.8, 20.10, 20.12 stays deferred (D-2). |
| AHE-W2-02 strategy (AHS-W2-02) | PASS | Ran: 36 cases. Cap of 3 enforced (`test_hard_cap_clamps_an_unvalidated_objective_and_strategy`), duplicates and baseline-equivalents refused, context is the only scope source, foreign context refused without proposal (five fields). Read: the W1 strategy keeps an optional context by design (accepted W1 tests); the W2 one requires it. Default `max_proposals=2` is a deliberate choice that reserves a slot for the composite; not a defect. |
| AHE-W2-03 probing (AHS-W2-03, PR #1963) | PASS_WITH_FINDINGS | Ran: 131 cases covering trial width 1 and 2 crossed with `max_parallel_nodes` 1, 2, 4: comparability mismatch fails closed before dispatch, distinct roots, repeated gate failure stops, reservations stay within limit, sequential and parallel evidence equivalent, unknown accounting blocks admission, cancellation and deadline keep references. Findings (record "Limits"): the comparability binding covers the baseline orchestration profile, not the effective model and sampling settings on the execution side (needs the Execution owner; AHS-W2-06 consumer); concurrent use of the durable ledger by parallel arms is not extended (reconciliation is serial); fake port, unit level. "1, 2 and 4" is read as trial width {1,2} (W2D-4 cap 2) and node value {1,2,4}; this reading is the record's, and the auditor agrees it follows RM section 9 D-1'. |
| AHE-W2-04 composition (AHS-W2-04, PR #1965) | PASS | Ran: 14 cases (memory and SQLite): each conflict class refused with a rule id, digest order-independent and different from every parent, `merge_strategy` witness follows the deltas, tampered composites refused at the store, lineage survives SQLite restart, cross-tenant parent refused without leaking contents. Tenant-isolation verdict of the record (isolated on tested paths, memory and SQLite stores only) is supported by the 60 passed negatives; no other store exists. |
| AHE-W2-05 composite selection (AHS-W2-05, PR #1973) | PASS_WITH_FINDINGS | Ran: 7 cases. Positive witness passed end to end including SQLite restart; a regressing composite whose parents succeeded is rejected; no measured gain retains baseline; missing evidence abstains; exhausted budget selects no composite; selection outcome never changes a lifecycle state. Finding: see section 5 (a composite can only tie, never strictly win). |
| AHS-W2-08 scaffold bridge (conditional) | PASS (outcome B, nothing built) | Read: the AHS-W2-07 table records 8 of 8 rows deferred under D-2 and D-3 and no un-deferral. Re-checked at W2-CERT: `grep` finds no `AgentScaffoldBridge` or `MetaAgentSearchStrategy` symbol in any `*.py`, and no un-deferral record in `docs/`, `governance/`, `coordination/`, `agent-env/` (only the reservation texts). No AHS-W2-08 record file exists as such; under outcome B the AHS-W2-07 table is the record (specification AHS-W2-08 Results). |

## 4. CI collection and the execution-budget regression set (AHS-W1-02, OQ-08)

- `adas-tests` job, `.github/workflows/unit-tests.yml` (read at W2-CERT): collects `tests/unit/runtime/adaptive/agent_design_search` and `tests/integration/runtime/adaptive/agent_design_search` plus the adjacent families and the budget-gate files, on pull_request and on push to `main` and `development`, then asserts no skip and that both ADAS tiers appear.
- Push run on the W2-CERT SHA: Regression gate run `49275021793` (event push, `development`), **conclusion success**; job `adas-tests` success (all steps incl. "Assert ADAS proof executed (no skip, both tiers)"). Job log: **1587 passed, 1 warning in 58.44 s** (W1-CERT CI/local: 1280; the rise is the W2 and later ADAS tests). Merge commit of PR #1973 is `d4f55a40f`.
- Not narrowed: `git diff cf0c61d6d d4f55a40f -- .github/workflows/unit-tests.yml` is empty, as are the diffs of `w1_regression_inventory.json` and `test_w1_regression_inventory.py`; every path in the job selection exists in the tree; the ten `tests/unit/runtime/execution/budget/*` files and the budget architecture and conformance files are still listed; `test_w1_regression_inventory.py` (17 cases) passed in section 2. The set is therefore identical to the one collected at W1-CERT, which was identical to AHS-W1-02.
- Enterprise audit (REG section 5 / AUD-09 position, as accepted for W1 under option (a)): no push enterprise-audit run exists for `d4f55a40f`; the latest push run is `49229679568` on `e8d67040e` (success). The diff from W1-CERT to W2-CERT touches no audited path (`intergrax/platform`, `scripts/enterprise_audit`, `tests/qualification/ent_audit_x`, `.github/workflows`, empty `git diff --stat`), and the pull_request run for the merge commit was cancelled (not a result). The condition is met only indirectly, as in W1. The auditor did not dispatch any workflow and did not run the audit's FAST CLI.

## 5. Residuals carried forward and judgement of the positive witness (RM section 12 W2)

Carried from the records, not settled here:

1. A composite can only tie, never strictly win, under the current evaluator (`passed` needs quality 1.0, `cost_normalized=0.0`, parents must pass): the tie goes to the single candidate. The fix (a cost or latency term) is AHS-W3/AHS-W5 work. A regressing composite ends as `ABSTAIN`, not `RETAIN_BASELINE`, because the lab baseline does not pass (evaluator rule, AHS-W3).
2. Execution-side attestation of effective model settings (W2-03) and true concurrent ledger use: Execution owner, AHS-W2-06.
3. W2-01: no production surface declaration or allow lists; scaffold half deferred (D-2).
4. The W2 probing and composition witnesses use deterministic fake ports and the test-owned root seam; R-11 (Execution-owned root port) remains a W7 precondition as accepted for W1. AHS-W2-06 (controller integration) is outside this certification.
5. The lifecycle and exhausted-budget tests of W2-05 guard behaviour the code had by construction (record "Limits"); they are regression guards, not red-before-green proofs.

Judgement: RM section 12 requires "a positive witness covering propose, probe, compose, select and restart". As executed, `test_positive_witness_propose_probe_compose_select_restart` proposes distinct single candidates, probes them through the budgeted runner, composes a composite with multi-parent lineage, evaluates the composite as its own root execution, selects by the stated ranking and reloads the result and lineage from SQLite after restart; the record reports a mutation check on the tie rule. All five stages are covered, so the criterion **is satisfied as written**. It does not demonstrate that a composite is better than its parents; that is not what section 12 asks for in W2 (W3 owns "selection cannot override mandatory failures", RM section 12), but it limits what the witness may be cited for: mechanism and composition, not adaptive gain. The authority may still choose to hold W2 exit until a strictly winning composite exists; the auditor recommends against, because that needs W3/W5 evaluator work (request D-W2-6).

## 6. Limits

- LAB evidence only; nothing is STRICT or PRODUCT qualified. One run at one SHA on Windows; CI on ubuntu-24.04 provides the second environment for the same selection. No repeat for flakiness.
- Verdicts check test pass and record consistency, not test adequacy; the auditor read the records' witness-to-clause maps and the test names, and did not mutate code.
- Not run: pyright, the enterprise-audit FAST CLI, any workflow dispatch, the broader adjacent families of the CI selection (collected by CI, 1587 passed).
- No ADAS phase is closed by W2 alone; AHI-ADAS-90 is not claimed; AHS-W2-06 and W3 to W5 items are not certified here.
