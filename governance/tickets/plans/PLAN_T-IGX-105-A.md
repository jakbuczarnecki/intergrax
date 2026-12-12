# PLAN T-IGX-105-A — AHE W2 Propose-Probe-Compose (LAB, configuration-only)

## 0. Status and basis

- Status: **PLANNED**. Execution is **NOT started**. This plan holds no File Exchange SPEC, no reserved sequence number and no enrollment in any delivery method.
- Current authority: preparation of this plan and its ticket only (OD-AHE-W2 option A, section 1). No product or test change is authorized by this document.
- Basis: static reading on 2026-12-04. Findings read at `6554751a6`; `origin/development` `ed7322dc8` shows no difference under `intergrax/runtime/adaptive` or `intergrax/contracts`. No test, lint or type check was run for the analysis.
- Sources: AHE roadmap (W2, ADAS matrix, execution rules); AHE architecture 5.2-5.6, 5.9, 5.10, 5.17, 5.18; ADAS plan satellite `ADAPTIVE_HARNESS_INTELLIGENCE_agent_design_search.md` (AHI-ADAS-20/40, authoritative for those rows); ADAS product code (parts); W1 dossier.

## 1. Operator decision

### 1.1 OD-AHE-W2 (text of the decision as presented)

> **OD-AHE-W2 - Authorization of AHE Wave 2 (Propose-Probe-Compose), LAB, configuration-only.** Choose one option and answer D-1 to D-4. Nothing in this decision authorizes production activation, promotion, trusted memory publication, external effects, W3 or later waves, F-AHE-08 settlement, `96079e545` disposition or any G6/IIAC verdict.

| Option | Content | Consequence | Cost |
|--------|---------|-------------|------|
| **A (recommended)** staged | Now: authorize W2 plan and ticket preparation only. B01 execution after AHE-0004 is accepted. B02 and B03 execution additionally after W1 formal acceptance | Contract work proceeds without touching the AHE-0004 write set; search and composition are built on accepted accounting semantics | B02 waits for R-01/R-02/R-07; idle time possible after B01 |

| ID | Question | Recommendation | Alternative and consequence |
|----|----------|----------------|-----------------------------|
| D-1 | Second admitted configuration surface (required by K-1/K-2) | One existing governed prompt/instruction **reference** field of the same orchestration profile version, finite allow-listed values. The architect must verify the exact field and its owner before B01 SPEC; this proposal did not verify that it exists | Existing execution-strategy field (owner check needed). Only more `merge_strategy` values: W2-02 possible, W2-04 not satisfiable |
| D-2 | Scaffold materialization (AHI-ADAS-20.1-20.4 and related) | `DEFERRED_WITH_REASON`; W2 stays configuration-only | Include: adds sandbox, manifest, import/path controls, new security review; separate batch |
| D-3 | Proposal source | Deterministic rule-based only; no model calls | Model-driven proposal (40.9 and beyond): needs provider budget, aggregate accounting of proposal calls, non-deterministic witnesses |
| D-4 | W2 LAB caps | At most 3 candidates (2 single + 1 composite), 4 root executions including baseline, 1 iteration, parallel width 2; token, cost and deadline finite per objective | Higher caps: more combinations and test surface; value-based allocation remains W5 |

### 1.2 Decision record OP-4 (verbatim)

> OP-4 (B2, 2026-12-04): Operator chose OD-AHE-W2 option A (staged) and accepted D-1..D-4 as recommended in agent-env/plans/AHE_W2_CONTRACT_PROPOSAL.md s.8: now W2 plan + ticket preparation only; B01 execution after AHE-0004 accepted; B02/B03 additionally after W1 formal acceptance. D-1 one governed prompt/instruction reference field (existence + owner to be verified by architect before B01 SPEC); D-2 scaffold materialization DEFERRED_WITH_REASON; D-3 deterministic rule-based proposals only; D-4 LAB caps <=3 candidates (2 single + 1 composite), <=4 root executions incl. baseline, 1 iteration, parallel width 2, finite token/cost/deadline. No production, promotion, W3+, F-AHE-08, 96079e545 or G6/IIAC authority implied.

### 1.3 D-1 re-decision (supersedes the D-1 row in 1.1 and the D-1 wording of OP-4)

D-1 is re-decided from "governed prompt/instruction reference field" to the existing orchestration-version key `max_parallel_nodes` with a finite ADAS allow-list, because the described field does not exist (section 2). The coordinating session adopted option 1 of section 2 under the Operator standing instruction OP-5. Records from the orchestration decision log (verbatim):

> OP-5 (2026-12-04): Operator standing instruction: autonomously complete a launch-ready plan of the full AHE roadmap, split into subsections; adopt recommended options for open questions; do NOT start implementation; report when ready.

> D-1' (adopted under OP-5): option 1 = existing orchestration-version key applied by the resolver, `max_parallel_nodes`, with a finite ADAS allow-list (exact values set in W2 plan). B01 no longer blocked on D-1.

### 1.4 Staging conditions

| Batch | Execution condition |
|-------|---------------------|
| W2-B01 | AHE-0004 accepted (no longer blocked on D-1) |
| W2-B02 | B01 accepted, **and** W1 formal acceptance |
| W2-B03 | B02 accepted, **and** W1 formal acceptance |

Full entry and exit conditions: section 8.

## 2. D-1 verification and re-decision

The prompt/instruction reference field that D-1 first described does not exist. Nothing is invented by this plan.

Evidence:

- A profile version is `ProfileVersionRecord` with a free `artifact_payload: dict[str, Any]` (`intergrax/runtime/adaptive/contracts.py:107-142`); kinds are ORCHESTRATION, RAG, LLM_ROUTING, POLICY_FRAGMENT (`:38-44`).
- `ProfileVersionStore` (`intergrax/runtime/adaptive/profile_version_store.py:19-44`) stores the payload opaquely: no field schema, no allow-list.
- `OrchestrationProfile` (`intergrax/contracts/host_profile_slices.py:203-221`, `extra="forbid"`) has no prompt or instruction reference field.
- `apply_orchestration_profile_version` (`intergrax/runtime/adaptive/profile_orchestration_resolver.py:19-36`) applies only `max_parallel_nodes`, `retry_policy_name` and `long_running_enabled`. It does not apply `merge_strategy`, which within ADAS is read by `static_gate.py:94`.
- Prompt identifiers exist on `ReasoningProfile` (`intergrax/contracts/reasoning_profile.py:19-24`): free strings on a host environment slice, not a profile version artifact, no allow-list.

Options considered:

| Option | Content | Consequence | Cost | Outcome |
|--------|---------|-------------|------|---------|
| 1 | An orchestration-version key that the resolver really applies, with a finite domain (`long_running_enabled` or `max_parallel_nodes`) | AHE-W2-02 and AHE-W2-04 satisfiable without a new owner contract; weaker "design" value | One decision | **Adopted** with `max_parallel_nodes` (1.3) |
| 2 | A governed prompt reference with an allow-list on the orchestration profile (owners: contracts and adaptive profile owner), own ticket before B01 | Keeps the first intent of D-1 | Extra owner batch before B01 | Not adopted |
| 3 | `ReasoningProfile.planner_prompt_id` as a second artifact | Breaks "same profile version"; new artifact surface | New artifact identity, lineage and digest handling | Not adopted |

### 2.1 Admitted second surface: `max_parallel_nodes`

- ADAS allow-list for the replacement value: **{1, 2, 4}** (serial, minimal fan-out, doubled fan-out), inside the contract bound 1..256 (`intergrax/contracts/host_profile_slices.py:213`).
- The prior value is the baseline's actual value, which may be unset (`None`, the contract default) or any contract-valid integer. The replacement is never unset and must differ from the prior value, so at least two distinct alternatives exist for any baseline.
- The replacement must be a strict integer: a boolean is rejected. The resolver accepts any `int >= 1` (so also `True`) and applies it with `model_copy`, which does not revalidate the 256 bound; the ADAS allow-list, enforced by `static_gate.py` with a structured rule ID, is the control. The resolver and the contracts are not changed.
- W2 delta models are separate from the W1 `ConfigurationDelta` (section 7).
- The profile field `max_parallel_nodes` is unrelated to the D-4 search parallel width of 2 (concurrent trial arms).
- Composition pairs a `merge_strategy` delta with a `max_parallel_nodes` delta (different fields). The resolver applies `max_parallel_nodes` but not `merge_strategy`; a B02 entry condition requires a witness for how each delta reaches the trial configuration.

## 3. Findings that shape the contract

Paths in this table are relative to `intergrax/runtime/adaptive/agent_design_search/`.

| ID | Finding (code) | Consequence |
|----|----------------|-------------|
| K-1 | `ConfigurationDelta` admits only `merge_strategy` with `last_wins`/`concat` (`contracts.py:534-555`). Any baseline has exactly one distinct alternative | AHE-W2-02 and AHE-W2-04 are **not satisfiable** on the W1 surface |
| K-2 | Composition needs at least two changes on **different** fields; more `MergeStrategy` values (`structured_json`, `citation_preserving`) give alternatives but always conflict with each other | A second admitted surface is required (D-1) |
| K-3 | W1 caps are hard validators: 1 candidate, 1 iteration, 2 root executions (`contracts.py:509-513`), 1 generated ID per run (`:864`); `RuleBasedVariantStrategy` returns None unless `max_candidates == 1` | W2 needs an explicit W2 profile; W1 validators and stored records must keep validating unchanged |
| K-4 | Lineage is single-parent (`parent_candidate_id`, `archive.py::validate_parent_link`) | Immutable composite lineage needs a contract and archive extension |
| K-5 | `AgentDesignSearchPolicy` holds one pending reconciliation and one admitted budget | Parallel trials need per-arm reservation against the canonical ledger, not a new budget authority |
| K-6 | No production `AdasRootExecutionPort`; the evaluator synthesizes evaluation references (W1 dossier R-11) | "Comparable isolated trials" is provable only in LAB unless the W1 R-11 judgement requires more |

## 4. Common rules for all packages

- Tier: all product code stays in `intergrax/runtime/adaptive/agent_design_search/` (ADAS keeps canonical ownership, architecture 5.17). No import from `agents/` or `applications/`. No new AHE package, engine, evaluator, archive, budget or promotion authority. Existing component names are reused.
- Excluded: production promotion, trusted experience publication, external effects, model-driven proposal (D-3), blinded or multi-criteria selection (W3), experience reuse (W4), dynamic allocation or expected-value stopping (W5).
- Caps (D-4): at most 3 candidates (2 single + 1 composite), 4 root executions including baseline, 1 iteration, parallel width 2; token, cost and deadline finite per objective.
- Every batch: tenant and workspace isolation negatives; W6 control negatives (foreign scope, poisoned draft, gate bypass, AHI-ADAS-90.5-90.7 style) without claiming ADAS-90.
- Compatibility: W1 profile behaviour, serialized W1 records, bundle digests and SQLite archive rows remain readable and identical. W1 tests are not weakened or deleted.
- Not claimed: no AHI-ADAS phase or whole obligation is closed by W2 mapping alone.

Path abbreviations: `P/` = `intergrax/runtime/adaptive/agent_design_search/`, `U/` = `tests/unit/runtime/adaptive/agent_design_search/`, `I/` = `tests/integration/runtime/adaptive/agent_design_search/`.

## 5. Packages

Test node names are proposals until a batch SPEC pins them. RED = the node fails on its stated assertion on unchanged product source (test-only commit); a bare import or collection error is not accepted as RED, so where a new symbol is needed the node asserts through an existing seam or the batch SPEC declares the interface stub first. GREEN = passes on the frozen candidate. KEEP = green before and after.

### AHE-W2-01 Invariant/domain refinement

- Acceptance (roadmap): separate change scopes and leakage prevention. Architecture 5.6 Propose.
- Obligations: AHI-ADAS-20.5, 20.7, 20.9, 20.11 (extensions, configuration-only reading), AHI-ADAS-40.2.
- Write set: `P/contracts.py` (typed change scope `invariant` | `domain` on each delta, domain binding to tenant, workspace, task_class; W2 profile discriminator), `P/static_gate.py` (scope rules, structured rule IDs), `P/__init__.py`; `U/test_contracts.py`, `U/test_static_gate.py`.
- RED/GREEN:
  - `U/test_static_gate.py::test_w2_domain_delta_rejected_for_other_task_class`
  - `U/test_static_gate.py::test_w2_domain_delta_cannot_be_declared_invariant`
  - `U/test_static_gate.py::test_w2_foreign_tenant_domain_reference_rejected`
  - `U/test_static_gate.py::test_w2_excluded_surface_rejected_with_rule_id`
  - `U/test_contracts.py::test_w2_delta_requires_declared_change_scope`
- KEEP: `U/test_contracts.py::test_w1_profile_records_validate_unchanged`
- Scope classification is assigned by an admitted-surface table owned by ADAS, never by the proposing strategy.

### AHE-W2-02 Multiple bounded candidates

- Acceptance: distinct validated configuration alternatives.
- Obligations: AHI-ADAS-40.3 (candidate and iteration caps), 40.7, 40.8; 20.5, 20.11 applied per candidate. 40.9 stays an unimplemented, tracked obligation under D-3.
- Write set: `P/contracts.py` (finite W2 caps, second admitted surface `max_parallel_nodes` with allow-list {1, 2, 4}, section 2.1), `P/strategies.py`, `P/static_gate.py`, `P/__init__.py`; `U/test_strategies.py`, `U/test_contracts.py`, `U/test_static_gate.py`.
- RED/GREEN:
  - `U/test_strategies.py::test_w2_proposes_distinct_candidates_up_to_cap`
  - `U/test_strategies.py::test_w2_duplicate_configuration_digest_not_proposed`
  - `U/test_strategies.py::test_w2_baseline_equivalent_candidate_not_proposed`
  - `U/test_contracts.py::test_w2_unbounded_or_over_cap_limits_rejected`
  - `U/test_static_gate.py::test_w2_each_candidate_gated_and_rejection_archived`
  - `U/test_static_gate.py::test_w2_max_parallel_nodes_outside_allow_list_rejected_with_rule_id`
  - `U/test_static_gate.py::test_w2_max_parallel_nodes_bool_or_unset_replacement_rejected`
- KEEP: `U/test_strategies.py::test_no_proposal_when_max_candidates_not_one` (W1 profile)

### AHE-W2-03 Sequential and parallel search

- Acceptance: comparable isolated trials within aggregate budgets. Architecture 5.6 Probe, 5.9.
- Obligations: AHI-ADAS-40.1, 40.3, 40.4, 40.6, 40.10.
- Write set: `P/search_policy.py` (per-arm reservation and reconciliation, finite parallel width, unknown accounting blocks further admission), `P/search_controller.py`, `P/contracts.py` (multi-candidate run, per-arm references, stop reasons), `P/experiment_bridge.py` (comparability binding: same task input, dataset, model settings, per-arm envelope), `P/__init__.py`; `U/test_search_policy.py`, `U/test_search_controller.py`, `U/test_experiment_bridge.py`, new `I/test_propose_probe_compose.py`.
- RED/GREEN:
  - `U/test_search_policy.py::test_w2_parallel_reservations_never_exceed_aggregate`
  - `U/test_search_policy.py::test_w2_one_unknown_arm_blocks_new_admission`
  - `U/test_search_controller.py::test_w2_sequential_and_parallel_yield_equivalent_evidence`
  - `U/test_search_controller.py::test_w2_cancel_or_deadline_stops_dispatch_and_keeps_dispatched_refs`
  - `U/test_search_controller.py::test_w2_repeated_gate_failure_stops_search`
  - `U/test_experiment_bridge.py::test_w2_non_comparable_arm_conditions_fail_closed`
  - `I/test_propose_probe_compose.py::test_w2_trials_isolated_distinct_root_ids_no_shared_state`
- KEEP: all nodes of AHE-0004 R01-R04 (accounting terminal integrity generalised to N arms, never weakened)
- Stop condition "no improvement" (40.4) is deterministic only; value-based stopping stays W5.
- Reservation model: section 6.

### AHE-W2-04 Candidate composition

- Acceptance: conflict rejection and immutable composite lineage. Architecture 5.6 Compose.
- Obligations: AHI-ADAS-40.1, 40.2, 40.6; 20.5, 20.11 on the composite; reuses ADAS-10.9-10.12 archive ownership.
- Write set: new `P/composition.py` (pure deterministic merge of gated and evaluated deltas), `P/contracts.py` (ordered parent set and composition manifest with digests), `P/archive.py`, `P/sqlite_archive.py` (multi-parent lineage, cycle and cross-scope rejection), `P/static_gate.py`, `P/__init__.py`; new `U/test_composition.py`, `U/test_archive.py`, `U/test_sqlite_archive.py`.
- RED/GREEN:
  - `U/test_composition.py::test_same_field_conflict_rejected`
  - `U/test_composition.py::test_unevaluated_or_unsupported_parent_rejected`
  - `U/test_composition.py::test_cross_tenant_objective_or_baseline_parents_rejected`
  - `U/test_composition.py::test_composite_digest_is_order_independent_and_new_identity`
  - `U/test_archive.py::test_composite_lineage_is_immutable_and_acyclic`
  - `U/test_sqlite_archive.py::test_composite_lineage_survives_restart`
- KEEP: existing single-parent lineage nodes and reading of a W1-written database

### AHE-W2-05 Composite verification

- Acceptance: re-evaluation of the combined configuration before selection. Architecture 5.4, 5.6.
- Obligations: AHI-ADAS-40.5, 40.6, 40.10; reuses the existing `AgentCandidateEvaluator` (ADAS-30 extensions stay W3).
- Write set: `P/search_controller.py`, `P/candidate_evaluator.py` (ranking over N, no inherited parent verdict), `P/contracts.py`, `P/archive.py` (selection requires the composite's own current evaluated snapshot); `U/test_candidate_evaluator.py`, `U/test_search_controller.py`, `I/test_propose_probe_compose.py`.
- RED/GREEN:
  - `U/test_search_controller.py::test_composite_never_selected_without_own_evaluation`
  - `U/test_candidate_evaluator.py::test_parent_success_does_not_transfer_to_composite`
  - `U/test_candidate_evaluator.py::test_ranking_preserves_rejected_candidates_and_abstains`
  - `I/test_propose_probe_compose.py::test_regressing_composite_rejected_best_single_or_baseline_kept`
  - `I/test_propose_probe_compose.py::test_composite_budget_exhausted_yields_no_composite_selection`
  - `I/test_propose_probe_compose.py::test_positive_witness_propose_probe_compose_select_and_restart`

### Deferred inside W2 (D-2, `DEFERRED_WITH_REASON`)

AHI-ADAS-20.1-20.4, 20.6, 20.8 (generated-file part), 20.10 and the scaffold half of 20.12: executable scaffold materialization. Architecture 5.5 and 5.17 allow deferral; W2 acceptance is configuration-only. The ADAS-20 gate command `test_scaffold_bridge.py` is therefore not part of W2.

## 6. Concurrent budget reservations

- `ExecutionBudgetLedgerPort` (`intergrax/contracts/execution_budget_ledger_port.py:41-72`) declares no concurrency semantics.
- `InMemoryExecutionBudgetLedger` is thread-safe (`intergrax/runtime/execution/budget/ledger.py:157-167`; lock held through reserved grant and parent debit `:169-239`; release `:261-279`; root snapshot `:312-314`).
- `DurableExecutionBudgetLedger` (`intergrax/runtime/execution/budget/persistence.py:449-518`) has no in-process lock around inner mutation plus compare-and-swap; concurrent callers may hit `StaleRunBudgetSnapshotWriteError` and a reload (inference from code, untested).
- ADAS policy today uses only `snapshot_root_available` and `consume_budget` (`P/search_policy.py:133,185`) and one `_reconciliation_pending` (`:42,:100,:156`).
- Plan: B02 reserves per arm through `grant_child_budget` and reconciles serially in the single controller thread; only trial execution is parallel. No ledger change. A SPEC that needs concurrent ledger calls on the durable ledger is an owner escalation.

## 7. Compatibility

- ADAS records are frozen with `extra="forbid"`; `ADAS_CONTRACT_SCHEMA_VERSION="1.0"` is an unvalidated string (`P/contracts.py:23,431,1564`).
- The W2 profile discriminator is realised as separate W2 models; W1 models gain no fields (a defaulted field would change dumps and therefore possibly bundle digests — inference).
- SQLite (`P/sqlite_archive.py:32-57`, `CREATE TABLE IF NOT EXISTS`, single `parent_candidate_id`): an additive side table holds ordered composite parents; no `ALTER`; W1 databases stay readable unchanged.
- Rejected alternative: schema version 2.0 with a migration (touches W1 rows).

## 8. Batches

`P/`, `U/` and `I/` expand as in section 4; the listed paths are the exact write set of the batch. A needed path outside it (for example a ledger port under `intergrax/contracts/` or the resolver) is an escalation to that owner, not an in-batch edit. Each batch SPEC restates its paths and nodes. `I/test_minimum_adaptive_loop.py` is never edited. Roadmap and ADAS register updates are a separate documentation publication.

### 8.1 W2-B01 — scopes and bounded candidates (AHE-W2-01, AHE-W2-02)

- Write set (7): `P/contracts.py`, `P/static_gate.py`, `P/strategies.py`, `P/__init__.py`, `U/test_contracts.py`, `U/test_static_gate.py`, `U/test_strategies.py`.
- RED/GREEN: all RED/GREEN nodes listed under AHE-W2-01 and AHE-W2-02 in section 5.
- KEEP: `U/test_strategies.py::test_no_proposal_when_max_candidates_not_one` (existing); every existing node of the ADAS unit modules and of `I/test_minimum_adaptive_loop.py`; `U/test_contracts.py::test_w1_profile_records_validate_unchanged` (new preservation node: green on unchanged source and on the candidate).
- Gates: section 9.
- Entry: AHE-0004 accepted and its candidate contained in the base; Operator approval of this plan digest recorded in the ticket; ADAS batch-versus-one-phase-per-PR reconciliation (F-AHE-05); W1 R-10/R-11 judgements recorded; section 9 baseline gates green on the base; File Exchange SPEC published as the only active implementation SPEC.
- Exit: RED evidence on unchanged product source; all GREEN and KEEP nodes pass on one frozen SHA and tree; section 9 pre gates PASS with independent-pass; product publication, REPORT, post gates and Coordinator acceptance.

### 8.2 W2-B02 — sequential and parallel search (AHE-W2-03)

- Write set (9): `P/search_policy.py`, `P/search_controller.py`, `P/experiment_bridge.py`, `P/contracts.py`, `P/__init__.py`, `U/test_search_policy.py`, `U/test_search_controller.py`, `U/test_experiment_bridge.py`, new `I/test_propose_probe_compose.py`.
- RED/GREEN: all RED/GREEN nodes listed under AHE-W2-03 in section 5.
- KEEP: all AHE-0004 R01-R04 nodes; every ADAS unit and integration node green at B01 acceptance.
- Gates: section 9.
- Entry: B01 accepted; W1 formal acceptance; CI state allows post gates (R-07, R-08); the cancel-after-baseline residual (section 10) fixed under a W1 ticket or included in the SPEC; the SPEC states, with a witness node, how each admitted delta reaches the trial configuration (if one cannot within the write set: owner escalation); reservation model per section 6.
- Exit: as B01, plus equivalent evidence for sequential and parallel runs within the D-4 caps.

### 8.3 W2-B03 — composition and composite verification (AHE-W2-04, AHE-W2-05)

- Write set (15): new `P/composition.py`, `P/contracts.py`, `P/archive.py`, `P/sqlite_archive.py`, `P/static_gate.py`, `P/search_controller.py`, `P/candidate_evaluator.py`, `P/__init__.py`, new `U/test_composition.py`, `U/test_archive.py`, `U/test_sqlite_archive.py`, `U/test_static_gate.py`, `U/test_search_controller.py`, `U/test_candidate_evaluator.py`, `I/test_propose_probe_compose.py`.
- RED/GREEN: all RED/GREEN nodes listed under AHE-W2-04 and AHE-W2-05 in section 5, plus `U/test_static_gate.py::test_w2_composite_gated_like_single_candidate`.
- KEEP: existing single-parent lineage nodes; reading of a W1-written database; every ADAS unit and integration node green at B02 acceptance.
- Gates: section 9, plus tenant isolation verdict on multi-parent lineage.
- Entry: B02 accepted; W1 formal acceptance.
- Exit: as B01, plus the positive witness (propose, probe, compose, select, restart) and independent certification of the W2 exit.

## 9. Gates (per batch)

One test process at a time, run serially.

| Gate | Command or evidence |
|------|---------------------|
| `focused-adas` | `uv run --no-sync pytest -q tests/unit/runtime/adaptive/agent_design_search/ tests/integration/runtime/adaptive/agent_design_search/` |
| `adjacent-adaptive` | `uv run --no-sync pytest -q tests/unit/runtime/adaptive/ --ignore=tests/unit/runtime/adaptive/agent_design_search/` (count reported separately) |
| `experiment-pdc` | the experiment and evaluation regression commands in the test contract of [`T-IGX-093-D.md`](../T-IGX-093-D.md) |
| `execution-budget` | the 61-module set registered under `OD-AHE-08` in the same ticket, or its successor restated by the batch SPEC, with no narrowing; one consolidated invocation |
| `ruff` | `uv run --no-sync ruff check` and `ruff format --check` on the batch write set |
| `pyright` | `uv run --no-sync pyright intergrax/runtime/adaptive/agent_design_search` |
| `compileall` | `uv run --no-sync python -m compileall -q intergrax/runtime/adaptive/agent_design_search` |
| `plan-digest` | `uv run --no-sync python scripts/governance/plan_digest.py governance/tickets/plans/PLAN_T-IGX-105-A.md` |
| `ticket-governance` | `uv run python -m scripts.governance.igx_gov ticket` |
| `independent-pass` | fresh-session verifier on the same SHA and tree |
| Post | `regression-ci`; `enterprise-audit`; `independent-certification` (distinct auditor and certifier roles) |

- Additional: tenant isolation verdict; changed-file inventory; a CI run that actually collects ADAS nodes on the candidate, or recorded acceptance of replay evidence (W1 dossier R-08).
- Program gate: **AHE-G3** (PPC and selection qualification) also covers W3, so the W2 exit does not by itself pass AHE-G3.

## 10. Open W1 dependencies (state as of 2026-12-04)

| Item | State | Effect on W2 |
|------|-------|--------------|
| AHE-0004 candidate `5ba7fe447` / tree `085a94e6f` | Independent verifier PARTIAL; `publication_permitted=false`; push waits on owner fixes of 11 pre-existing cross-domain nodes (Operator option A, no waiver), then rebase, re-taken witnesses, verifier delta replay | **Hard blocker** for any W2 SPEC: it is the active SPEC and binds `search_policy.py`, `search_controller.py` and three test modules; one active implementation SPEC per roadmap. The same 11 nodes would fail the W2 inventory gate |
| W1 formal acceptance (R-01, R-13) | PENDING; G6/IIAC not commissioned | Mandatory for B02 and B03 execution under option A |
| F-AHE-08 (R-02) | Formal reconciliation NOT_CLOSED | W1 closure blocker; W2 must not create new mixed product/documentation candidates |
| `96079e545` metadata (R-03, R-03a) | DISPOSITION_PENDING | Operator only; no W2 technical dependency; history preserved |
| CI red / ADAS not collected (R-07, R-08) | Open (R-07 not re-read at current head) | Post gates cannot be PASS while red |
| Witness gaps, evaluation/composition reuse, evidence digests (R-10, R-11, R-12) | Open for certifier/Operator judgement | A remediation outcome may change `contracts.py`, evaluator or bridge: settle before B01/B02 |
| Verifier residual: cancel after baseline root drops `baseline_ref` and `resource_accounting` (recorded in the AHE orchestration decision log; not the dossier R-14) | Open, outside AHE-0004 | Affects N-arm cancellation evidence; fix under a W1 ticket or include explicitly in B02 |
| Documentation status drift (dossier R-14) | Open | Fix before W2 register rows cite statuses |

## 11. Publication route

1. This plan and ticket T-IGX-105-A; Operator approval line with the plan digest; ADAS batch-versus-one-phase-per-PR reconciliation (W1 precedent F-AHE-05) before any execution.
2. File Exchange 1.5, domain `adaptive-harness-evolution`, next unused sequence allocated at SPEC publication; one active implementation SPEC; B01 -> B02 -> B03 strictly sequential.
3. Per batch: SPEC commit -> executor in own worktree -> frozen candidate -> fresh-session verifier -> product publication -> REPORT -> CI on the exact SHA -> Coordinator acceptance (`file_exchange_accept.py` plus roadmap register rows for the AHE-W2 packages).
4. Mode: `DIRECT_DEVELOPMENT` (current AHE route) or `AUTHORIZED_INTEGRATION` (PR, runs PR checks first); recommended `AUTHORIZED_INTEGRATION` because of contract and archive changes. Push, PR and merge remain Operator actions.
5. Commits: English, exactly one `Ref:` trailer, no AI attribution.

## 12. Open before any SPEC

- Operator approval of this plan digest (the ticket line is pending).
- W1 R-10 and R-11 judgements.
- Any concurrent use of the durable ledger (section 6) goes to its owner.
