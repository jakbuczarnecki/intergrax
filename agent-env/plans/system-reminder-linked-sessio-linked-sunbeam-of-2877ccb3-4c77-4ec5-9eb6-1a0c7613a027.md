# K1-B plan: boundaries, contracts and typing

Status: accepted by the orchestrator as a wave-2 draft; on hold. Planning only. Implementation needs `GO K1-B` (wave 2, dedicated worktree, after the SCOPE gate GA.3, with ticket numbers). E1-E3 are decided (section 4).
Baseline: `development` @ `646e63953` (origin/development `1c0b12035`). Findings are static (read and AST scans). No pytest was run.

## Context

AF-CLOSE closes the ARCH-FREEZE stage. K1-B owns tier boundaries, contracts and frozen-surface typing. Most named defects are already fixed in code. The real remaining work is: gate integrity (typing ratchet, boundary gates that CI does not run), one vendor SDK leak (KR-17), the missing non-composition gates (FIND-AF2-13), and one open layer decision (LAYER-OPEN-1).

Binding: D-1 development-as-train; D-4 at most 2 writer lanes with disjoint write sets; OD-AF-11 (TYP-02..05 ratchet on `intergrax/contracts/` plus a TYP-05 reduction target; the rest of the platform is out of freeze scope); `intergrax/` never imports `agents/` or `applications/`; `agents/` never imports `applications/`.

## 1. Findings

| Item | State at HEAD | Remaining work |
|---|---|---|
| FIND-AF2-01 (12 runtime→applications imports) | **Fixed** by T-IGX-043-G (`502b1a36b`, `7fbb93dce`, `5c15b55cd`). No real import remains; only a docstring at `intergrax/runtime/wiring/llm_resolver.py:6`. | Replay evidence (B0), gate closure (B3) |
| FIND-AF2-02 (agents→integrations/tools) | **No production violation.** `check_agent_registry_bypass.py` and `check_agents_no_tier3_imports.py` pass and run in CI (`unit-tests.yml:368,:371`). Contract-leaf imports in `agents/external_contractor_adapter/*` and `agents/web_search_qualifier/steps/web_search_job.py:11` are allowed by DP-14. | Evidence only. Test-only `intergrax.tools` imports (`agents/local_indexer/tests/test_index_job.py:13`, `local_search/.../test_search_job.py:17`, `local_synthesizer/.../test_synthesize_job.py:12`) are out of gate scope: leave them. |
| KR-17 | **Real defect, not an import cycle:** vendor SDK containment. `intergrax/integrations/providers/document_store/mongodb/client.py` `_is_retryable_partition_batch_error` (~:321, used ~:314) imports `pymongo.errors` outside `opens.py`. The register entry (`known_red_register.v1.json:352-370`) has a stale `relational_store/...` path. | B2 |
| KR-18 | **Fixed, not an open cycle** (`e79f17f8a`, `5a13d33cc`; lazy import at `intergrax/applications/contracts/environment_profile/root.py:86`; pinned by gate test `test_wa_kr18_contract_root_no_shared_import.py`). | Register closure only (K0.3/K4) |
| FIND-AF2-13 (dormant contracts) | 11 NOT_COMPOSED entries, all gates PENDING. The 051-F gate covers only deploy trust admission, and its test has no `gate` marker. | B4 (needs E3) |
| T-IGX-077 residue | 077-A (seam ledger) and 077-B (CW-12) are merged and operator-approved 2026-11-26; tickets still read `plan_approved`. 077-C is not a boundary item. | Bookkeeping (K4); gates re-run in B0 |
| 051-G TYP | Code merged. The ratchet is loosened and not run by CI (see below). | B1 |
| FRZ-TYP-01/03 DP-36 debt (Q2-D2) | `nexus_loop.py:724,1081` and `orchestration/nexus_decision_exposure.py:143` return typed `AuthoritativeDecisionExposure[object] \| None`; the debt appears resolved. Inference, to be confirmed by audit. | Evidence only, no K1-A edit |

The brief calls KR-17/KR-18 import cycles. They are not. The real cycle is KR-19 (lane K1-F).

### 1.1 Typing ratchet defects

- `governance/qualification/typ_ratchet_baseline.v1.json` (checker default): any 138, object **358**, getattr **13**, TYP-05 `getattr_string_key` **12**.
- `scripts/qualification/typ_ratchet_baseline.v1.json` (unreferenced copy): object **357**, getattr **11**, `getattr_string_key` **10**.
- The only contracts change since the copy's pin is `866025070` (051-F), in `intergrax/contracts/evaluation_contracts.py` (~:523-545): `resolve_eval_scenario_steps(agent: object, ...)` plus two `getattr(..., "get_steps")`. The governance baseline absorbed +1 object and +2 getattr, so `TYP_RATCHET_PASS` hides a regression.
- The checker compares totals only, so debt can move between files unnoticed.
- The three `test_rw_typ_ratchet_*.py` tests are unit-only. CI runs `-m "gate and not no_ci"`.
- No numeric TYP-05 target is recorded anywhere (OD-AF-11 requires one).

### 1.2 Boundary gate coverage

- `check_intergrax_no_applications_imports.py` passes, is regex-only, and its only caller is `test_faudit_remediation.py:39-49` (no `gate` marker), so CI does not run it.
- CI does cover the rule through `test_seam_ledger_gate.py` (`unit`+`gate`, AST, `seam_ledger.yaml:86-121` rule `lower_layers_no_applications`).
- Rule `tier0_cli_harness_application_wiring` allows `intergrax.applications._shared` and `.contracts` for `intergrax/{cli,harness,scaffold,agent_distribution,debug}`.

### 1.3 Tier-0 → `intergrax.applications` (36 imports, 15 files; LAYER-OPEN-1, decided: E1 option C)

Not part of the 12. The ledger allows them; the draft layer manifest lists them as violations until the layer of these packages is decided. Template strings in scaffold are excluded. Module names omit `intergrax.applications.`; `L` = lazy, `T` = typing-only.

| File | line: module | Proposed target |
|---|---|---|
| `agent_distribution/sqlite_stores.py` | 86T, 1123L `_shared.registry_projection_descriptor` | **Invert**: move descriptor + schema constant to `intergrax/contracts` |
| `cli/apps.py`, `cli/envs.py` | 13 `_shared.registry_ops_wiring` | App-facing seam |
| `cli/doctor_diff_app.py` | 12 `_shared.environment_diff_wiring`; 16 `contracts.application_environment_diff`; 17 `contracts.manifest`; 23L `_shared.product_manifest_registry` | App-facing seam |
| `cli/doctor_health_app.py` | 12 `_shared.health_score_wiring`; 16 `contracts.environment_health_score`; 17 `contracts.manifest`; 23L `_shared.product_manifest_registry` | App-facing seam |
| `debug/router.py` | 36 `_shared.harness_auth`; 43 `_shared.harness_principal` | App-facing seam |
| `harness/__init__.py` | 5 `contracts.graph_builder` | App-facing seam |
| `harness/app.py` | 13 `contracts.environment_profile`; 14 `contracts.execution_mode`; 15 `contracts.graph_builder`; 16 `contracts.manifest`; 25T, 163L `_shared.harness_host_runtime` | :14 **repoint** to `intergrax.contracts.execution_mode`; rest seam |
| `harness/lab_fastapi.py` | 13-16 `_shared.{harness_host_composition, harness_host_runtime, identity_wiring, plugin_bootstrap}` | App-facing seam |
| `harness/yaml_loader.py` | 13 `contracts.environment_profile`; 14 `contracts.manifest` | App-facing seam |
| `scaffold/application_pyproject.py` | 10 `_shared.application_runtime_graph` | App-facing seam |
| `scaffold/expand_application.py` | 11 `_shared.build_deploy_doc`; 12 `_shared.docker_templates` | App-facing seam |
| `scaffold/new_agent.py` | 533L `_shared.application_runtime_graph` | App-facing seam |
| `scaffold/new_application.py` | 13 `_shared.build_deploy_doc`; 14 `_shared.docker_templates` | App-facing seam |
| `scaffold/package_emit.py` | 10 `_shared.package_wiring`; 14 `contracts.environment_profile`; 15 `contracts.manifest` | App-facing seam |

## 2. Batches

One ticket per batch. `<N>` = number allocated by the orchestrator (078 or later). One pytest command per batch, always `uv run --frozen pytest ... -q --tb=short`. Proofs go under `.tmp/proof/<ticket>/<run>/`. If a gate script must be run on its own, it counts as a separate verification step, never in parallel.

Common read scope: this plan, master plan sections 4, 5 K1 and 6, the batch ticket. `<A>` = `tests/unit/architecture`.

### B0: boundary evidence replay (ticket `T-IGX-<N>-A`, no product code)

- **Read:** the test files below; `RW_PLAN.md` rows for 043-G/H/J and 051-D/F/G.
- **Write:** `docs/project/maintainers/qualification/arch_freeze_program/K1B_BOUNDARY_REPLAY.md` (SHA, command, result per row) and the ticket. The FRZ matrix and KR register are not edited here (orchestrator/K4).
- **Tests:**

```text
uv run --frozen pytest <A>/test_seam_ledger_gate.py <A>/test_closed_world_tier_gate.py <A>/test_wa_kr18_contract_root_no_shared_import.py <A>/test_wa_integrations_shared_leakage.py <A>/test_rw_bnd05_provider_switch_gate.py <A>/test_rw_bnd05_runtime_context_construction.py <A>/test_rw_own05_duplicate_mechanisms.py <A>/test_bnd03_tier0_upward_edges_gate.py <A>/test_bnd03b_product_manifest_registry_gate.py <A>/test_ebh_2d_d_application_contract_surface_recertification.py "<A>/test_nt_ent_iso_red_first_probes.py::test_nt_own_02_application_artifact_ref_has_one_canonical_definition" "<A>/test_nt_ent_iso_red_first_probes.py::test_nt_own_03_one_sanctioned_llm_adapter_composition_owner" tests/unit/runtime/architecture/test_harness_w5_typed_observability_transport_gate.py tests/unit/llm_adapters/test_rw_runtime_capability_flag_parity.py tests/unit/multimedia/test_rw_runtime_no_vendor_sdk_outside_providers.py tests/unit/runtime/architecture/test_faudit_remediation.py::test_intergrax_no_applications_import_gate -q --tb=short
```

- **Acceptance:** every node has a recorded result at one SHA. A failure is recorded and returned to the orchestrator, not fixed in this batch.
- **FRZ evidence:** BND-01..06, CTR-01/02/06, OWN-02/03/05, TYP-01/03 (Q2-D2).
- **Risks:** seam ledger anchors need the `uv` environment (system Python lacks `tiktoken`). `ent_audit_x` OWN-01..03 tests belong to the independent audit and are not replayed here.
- **Depends on:** GO and the integration SHA.

### B1: typing ratchet integrity (ticket `T-IGX-<N>-B`)

- **Read:** `evaluation_contracts.py` (:40-70, :500-560), `measure_frozen_contract_typ.py`, `measure_frozen_contract_typ05.py`, `check_frozen_contract_typ_ratchet.py`, both baselines, the three ratchet tests, `uaep_executor.py:1040-1070` (read only).
- **Design:**
  1. Make `EvalScenarioStepProvider` (:51-54) `runtime_checkable` and type the parameter with it. No `object`, no `getattr`: guard with `isinstance`, require `get_steps` on the class (check across `type(agent).__mro__` first, so an instance-only attribute is still refused), then access `type(agent).get_steps` and `agent.get_steps` directly. Keep `EvalScenarioStepSignatureError`, every refusal case and the call shape used at `uaep_executor.py:1055-1057`.
  2. Regenerate the governance baseline from measurement (expected any 138, object 357, getattr 11, `getattr_string_key` 10). Delete the `scripts/qualification/` copy.
  3. Add per-file Any/object/reflection ceilings (existing `measure_contract_file`) to baseline and checker; a new file has ceiling 0.
  4. Add the `gate` marker to the ratchet tests.
  5. After items 1-4, measure the frozen-surface counts. Propose the TYP-05 target value and its formula in the B1 `DONE:` line; the orchestrator records it as the target. B1 does not write a target itself. DW0-03 A leaves the number open on purpose (orchestrator clarification, 2026-11-26).
- **Write:** `intergrax/contracts/evaluation_contracts.py`; `scripts/maintenance/check_frozen_contract_typ_ratchet.py` (measurers only if needed); `governance/qualification/typ_ratchet_baseline.v1.json`; delete the scripts copy; `<A>/test_rw_typ_ratchet_*.py`; new `<A>/test_rw_typ_ratchet_per_file_move_fails.py`; new `tests/unit/contracts/test_eval_scenario_step_resolution.py`; ticket.
- **Tests:**

```text
uv run --frozen pytest <A>/test_rw_typ_ratchet_baseline_unchanged_passes.py <A>/test_rw_typ_ratchet_new_any_fails.py <A>/test_rw_typ_ratchet_new_object_fails.py <A>/test_rw_typ_ratchet_per_file_move_fails.py tests/unit/contracts/test_eval_scenario_step_resolution.py <A>/test_closed_world_tier_gate.py -q --tb=short
```

- **Acceptance:** no total above the 357/11/10 baseline; no baseline value raised; moving one `object` between files fails; each refusal case has a test (currently none exist); ratchet tests carry `gate`; exactly one baseline file.
- **FRZ:** TYP-01..05, FIND-AF2-22, REG-02/03/09.
- **Risks:** once gated, every lane editing `intergrax/contracts/**` must comply (announce at GO). The 051-G plan (§2 last item) wants the ratchet after the last contracts-editing train ticket; regenerate at the integration SHA of merge. `PLAN_T-IGX-051-G.md` still says `plan_pending`/`PENDING_COMPUTE` (bookkeeping, K4; do not edit signed plan text).
- **Depends on:** B0. E2 is decided (option A).

### B2: Mongo error classifier port, KR-17 (ticket `T-IGX-<N>-C`)

- **Read:** Mongo `client.py`, `opens.py`, `tests/unit/integrations/providers/document_store/test_mongodb.py`, `test_document_store_vendor_category_cutover.py:178-203`.
- **Design:** follow the existing `is_duplicate_key_error` port. `MongoCollectionClient.__init__` takes `is_retryable_batch_error: Callable[[BaseException], bool] | None`, default returns `False`. Move the classifier (labels `TransientTransactionError` / `UnknownTransactionCommitResult`, codes 112/251, otherwise any `PyMongoError`) to `opens.py` and inject it there (only production constructor, ~:94). `client.py` must not import `opens` (cycle).
- **Write:** `mongodb/client.py`, `mongodb/opens.py`, `test_mongodb.py` (constructors :656/:671; classifier cases: both labels, both codes, non-PyMongo error, missing pymongo; injected port maps to `PartitionAtomicBatchConflictError`), ticket.
- **Tests:**

```text
uv run --frozen pytest tests/unit/runtime/integrations/test_document_store_vendor_category_cutover.py tests/unit/integrations/providers/document_store/test_mongodb.py <A>/test_closed_world_tier_gate.py -q --tb=short
```

- **Acceptance:** only `*.opens` imports pymongo (the KR-17 node, NT-KR-17-01, is green); classification unchanged; no new `Any` in `client.py`.
- **FRZ:** BND-04, CTR-02.
- **Risks:** the default `False` changes behaviour for a direct constructor that relied on the built-in classifier; none exists in production.
- **Depends on:** B3 (order in section 3). B2 runs before K1-D's Mongo work; the orchestrator holds K1-D's Mongo rows until B2 merges. The cutover node can be marked closed in the KR register only by its owner (K0.3/K4).

### B3: boundary gate closure, FIND-AF2-01/02 (ticket `T-IGX-<N>-D`)

- **Read:** `check_intergrax_no_applications_imports.py`, `test_faudit_remediation.py:1-60`, `seam_ledger_lib.py`, `seam_ledger.yaml:86-121`.
- **Design:** add `@pytest.mark.gate` to `test_intergrax_no_applications_import_gate` only. Extend the script with AST detection of literal `importlib.import_module("...applications...")` strings, keeping the current text rule. Add a planted-violation negative test so the gate is proven to fail.
- **Write:** the script; `test_faudit_remediation.py` (that marker only); new `<A>/test_k1b_lower_layer_application_import_negative.py`; ticket.
- **Tests:**

```text
uv run --frozen pytest tests/unit/runtime/architecture/test_faudit_remediation.py::test_intergrax_no_applications_import_gate <A>/test_k1b_lower_layer_application_import_negative.py <A>/test_seam_ledger_gate.py <A>/test_wa_kr18_contract_root_no_shared_import.py <A>/test_closed_world_tier_gate.py -q --tb=short
```

- **Acceptance:** planted static and importlib violations fail; the clean tree passes; both are selected by `-m "gate and not no_ci"`.
- **FRZ:** BND-02/03, REG-01..04.
- **Depends on:** B0. No decision needed.

### B4: non-composition gates, FIND-AF2-13 (ticket `T-IGX-<N>-E`, E3 = K1-B test-only gate)

- **Read:** `manifests/composition_manifest.draft.json` and its README, `check_not_composed_reachability.py`, MEP-AF2 :292 and :826.
- **Entries (11):** EX-L-04 `integrations/providers/vector_store`; EX-L-10 `runtime/long_running/scheduler.py`; EX-L-14 `rag/graph/providers/cypher_rag_graph_store.py` (already fail-closed); EX-D1-03 `agent_distribution` (operator procedure); EX-D1-05 `runtime/registry/agent_registry.py` (evidence: retired-agent routing test); EX-D1-06 `skills/host_lifecycle.py`; EX-D2-03 `applications/_shared/memory_wiring.py` (tenant part F-D2-11 stays with the tenant ticket); EX-D3-02 `applications/_shared/llm_resolver.py`; EX-D5-02 `eval`; EX-D7-02 `background_tasks/wiring.py` (missing at baseline, DP-32); EX-D8-02 `runtime/nexus/artifacts` (read only). Paths are under `intergrax/`.
- **Design:** a data-driven, `gate`-marked test with one explicit predicate per entry (forbidden composition root, required fail-closed call, or named behaviour test). A generic import-graph reachability rule is wrong for whole packages such as `eval` and `agent_distribution`. Inventory and marks live outside `intergrax/` (MEP :826). An entry that turns out composed is reported, not silently re-marked.
- **Write (tests only):** new `<A>/test_k1b_not_composed_inventory_gate.py`; new `<A>/not_composed_inventory.v1.json`; ticket. No product or `scripts/` change.
- **Tests:**

```text
uv run --frozen pytest <A>/test_k1b_not_composed_inventory_gate.py <A>/test_rw_gates_not_composed_raises.py <A>/test_closed_world_tier_gate.py -q --tb=short
```

- **Acceptance:** 11 of 11 entries have a predicate; each predicate class has a planted-violation case; an unknown or missing path fails.
- **FRZ:** REG-03/09; the dormant-contract part of CTR/REG acceptance. Final manifests stay in W5 (T-IGX-052-B).
- **Depends on:** coordination with K1-C (051-F, EX-D2-03).

### B5: LAYER-OPEN-1 outcome (ticket `T-IGX-<N>-F`, E1 = option C)

- **Decided outcome:** `cli`, `harness`, `scaffold`, `debug` are app-facing composition with a frozen per-file allowlist (it can only shrink). `agent_distribution` persistence is a lower layer and gets inverted.
- **Write:** new descriptor module under `intergrax/contracts/`; `applications/_shared/registry_projection_descriptor.py` (re-export, same class identity); `agent_distribution/sqlite_stores.py:86,:1123`; `harness/app.py:14`; `seam_ledger.yaml` (+ `seam_ledger_lib.py` only if the schema cannot express per-file allows); a negative test; ticket.
- **Tests:**

```text
uv run --frozen pytest <A>/test_seam_ledger_gate.py <A>/test_closed_world_tier_gate.py <A>/test_bnd03_tier0_upward_edges_gate.py tests/unit/applications/test_registry_projection_descriptor_contract.py tests/unit/applications/test_registry_projection_descriptor_corruption.py <A>/test_rw_typ_ratchet_baseline_unchanged_passes.py -q --tb=short
```

- **Acceptance:** `agent_distribution` has no import of `_shared.registry_projection_descriptor`; persisted schema id and serialisation unchanged; a new unlisted Tier-0 edge fails; the moved contract adds zero Any/object (B1 ceiling).
- **FRZ:** BND-02/03, OWN-02, REG-01..03.
- **Depends on:** B1, B3.

## 3. Write-set overlaps and sequencing

| Lane | Overlap | Rule |
|---|---|---|
| K1-A (`intergrax/runtime/nexus/**`) | **No K1-B write.** Read-only links: `uaep_executor.py:1055-1057` (B1 keeps the call shape), `runtime/nexus/artifacts` (B4), Q2-D2 lines (B0). | No ordering needed. If K1-A changes the `uaep_executor` call, re-run B1's resolution test after integration. |
| K1-C (tenant, 051) | B4 vs 051-F gates and EX-D2-03; B1 vs any 051 edit of `intergrax/contracts/**`; B5 only if K1-C edits `sqlite_stores.py` or the seam ledger. | B1 baseline is regenerated after K1-C contract edits are integrated, or K1-C complies with it. B4 goes after K1-C gate work. |
| K1-D (Mongo: KR-07, KR-16) | Same `document_store/mongodb` package and `test_mongodb.py`. | B2 merges before K1-D's Mongo work, or the orchestrator moves B2 into K1-D. Never two writers. |
| K1-F | `test_faudit_remediation.py` or architecture gates only if K1-F lists them. | Orchestrator checks the write set before GO. |

Order, accepted by the orchestrator: **B0 → B1 → B3 → B2** (before K1-D's Mongo work) **→ B5 → B4** (after K1-C gate work). No batch waits for a decision; all wait for `GO K1-B`. Under D-4 K1-B is one writer and runs its batches serially.

## 4. Decisions (Operator, 2026-11-26)

Operator answer "Accept recommendations", relayed by the orchestrator and recorded in `.tmp/session/arch-freeze/close/OP-A_RECORD.md` (options in `DECISIONS_W0.md`, same folder).

| Id | Record | Question | Decided |
|---|---|---|---|
| E1 | DW0-02 | LAYER-OPEN-1 / FRZ-BND-03: layer of `cli`, `harness`, `scaffold`, `debug`, `agent_distribution` | **C**: app-facing frozen allowlist, plus invert `agent_distribution` persistence (B5) |
| E2 | DW0-03 | TYP-05 target and authoritative baseline | **A**: fix code back to 357/11/10, single `governance/` baseline, target set from the post-B1 measurement (B1) |
| E3 | DW0-04 | Owner and form of the FIND-AF2-13 gates | **A**: K1-B test-only gate (B4) |

Still open: ticket numbers (due with GO) and whether B1, B2 and B5 must merge before the IIAC re-bind (section 5).

## 5. Risks across batches

- **IIAC activation (ACT-N11):** any change under `intergrax/`, `agents/`, `applications/` after `ae467c8c` breaks the recorded IIAC activation. B1, B2 and B5 touch `intergrax/`. The orchestrator must confirm these merge before the planned re-bind/pin.
- Any product merge also moves pinned replay baselines (EBH-7); batch merges accordingly.
- FRZ rows (all 33 BND/OWN/CTR/TYP/REG rows read OPEN in the acceptance matrix) are only given evidence here. Closing them needs independent audit.
- BND-04/05/06, CTR-01/02/06, OWN-02/03/05, REG-09 and TYP-01/03/05 have merged remediation code; B0 provides the replay. TYP-02/04/06 and the remaining rows get no new coverage claim from K1-B beyond what a batch lists.

## 6. Ticket drafts

Each uses `governance/tickets/T-IGX-<N>-<L>.md` with Scope, Plan digest, Test contract, Out of scope, Approval, Lifecycle; the plan goes in `governance/tickets/plans/PLAN_T-IGX-<N>-<L>.md`. The implementer does not write the approval line. Commits on product paths carry the `Ref:` trailer.

| L | Title | Scope | Out of scope |
|---|---|---|---|
| A | K1-B boundary evidence replay | B0 | product code, matrix and KR register |
| B | Restore and enforce the frozen-contract typing ratchet | B1 | other contracts debt, `runtime/nexus/**` |
| C | Move Mongo retry classification behind a client port | B2 | KR-07/KR-16, other providers |
| D | Enforce the lower-layer application-import gate in CI | B3 | layer classification, allowlist changes |
| E | Gate NOT_COMPOSED contracts | B4 | composing any entry, final manifests |
| F | Apply layer decision E1 option C | B5 | inverting `cli`, `harness`, `scaffold`, `debug` imports (except the `harness/app.py:14` repoint) |

## Verification

1. Per batch: its single pytest command, green, with the log under `.tmp/proof/`.
2. Gate selection: new gate tests carry `unit` and `gate`, so CI (`pytest tests/unit -m "gate and not no_ci"`, `unit-tests.yml:292`) runs them.
3. Negative proof: B1, B3, B4 and B5 each show a planted violation failing.
4. Before handover: `uv run python -m scripts.governance.igx_gov ticket` (separate step); `git symbolic-ref HEAD` succeeds. Push, PR and merge stay human.

## Critical files

- `intergrax/contracts/evaluation_contracts.py`
- `scripts/maintenance/check_frozen_contract_typ_ratchet.py`, `governance/qualification/typ_ratchet_baseline.v1.json`
- `intergrax/integrations/providers/document_store/mongodb/{client,opens}.py`
- `scripts/maintenance/check_intergrax_no_applications_imports.py`, `governance/architecture/seam_ledger.yaml`
- `intergrax/agent_distribution/sqlite_stores.py` (B5)
