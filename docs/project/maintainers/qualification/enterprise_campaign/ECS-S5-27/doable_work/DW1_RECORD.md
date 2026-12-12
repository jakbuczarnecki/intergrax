# ECS-S5-27-DW1: doable work in Campaign B blockers (tests and code part)

Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md`, section 1.8 (an exact blocker may remain only when no work a repository agent can do is left). Feeds ECS-S5-27 (PR 1679, dossier `CAMPAIGN_B_CLOSURE_RECORD.md` section 3, read with `git show`, not merged).

Base: `origin/development` at `6e0837090`. Product code changed: none. Tests added or corrected: listed per finding. This record decides nothing reserved (no posture, qualification status, accepted limitation or owner naming).

Logs (sanitised, repo-relative paths) sit beside this file as `DW1_*.log`; the row table of A4-015 is `DW1_a4_015_class_r_rows.jsonl`.

## Summary

| Finding | Result | What remains | Who decides |
|---|---|---|---|
| A2-047 (WB04) blocker 1 | Stale assertion corrected, seeded violation fails; the 15 tests pass at HEAD, product is right | Blocker 2 (FRZ-CTL-01 wording in ARCH-FREEZE records) is not in this task's write set | ARCH-FREEZE owner |
| A4-020 (WB05) | Seeded negative control written and green | Whether the closed list of 59 modules is acceptable (ratification) | Integrations owner EBH-2F / ARCH-FREEZE |
| A4-015 (WB01) | Production-mode NexusLoop probe written and green; 14 R rows judged against existing contracts: 4 PARTIAL, 10 not settled | Per row: propagate the posture or accept a documented non-strict path | Execution Engine owner (12 rows), Governance owner (rows 8, 46) |
| A4-039 (WB12) | Exhaustive caller analysis plus a guard test: the two names are not confused at any caller | Only the owner decision whether the duplicate names stay (a rename is reserved) | Execution-evidence owner with PROD-Q owner |
| A2-031 (WB12) | Global NPSC-4.2 allowlist test at HEAD: 27 passed, 0 failed; the recorded 26 passed / 1 failed no longer holds | Roadmap lines still say "allowlist FAIL retained"; roadmap edit is outside this write set | DUP-X owner (annotate or leave) |
| A7-009 and A7-031 (WB02) | Proof tests named and run at HEAD: 57 passed, 4 skipped, 1 failed (env: duckdb missing); the failed test passes with the declared extra | A7-009: no end-to-end proof exists for the five UNKNOWN-role credential DTO fields; the disposition stays structural | Tenant platform owner / EBH-7 owner (Operator disposition if kept N/A) |
| A5-010 (WB12) | Three names compared; judged distinct, not duplicates | The Operator-mode semantic matrix run (`ENT_AUDIT_X_SEMANTIC=1`) and the owner's confirmation | DUP-X owner; Operator starts the matrix |

## Runs (HEAD = base plus this change, one run per target, no xdist)

| Run | Command (targets) | Result | Log |
|---|---|---|---|
| X1 | the four `tests/unit/runtime/security` files holding the 15 historic failures | 46 passed, exit 0 | `DW1_a2_047_x1_four_security_files.log` |
| seeded A2-047 | `test_ctrl_x_r2_security_baseline.py` with one node id renamed | 1 failed, 2 passed (exit 1), file restored | `DW1_a2_047_seeded_violation.log` |
| NPSC | `tests/unit/runtime/architecture/test_npsc4_2_residual_compatibility_gate.py` | 27 passed, exit 0 | `DW1_a2_031_npsc_4_2_gate.log` |
| WB02 | `test_ebh_7_w6_tenant_e2e_behavioral_gates.py`, `tenant_platform_e2e/test_ebh7_platform_tenant_boundary_proofs.py`, `test_ebh_7_semantic_proof_binding_gates.py`, `tenant_x/test_tenant_x_r2_fast.py` | 57 passed, 4 skipped, 1 failed (exit 1) | `DW1_a7_009_031_targeted_run.log` |
| WB02 re-run | the single failed test with `uv run --extra integrations-duckdb` | 1 passed | `DW1_a7_031_e2e14_with_duckdb_extra.log` |
| New and changed | the three new files, the corrected ctrl_x file and the existing BND-05 gate | 24 passed, exit 0 | `DW1_new_tests_final_run.log` |

No Operator-mode run, no whole `tests/qualification/ebh_7` directory, no Docker, no new vendor (`duckdb` is a declared extra of `pyproject.toml`).

## A2-047 (WB04) blocker 1: stale assertion

Area record: ECS-S5-18 `COR_DRV_CLS_RECORD.md` exact blocker 1 and the independent verdict (probe X1: four files, 46 passed, 15 node ids present).

True current contract: the 15 node ids of `CTRL_X_SECURITY_FAILURE_MATRIX` are a historic A/B/C record of failures; today the four files run green (X1 reproduced at this HEAD: 46 passed). The product is right and the assertion alone was stale: it described a failure state as if it were current and nothing tied the 15 ids to real tests, so the debt could have vanished unseen.

Change (`tests/qualification/control_planes/ctrl_x/test_ctrl_x_r2_security_baseline.py`), nothing weakened:
- the three historic assertions (15 rows, A/B/C all `FAIL`, classification `PRE-EXISTING TEST DEBT`) are kept, now documented as historic, plus a uniqueness check of the 15 ids;
- new `test_r2_sec_baseline_historic_node_ids_still_resolve_to_tests`: every node id must resolve (AST) to an existing test function in its file; `CTRL_X_SECURITY_CURRENT_STATUS` records `PASS`;
- new `test_r2_sec_baseline_resolution_negative_control`: a renamed function and a renamed file are both reported.

Seeded violation: renaming one node id in the matrix made `..._still_resolve_to_tests` fail (`DW1_a2_047_seeded_violation.log`); the file was restored. Execution of the 15 tests is not repeated inside the test (about 85 s); X1 is the execution evidence.

Left: blocker 2 (FRZ-CTL-01 wording in `CTRL_X_ENTERPRISE_CONTROL_PLANE_RECERTIFICATION.md`, the acceptance checklist, matrix and trace) is documentation owned by ARCH-FREEZE and outside this write set. Decision: ARCH-FREEZE owner. The new fact to cite: 46 passed at `6e0837090`-based HEAD.

## A4-020 (WB05): seeded negative control

Area record: ECS-S5-19 `COR_DRV_CLS_RECORD.md` COR-b and COR-d ("no seeded negative control"; blocker accepts an owner decision OR a seeded negative control).

New `tests/unit/architecture/test_rw_bnd05_provider_switch_gate_negative_control.py` loads the gate module, re-points its scanner (`_REPO_ROOT`, `_SCAN_ROOTS`) at a throw-away tree and proves:
1. two seeded modules outside the closed list that import `intergrax.integrations.providers*` and `intergrax.integrations._shared*` are reported and the gate's own assertion form fails on them;
2. a closed-list module, a clean module, a docker `runtime-context` mirror and a `/tests/` module are not reported as outside;
3. the documented blind spots (relative imports, `importlib.import_module`, plain string/enum switching) stay invisible, so a claim of wider coverage must change this test on purpose.

Left: the owner decision whether the ratified closed list (59 modules) is acceptable and whether the missing driver check (`IntegrationProfile`) is wanted. The blocker's alternative (seeded control) is now met; whether to close on it is the area owner's call: Integrations owner EBH-2F / ARCH-FREEZE.

## A4-015 (WB01): production-mode NexusLoop probe and the 14 class-R rows

Area record: ECS-S5-15 `COR_DRV_CLS_RECORD.md` section 1.3 (46 hits, 14 class R), independent verdict A4-015 CONFIRMED_SCOPED.

New `tests/unit/runtime/nexus/test_dw1_a4_015_production_mode_posture_probe.py` (6 tests, green). It builds a `production_mode=True` NexusLoop over a recording registry holding one lifecycle-`development` agent and OBSERVES the posture each composed part passes. It is a characterization, not a verdict: the `OBSERVED_*` constants pin today's behaviour, so a change that propagates the posture must flip them in the same change. Product posture is unchanged.

Observed at this HEAD:
- control: the loop's router applies production routing and refuses the development agent (`is_routable` only with `True`);
- planner, classifier and retry engine of the same loop call `find_by_capability` with `production_mode=False`; the planner and the retry engine select the agent that the loop's own router refuses (rows 33, 34, 37, 38, 41, 42);
- `build_nexus_plan_from_llm` calls `list_routable_agent_ids(production_mode=False)` (rows 24, 25);
- `UAEPExecutor.execute` of the loop builds a kernel session with `production_mode=False` (rows 16, 19);
- a STRICT profile with memory enabled opens task memory at the ambient environment path (row 46); the default call shape of the runtime-event resolver reads the ambient environment, while `production_mode=True` refuses it (row 8).

Rows 20 and 21 (hard-coded `False` in context assembly) are not exercised; they are pinned by the TRACE-X P4 registry.

Per row, does the code settle it by an existing contract (`DW1_a4_015_class_r_rows.jsonl`): settled fully: none. PARTIAL (4): rows 8, 46 (the NexusLoop persistence opener is settled by FC-1 NT-FC1-16/17 and `docs/project/architecture/MEMORY.md`; host wiring is not covered), rows 20, 21 (the TRACE-X P4 registry labels the site non-strict and enforces parity by `test_txp4r5_q04`, which pins that the site is known, not that it is acceptable in a production loop). Not settled (10): rows 16, 19, 24, 25, 33, 34, 37, 38, 41, 42; `NEXUS_EXECUTION_FLOW.md` section 1.4 states the explicit posture only for `AgentRouter` and `NexusLoop`, and says nothing on the kernel session, the planner path or the registry defaults.

Product defect: none claimed. The probe shows a consequence worth the owner's attention (planner and retry choose an agent the router then refuses), which is a candidate defect; no red test is committed. Described red test if the owner decides "propagate": the same probe with `OBSERVED_*` set to `True` fails today.

Left: per row, "propagate the posture" (a product correction, then flip the constants) or "accept as documented non-strict path" (add contract text). Decision: Execution Engine owner for rows 16, 19, 20, 21, 24, 25, 33, 34, 37, 38, 41, 42; Governance owner for rows 8, 46.

## A4-039 (WB12): ProofReceipt names

Area record: ECS-S5-26 `COR_DRV_CLS_RECORD.md` (name collision, defect withdrawn) and independent verdict.

Method: AST scan of every Python file under `intergrax/`, `agents/`, `applications/`, `tests/`, `testing_support/`, `scripts/` that mentions the names (`DW1_a4_039_*.log`).
- Definitions: exactly four: `ProofReceipt` in `intergrax/contracts/execution_evidence/receipt.py` and `intergrax/proofs/receipts/contracts.py`; `ProofReceiptStore` in `intergrax/proofs/receipts/store.py` (class) and `applications/governed_contractor_application/host/stores.py` (a `Protocol`).
- Importers: evidence `ProofReceipt` 7 (3 product, 4 tests); proofs `ProofReceipt` 13 (7 product or scripts, 6 more incl. tests); proofs `ProofReceiptStore` 5; host `ProofReceiptStore` 3 (all inside `governed_contractor_application`). The package re-exports (`execution_evidence/__init__.py`, `proofs/receipts/__init__.py`) have no consumer importing through the package root.
- Mixing: no file imports `ProofReceipt` from both homes; the five files that import a store and a receipt together are all in the proofs family; the host store types receipts through `ExecutionEvidenceProofReceipt` (alias of the evidence model, `receipt.py:79`), never the bare name. One attribute-style use (`proof.ProofReceipt` in `test_lkw_file_watcher_e2e_proof.py`) resolves to the proofs family through a loaded proof script.
- Result: the names are confused nowhere at caller level. A4-039 stays a name collision, not a defect.

New `tests/unit/architecture/test_dw1_a4_039_proof_receipt_name_separation.py` (4 tests, green) pins the four definitions, the distinct schemas (`execution_evidence.proof_receipt.v1` vs `intergrax.proof_receipt.v1`, no shared schema field), the no-mixing rule over the tree and a seeded negative control.

Left: only the owner decision whether the duplicate names stay; a rename is a reserved design decision and not needed while the guard holds. Decision: execution-evidence owner with the PROD-Q owner (Operator only if names change).

## A2-031 (WB12): global NPSC-4.2 allowlist test

The test named by the exclusion record is `test_npsc42_orchestration_backend_access_confined_to_allowlist` in `tests/unit/runtime/architecture/test_npsc4_2_residual_compatibility_gate.py`. At this HEAD the whole file: 27 passed, exit 0; the single test: 1 passed. `DUP_X_NPSC_4_2_DUPX_EXCLUSION_RECORD.md` recorded 26 passed, 1 failed ("expected FAIL until backlog closed").

Comparison with the roadmap: `docs/project/maintainers/plans/PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md` still says "global NPSC allowlist FAIL retained" (DUP-X and ROADMAP-REPLAY-X rows, status lines, evidence table; at this HEAD lines 573, 574, 649, 708, 2238, 2239 contain the NPSC statement; the record's lines 542, 618, 679 have moved). The statements are dated 2026-10-29 and 2026-10-30 acceptance-time records. The gate is now green, so the "FAIL retained" statement is no longer the current gate state; it remains true as the acceptance-time fact. The test file was last changed by `b7b6dce70` (AFS-W3G-09, 2026-12-11); this record does not claim that commit is the cause of the change from FAIL to PASS (no bisect run).

No failure, so no cause to name. Left: leave or annotate the roadmap lines (outside this write set). Decision: DUP-X owner. The independent verdict's point stands: the earlier green NPSC group (16 passed) did not show NPSC-4.2 passes; this run does.

## A7-009 and A7-031 (WB02): proof tests

A7-031 (the four skips in `test_ebh_7_w6_tenant_e2e_behavioral_gates.py::test_ebh7_w6_tenant_e2e_executes_registered_proof`), confirmed by ids with `-v -rs`:

| Scenario | Skipped in | Routed proof test | Result at HEAD |
|---|---|---|---|
| EBH7-TEN-E2E-04 | async/governed proofs | `tests/qualification/ebh_7/tenant_platform_e2e/test_ebh7_platform_tenant_boundary_proofs.py::test_ebh7_ten_e2e_04_exec_tool_tenant_boundary_tool_runtime` (and `..._04_exec_tool_tenant_boundary`) | passed |
| EBH7-TEN-E2E-07 | needs tmp_path | `test_ebh_7_w6_tenant_e2e_behavioral_gates.py::test_ebh7_w6_tenant_e2e_scenario_07_durable_cross_tenant` (proof `tenant_x/test_tenant_x_r3_fast.py::test_tx_r3_q07_...`) | passed |
| EBH7-TEN-E2E-11 | async/governed proofs | `tenant_platform_e2e/test_ebh7_platform_tenant_boundary_proofs.py::test_ebh7_ten_e2e_11_trace_attribution_cross_tenant_rejected` | passed |
| EBH7-TEN-E2E-14 | needs tmp_path | `tenant_platform_e2e/test_ebh7_platform_tenant_boundary_proofs.py::test_ebh7_ten_e2e_14_backend_switch_preserves_tenant` | failed in the default environment (`duckdb` missing, `RuntimeError: ... mandatory dependency 'duckdb' missing`); passed with `uv run --extra integrations-duckdb` |

The failure is environmental and unreachable from this diff (the default sync omits the `integrations-duckdb` extra); it is reported, not repaired. All four routed proofs are therefore re-executed and pass at HEAD, which is the "routed-proof replay" the A7-031 blocker names (scoped to these targeted files, not the Operator-mode EBH-7 run).

A7-009 (GAP-TEN-UNK-05, five `intergrax/integrations/contracts/credential.py` DTO `tenant_id` fields with role UNKNOWN, disposition `N/A_WITH_EVIDENCE`): the structural proof is `tests/qualification/ebh_7/_tenant_unknown_role_dispositions.py` (`assert_ebh7_gap_ten_unk_05_structural` and `..._not_e2e_substitute`), gate `test_ebh_7_semantic_proof_binding_gates.py::test_ebh7_semantic_exact_blocker_counts_registered`; neighbouring credential-scope proof EBH7-TEN-E2E-16 (`tenant_x/test_tenant_x_r2_fast.py::test_tx_r2_q06_adversarial_missing_tenant_credential_scope`). Same run: those passed. No end-to-end test exists that exercises the five DTO fields themselves; the register states STRUCTURAL N/A on purpose and scenario 16 is a missing-scope rejection, not a propagation proof of those fields. I did not write one: whether those declarative DTO fields need an end-to-end proof or a disposition is the owner's judgement, and a green scenario 16 must not be presented as that proof.

Left: A7-009 stays a decision (Tenant platform owner: an end-to-end proof of the five fields is wanted, or an Operator disposition keeps N/A). A7-031's replay part is done by the table above; closing it on that evidence, or still requiring the Operator-mode EBH-7 replay, is the EBH-7 owner's call.

## A5-010 (WB12): GraphEdge, GraphNode, PromotionStage

Comparison from AST (`DW1_a5_010_definitions_and_importers.log`); no file imports any of the three names from two homes.

| Name | Definition A | Definition B | Fields and role | Callers | Judgement |
|---|---|---|---|---|---|
| `GraphEdge` | `intergrax/contracts/application_graph_topology.py:20`, pydantic, `source_agent_id`, `target_agent_id`, `kind: GraphEdgeKind` (agent orchestration topology) | `intergrax/rag/graph/contracts/graph_store.py:28`, dataclass, `source_id`, `target_id`, `relation`, `weight`, `metadata` (RAG knowledge graph) | no shared field names or types; different domains | A: one importer (`applications/contracts/graph_spec.py`, then its consumers); B: 14 RAG modules and tests; a third `GraphEdge` is in `testing_support/change_safety/discovery/extractors.py:85` (test support, 9 importers) | distinct, not a duplicate |
| `GraphNode` | topology: `agent_id`, `contract_id` | RAG: `id`, `label`, `node_type`, `metadata` | disjoint | disjoint importer sets (1 / 18 / 3) | distinct, not a duplicate |
| `PromotionStage` | `intergrax/runtime/architecture/agent_promotion.py:21`, `str, Enum`: dev, staging, production (agent promotion evaluation gate) | `intergrax/runtime/adaptive/agent_design_search/promotion_contracts.py:44`, `StrEnum`: shadow, canary, production (design-search rollout, mapped to `AgentCandidateStatus` in `promotion_bridge.py`) | only the value `production` is shared; the ladders differ | A: 9 importers (gates, qualification); B: 7 importers (adaptive loop); no module imports both | distinct lifecycles; the shared name is a naming hazard, not a duplicate mechanism |

Reasoned judgement: none of the three is a duplicate mechanism. They are same-name types in unrelated domains with disjoint fields and importer sets. The only residual risk is the name (an import from the wrong home would be a silent type mix), which the closed importer sets show does not occur today. No test was added for A5-010 (not requested; a name-collision guard would be a design choice).

Left: the DUP-X owner's confirmation of the judgement and the Operator-mode semantic matrix run (`ENT_AUDIT_X_SEMANTIC=1`), which this task did not run. A rename or merge would be a design decision for the owners.

## Product defects and reserved items

- No product code was changed. No product defect is confirmed. Candidate for the owner (A4-015): planner and retry selection of an agent that the loop's router refuses in production mode; red test described above, not committed.
- Not decided here: any security posture, qualification status, accepted limitation or owner naming.
- Environment note: `duckdb` is absent in the default `uv` sync; E2E-14 needs the declared `integrations-duckdb` extra.

## Correction 2026-12-12 (ECS-S5-27-R1)

The sentence "Logs (sanitised, repo-relative paths)" was not true of three logs: `DW1_a2_047_x1_four_security_files.log` (lines 3-4), `DW1_a7_009_031_targeted_run.log` (lines 4 and 77) and `DW1_new_tests_final_run.log` (line 4) held a local worktree path and the local user home directory. The three lines of path text were replaced by `<worktree>` and `<user-home>`; no other byte of the logs changed. No secret or credential was found in any DW1 log. The logs carry no revision of their own; the revision of the DW1 runs is the base stated above (`6e0837090`). `DW1_INDEPENDENT_VERDICT.md` quotes the old paths in its finding 1; it is a verdict and was not edited. The builder `build_campaign_b_closure.py` now fails when any `.log` or `.jsonl` file under `doable_work/` contains a local drive path or user home, so the condition cannot return unnoticed.
