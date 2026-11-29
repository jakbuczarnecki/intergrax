# T-IGX-043-B — EQO-A remediation code wave, batch FC-2: production wiring fail-closed (capacity, queue worker, memory org/session stores)

## Scope

Product-path ticket for master-plan node `PT-FC2` of the integrated remediation wave (DP-11). It makes three production-wiring selectors fail closed in PRODUCT/STRICT postures (OD-REM-03, C3, DP-24, DP-25) for the Campaign A findings EQOA-A4-035 (in-memory Kubernetes scaler and intent-only Celery adapter in capacity wiring), EQOA-A4-036 with WP2-OBS-01 (Kafka/RabbitMQ rewritten to a memory-broker eager Celery worker), EQOA-A4-030 with WP2-OBS-04 (in-memory organization and session stores on the Mongo and no-backend branches, admission checking only the user profile store), and the known-red row KR-19 (import cycle `observability_otlp -> export_boundary`, RW-PLAN Q-RW-10: measured at step 0 and recorded NOT_REPRODUCED, no code change). Baseline of the findings: `258bbf6abb6fdbb92ef0185d058527fbb1e47f04` (PR #589); the code was re-read at `origin/development` `7960ae7f6c82da60ca9acdc0ceebf63810002a42` and every product file of the original write set is unchanged since the baseline; the amendment of 2026-11-17 re-checked the write set at `origin/arch-freeze/rw-train` `05699b633cdb1318c215f6529e449420efc1382c` (contains `PT-WA`; plan section 2a); amendment 3 re-checked the facts it cites at `origin/arch-freeze/rw-train` `33a91bfddbd44178bc062b5d873de54f170986f9` (plan notation `H4`). Design decisions applied: DP-24 (hybrid fail-closed, union of PRODUCT and STRICT), DP-25 (guide defaults are LAB-scoped), DP-29 (capacity without a cluster is reported unqualified and mutations are refused; the architecture part of FRZ-PRD-11 is to be handled separately under DP-34), DP-30 (unsupported queue-broker and durable-org-store combinations raise; the missing features are separate planned work recorded as exceptions in the freeze documents, which is an explicit Operator yes).

OPEN RESIDUALS (amendments 2 and 3): leg (a) of EQOA-A4-032, an enabled OTLP exporter with an empty endpoint, is NOT part of this ticket and is NOT closed by it (amendment 2). A PRODUCT or STRICT composition with an OTLP exporter kind and an empty endpoint still builds a silent no-op sink; the OTLP guard, the two gate-environment helper files of amendment 1 (`package_wiring.py`, `strict_product_manifest_ci_gates.py`), `runtime_event_delivery_wiring.py` and every test that existed only for the OTLP guard are removed from the write set. Leg (b) of EQOA-A4-032 with WP2-OBS-02, the sandbox composition guard, is NOT part of this ticket and is NOT closed by it (amendment 3): the implementer's measurement of the amendment-2 state shows that the guard turns `scripts/gates/check_application_production_gates.py` red for `research` and `local_workspace` and turns two Tier-3 tests red (plan section 2d); a PRODUCT or STRICT composition with side-effect tools and no explicit sandbox root still builds a `SandboxSessionManager` over the relative default root, and `product_requires_sandbox` still has no composition caller. The Operator's decision Q5 = A (PRODUCT/STRICT with side-effect tools requires an explicit sandbox root; union posture) is not implemented by this ticket, as the decision Q4 = A is not implemented for leg (a). `sandbox_wiring.py`, the sandbox tests and every sandbox statement are removed. A separate fixer ticket for each leg, with its own measurement, fixture plan and gate plan, is proposed (plan sections 4.4 and 4.5, risks R-16 and R-17) and is not written here. Write set (amendment 3): 7 firm product files under `intergrax/` (6 modified, 1 new) that are ACT-N11 sensitive and no conditional product file (`production_adapters.py`, `production_capacity_wiring.py`, `production_queue_resolver.py`, `queue_worker_wiring.py`, `memory_provider_admission.py`, `memory_wiring.py` and the new `wiring_posture.py`), 5 new test files (24 test functions: 16 negative, 3 positive controls, 1 source-scan gate and 4 posture cases) and one shared fixture module `tests/fixtures/memory_durable_session_storage.py`, edits to 4 existing firm tests (2 capacity tests, `tests/unit/applications/test_mem_audit5a_production_provider_admission.py` and `tests/unit/applications/test_mem_audit5a_r2_provider_identity_binding.py`, the last two with a durable session-plugin fixture and unchanged assertions) plus 26 conditional existing test files (named one by one in plan section 5) that only add explicit typed opt-ins or the shared fixture, 4 documentation files, and the ticket and plan files; a mechanical lint and format commit with no behaviour change comes first (plan step 0b) and covers only files that remain in the write set. `observability_otlp.py`, `export_boundary.py` and the KR-19 test file are dropped because KR-19 is NOT_REPRODUCED. Counts: product paths firm 7 and conditional 0; firm paths in total 21; conditional paths in total 26. Open design question (plan section 4.3, Q-B2-02): `test_strict_lab_not_product_still_allows_reference` pins decision Q1 = A and contradicts the union session-storage guard; by default the test changes and the Q1 = A exception stays only if the Operator re-confirms it. The exact paths, the forbidden paths, the per-file design, the named tests, the 43 verified regression node IDs and the 4 named nodes (written out), the audit design, risks, rollback and effort are in the plan. Leg (c) of A4-032 (guardrail) and WP2-OBS-03 (stub vision) belong to `PT-FC3`. The new file `wiring_posture.py` is owned by this ticket (it merges first; FC-1 and FC-3 import it); `wiring_fails_closed` is fully typed (parameter and return annotated, no `Any`, no `object`) and a test checks that (plan section 4.6); its classification for EBH-7/B6-F10 is in plan section 4.6. Only `check_production_capacity_adapters.py` is edited by the separate ticket `T-IGX-043-E` (gate-meaning change, node `PT-FC2-E`); the sandbox script `check_sandbox_policy_wiring.py` is edited by no ticket of this wave, because part 2 of `T-IGX-043-E` is withdrawn from it and held; this ticket edits neither. The capacity script is red at the current head independently of this ticket (by reading, unexecuted). The sandbox script is not made red by this ticket after amendment 3 (by reading); part 2 of `T-IGX-043-E` was written against the sandbox guard that this ticket no longer carries and has nothing to repair here (plan sections 4.5 and 5, risk R-8). The closure statements for A4-036 and A4-030 name two accepted residuals (a PRODUCT-profile host in BALANCED mode with `include_queue_worker=True`; the PRODUCT-only user-store admission) whose exception owner is the Operator, and the A4-030 statement also names the lab host in its PROD preset, which the union guards refuse by reading and whose probe was not run (plan section 10). Because the FC-2, FC-3 and FC-4 guards meet the same test environments, the test census is repeated on the integrated wave tree before the audit. The Operator's answers to the design questions and the merge order are cited from the published transcription `docs/project/maintainers/qualification/eqo_a_remediation/OPERATOR_ANSWERS_CODE_WAVE_TRANSCRIPTION.md` (merge order B, then A, then C, then F, with D at any time; both parts of `T-IGX-043-E` ruled as written, the sandbox part separable), which is a transcription by the orchestrating session and not an Operator signature; the decision record of the nine design questions is the working file `OPEN_QUESTIONS.md`. Milestone `M1` (PDC P9) is not decided by this ticket.

Prerequisites before implementation starts: master-plan nodes `SCOPE` (wave scope frozen) and `DS-3` (decided as DP-24..DP-33); milestone `M1` as confirmed by the Operator (the repository texts differ: `PDC_INDEX.md` lines 44-49 list the P9 artifacts with the Operator's final confirmation as a separate step, `OD-PDC-X-CLOSE.md` merged by PR #603 carries a signature line dated 2026-11-16; this ticket does not decide whether P9 is closed); authorisation `AR-41` and the Operator's product-path go (implementation waits for the ARCH-FREEZE gate `SCOPE` and that go); the design questions Q1..Q9, answered with the recommended option (recorded in `OPEN_QUESTIONS.md`, which also lists what is still open). On the train `arch-freeze/rw-train` this ticket is lane 2 after `PT-WA` and `PT-WB`; it merges only inside the integrated wave train; every merge of its product files breaks the IIAC activation until the single RB-2 re-pin (ACT-N11), and a revert does not restore it. After the wave: independent audit at the exact wave SHA by a session that did not implement or review it. Nothing in this ticket claims closure, PASS, FRZ promotion or independent verification.

## Plan digest

Plan digest: bb27c3887dfd8388d63529c613eed3523b04c55f1c0d724548ea50202203f518

Canonical plan: [`governance/tickets/plans/PLAN_T-IGX-043-B.md`](plans/PLAN_T-IGX-043-B.md). The digest was computed with `python -I scripts/governance/plan_digest.py` on the plan text; it must be recomputed after any edit of the plan.

## Approved

Approved: operator-delegate @ 2026-11-18T09:48:29+01:00
Delegation: docs/project/maintainers/qualification/arch_freeze_program/RW_TRAIN_STANDING_DELEGATION_RECORD.md@881428fb231f34215a67364aa5788a4f2f986e83
Delegate session: local_64ab068c-841e-4021-9874-5d5ba65f95ff

## Test contract

One process at a time under the shared test lock; none run when this ticket was written. The commands V0..V9 of plan section 8 are the contract (the flag `-p no:cacheprovider` is not used: the repository's pytest configuration rejects it):

- V0 mechanical commit check: one `uv run pytest` over the 43 node IDs and 2 named nodes of plan section 7, before and after the mechanical lint and format commit (plan step 0b), identical pass and fail sets; plus two fresh interpreters that import the cleaned product modules in alphabetical and in reverse order, before and after, all exit 0.
- V1 capacity: `uv run pytest tests/unit/runtime/capacity/test_fc2_capacity_fail_closed.py tests/unit/runtime/capacity/test_ecp_depth_gate.py tests/unit/runtime/capacity/test_ecp_control_plane_governance.py tests/qualification/governance/gr12/test_gr12_a2_mandatory_cla04_composition.py`
- V2 queue: `uv run pytest tests/unit/applications/test_fc2_queue_worker_fail_closed.py tests/unit/runtime/architecture/test_gr10_r12_r2_worker_continuation_durability_mode.py tests/unit/applications/architecture/test_npsc3g_application_runtime_convergence_gate.py applications/legal_application/tests/host/test_legal_queue_worker_wiring.py applications/dispute_sim_application/tests/host/test_dispute_sim_queue_worker_wiring.py "tests/qualification/bg_01/test_bg_01_gates.py::test_bg_q1_production_background_execution_surfaces_use_host_port" "tests/qualification/bg_01/test_bg_01_gates.py::test_bg_q12_no_legacy_alternate_execution_in_composition"`
- V3 memory: `uv run pytest tests/unit/applications/test_fc2_memory_org_session_admission.py tests/unit/applications/test_memory_wiring.py tests/unit/applications/test_mem_audit5a_production_provider_admission.py tests/unit/applications/test_mem_audit5a_r2_provider_identity_binding.py tests/unit/applications/test_mem_final_audit_5g_task_org_durable_restart_e2e.py`
- V4 posture helper, GATE-1, dep1 and the audit-ideal depth gate: `uv run pytest tests/unit/test_dep1_dependency_foundation.py tests/unit/applications/test_fc2_wiring_posture.py tests/unit/applications/architecture/test_fc2_capacity_ci_posture_not_used_by_product_code.py tests/unit/runtime/architecture/test_audit_ideal_depth_gate.py`
- V5 census-driven existing test files edited for explicit opt-ins or the shared fixture: the candidate list and the bounded one-process command are defined in plan section 8a (stop above 40 files or for any non-test file outside the plan); repeated once on the integrated wave tree before the audit.
- V6 docs: `uv run pytest tests/unit/docs/test_platform_configuration_reference.py`, `uv run python scripts/docs/check_docs_domain_pairs.py`. The capacity gate script is edited and run by `T-IGX-043-E`; the sandbox gate script is edited by no ticket of this wave (part 2 of `T-IGX-043-E` is held); V9 runs the sandbox script once at the base and once at the end, without an edit, under the Operator question Q-B3-03.
- V8 exposure of the gate and STRICT-manifest tests to the remaining guards (verification only, no edit): `uv run pytest tests/unit/scripts/test_check_application_production_gates.py tests/unit/applications/test_capability_graph_deploy_gate.py tests/unit/applications/test_registry_ops_wiring.py tests/unit/applications/test_package_wiring.py tests/unit/applications/test_prod_q_r1_r7_q_p2_c_package_closure_authority.py tests/unit/applications/test_health_score_wiring.py tests/unit/scripts/test_check_application_health_score.py tests/unit/scripts/test_check_application_registry.py tests/unit/scripts/test_check_application_package.py tests/unit/scripts/test_check_capability_graph_strict_deploy.py applications/legal_application/tests/host/test_legal_tool_wiring.py::test_build_legal_registry_materializes_agent applications/research_application/tests/host/test_research_llm_composition.py::test_research_factory_requires_explicit_llm_before_runtime_assembly`, run at the base and at the end; the fail set at the end is a subset of the fail set at the base. The two witness nodes at the end of the command stand under the Operator question Q-B3-03 (verification only); without it the command is the ten files alone.
- V9 the seven scripts (six that compose the STRICT manifests or call the memory seam, and the sandbox gate script as an unaffected control), each its own process, run and not edited, at the base and at the end: `scripts/gates/check_application_production_gates.py` (expected `application production gates: OK`), `scripts/gates/check_capability_graph_strict_deploy.py`, `scripts/maintenance/check_application_package.py`, `scripts/maintenance/check_entity_graph_memory_wiring.py`, `scripts/maintenance/check_application_health_score.py`, `scripts/maintenance/check_application_registry.py`, `scripts/maintenance/check_sandbox_policy_wiring.py` (expected `OK: sandbox policy wiring`; this control stands under the Operator question Q-B3-03 together with the two witness nodes of V8, verification only; if it is declined, V9 is the six scripts). Stop rule: an rc at the end that differs from the rc at the base, or a gate-script wall time above twice the base time, stops the ticket; no script, helper or host is edited to make it green.
- V7 `uv run python -m scripts.governance.igx_gov ticket` before push.
- Reviewer check: `git diff --stat` lists exactly the plan's write set; the product-path files are the 7 declared ones (plus any `applications/**` census test file listed in the PR body); `scripts/gates/check_application_production_gates.py` and every other script are absent from the diff.
- Independent wave audit at the exact RW SHA (plan section 11) is a separate session and is not part of this contract.

## Out of scope

Leg (a) of EQOA-A4-032 (OTLP exporter with an empty endpoint; an open residual, plan section 4.4) together with the OTLP guard, `intergrax/applications/_shared/runtime_event_delivery_wiring.py`, the gate-environment helper files `package_wiring.py` and `strict_product_manifest_ci_gates.py` and every gate input; leg (b) of EQOA-A4-032 (the sandbox composition guard; an open residual, plan section 4.5) together with `intergrax/applications/_shared/sandbox_wiring.py`; the EBH-6 typing registry `tests/qualification/ebh_6/_contracts_typing_qualification.py` (re-pinned by `T-IGX-051-M`); leg (c) of A4-032 (guardrail engine downgrade) and WP2-OBS-03 (stub vision), both `PT-FC3`; `intergrax/runtime/nexus/**` and every other FC-1, FC-3 or FC-4 path; every script (the capacity and sandbox gate scripts are `T-IGX-043-E`; `scripts/gates/check_application_production_gates.py` and the other gate scripts are not edited); `intergrax/runtime/integrations/**` and `intergrax/runtime/observability/**` (KR-19 is NOT_REPRODUCED); `conftest.py` and pytest configuration; the Tier-1 sandbox defaults in `nexus_loop.py` and `uaep_executor.py`; the real queue-broker wiring and a durable document-store organization store (features, recorded as raise-until-built exceptions, DP-30); a live Celery scaler and live capacity qualification (PROD-Q, FRZ-PRD-11 live part); the architecture part of FRZ-PRD-11 (DP-34); the roadmap, the FRZ checklist and every Operator-only freeze document (the DP-30 exception sentence is delivered as input, plan section 10); IIAC activation and the RB-2 re-pin; GitHub settings; `.github/`, `pyproject.toml`, `uv.lock`; production configuration, Docker, new vendor integrations, S1 or diagnostic suites; FRZ promotion.

## Lifecycle state

quality_gate

## Implementer session

Implementer session: local_809024f4-cd0d-4eb9-82f0-3d232f1c5b79

## Implementation record

Written by the implementer outside the approval lines and outside the plan text.

- Train head merged: `c2a88c344`. The signed ticket and plan were committed on a branch cut from train head `33a91bfdd`, which contains the delegation record commit `881428fb2`.
- Verification results are in the pull request body. Reds seen in V1, V2 and V5 (16 nodes) are the registered reds that are red at the base too; V8 and V9 end results equal the base results.
- Deviation from plan section 8 V0 (ii): the reverse-order import of the cleaned product modules exits 1 at the base (circular import `hook_context` / `payloads`, starting from `intergrax.runtime.capacity.production_adapters`), so "all exit 0" does not hold before or after; the exit codes are identical before and after the mechanical commit.
- MEM-3 isolates the session-storage hole by replacing the user-profile-store admission with a no-op; the plan names the user plugin with trusted evidence for that configuration.
- No census file needed an edit: the 25 run files show no red beyond the registered `test_package_wiring.py::test_strict_product_package_closure_passes`.
- Open residuals, not closed by this ticket: A4-032 leg (a) OTLP exporter with an empty endpoint; A4-032 leg (b) and WP2-OBS-02 sandbox composition guard.

### AF-W3-PT-FC2-01 executor settlement (2026-11-27)

Session: `INTEGRAX | ARCH-FREEZE | W3 | PT-FC2 | AF-W3-PT-FC2-01`. Authorization: AR-41 / OD-AF-PKT2. Base SHA: `89f0aed35ae7cbc199f981d329daf38cd61c136e` (`origin/development`).

**Verdict:** `QUALITY_GATE_WITH_BOUNDED_DELTA` — FC-2 fail-closed mechanisms were already on `development`; this pass closes the cross-ticket **NT-BND-05-2** residual on `queue_worker_wiring.py` without expanding `CLOSED_PROVIDER_ROOTS`.

| Mechanism | Status |
|---|---|
| `production_adapters.py`, `production_capacity_wiring.py`, `production_queue_resolver.py`, `memory_provider_admission.py`, `memory_wiring.py`, `wiring_posture.py` | `ALREADY_IMPLEMENTED` (FC2 tests green) |
| `queue_worker_wiring.py` fail-closed behaviour | `ALREADY_IMPLEMENTED` |
| `queue_worker_wiring.py` provider import boundary (NT-BND-05-2) | `NEW_IMPLEMENTATION` — `resolve_celery_queue_env_config` in `production_queue_resolver.py`; removed direct `integrations.providers` import |
| Importlib b1/b2 caller threading (`wiring.py`, migration manifest loader) | `UNRESOLVED_HANDOFF` — callers lack write authority in T-IGX-043-B; owner PT-FC1 / follow-on per PT-WB checkpoint |
| A4-032 (a) OTLP, (b) sandbox, PT-FC1 agent `RuntimeContext` fixes | `PRESERVED_OUT_OF_SCOPE` |

**TASK-02 (WB evidence):** Log recovered at `.tmp/proof/af-w3-pt-wb-03/canonical_negative_test_scan_flags_a_rogue_agent.log`; SHA-256 `62c5330515fbcac2e0b20400597267dbe5090fbb0ac1804e98992b5877f22f40` matches contract; execution SHA `13b3789c60910ccd3882bfd39641fb5f8d3530fc`, exit 1, four violations; test blob `06412ff4c544adc2b514c85184af434695b4daaa` unchanged. No `RED_AT_PREFIX` GA2R record (no green-after at prefix for FRZ-BND-05). `SOURCES.sha256` refresh not in FC2 write set (T-IGX-043-H lane).

**Qualification (single pytest process, representative):** FC2 batch + V1/V3/V4 + FRZ probes: 193 passed, 1 failed (`test_ecp_depth_gate.py::test_capacity_event_bridge_records_backpressure` — registered base red, not FC2-caused). V6 docs PASS. Ruff on delta PASS. `verify_arch_freeze_plan_traceability.py` PASS. `verify_rw_plan_phase_check3` structure green; `RED_FIRST_EVIDENCE=INCOMPLETE` (expected). V2 host queue tests and V5 census not re-run in full (unchanged product delta).

Lifecycle stays `quality_gate`; not `DONE`; `G2` open; `SCOPE=CLOSED` unchanged; `PT-Q02` pending.



### AF-W3-PT-FC1-02 executor delta (2026-11-27)

Session: `INTEGRAX | ARCH-FREEZE | W3 | PT-FC1 | AF-W3-PT-FC1-02`. **TASK-02 FC2 precedence:** `resolve_celery_queue_env_config` restores explicit `app_name` precedence over `INTERGRAX_CELERY_APP_NAME` (parity with `CeleryIntegrationConfig.from_env`); broker fail-closed unchanged. Tests: `tests/unit/applications/_shared/test_fc2_celery_app_name_precedence.py` plus queue-worker / `NT-BND-05-2` regression batch green in session.

## RW traceability (GA.2R)

Traceability only (RW-PLAN-AUDIT finding M7, ticket T-IGX-078-B). This section grants no write authority and changes no scope, plan, plan digest, approval or lifecycle state.

| FRZ row of the RW CODE_FIX inventory | Negative test ids in the RW plan |
|---|---|
| FRZ-PRD-03 | NT-PRD-03-1 |
| FRZ-REL-07 | NT-REL-07-1, NT-REL-07-2 |
| FRZ-REL-09 | NT-REL-09-1, NT-REL-09-2 |
| FRZ-REL-10 | NT-REL-10-1 |

Binding: `docs/project/maintainers/qualification/arch_freeze_program/rw_plan_bindings.v1.json`. Lane, hard predecessors, merge position and mandatory tests of this ticket are in the live plan `docs/project/maintainers/qualification/arch_freeze_program/RW_PLAN.md`.

### AF-W3-PT-FC1-03 settlement (2026-11-27)

Session: `INTEGRAX | ARCH-FREEZE | W3 | PT-FC1 | AF-W3-PT-FC1-03`. Authorization: OD-AF-W3-FC1-02 variant A.

| Item | Status |
|---|---|
| OD-AF-W3-FC1-02 | DECIDED; variant A recorded in operator register |
| FC1 write authority | `intergrax/runtime/execution/lab_reference_agent_runtime.py` in plan §4 firm list; `HISTORICAL_PUBLICATION_FINDING: PRESERVED`; `CURRENT_WRITE_AUTHORITY: AUTHORIZED`; historic commit `9d0e7c7283f6bc5fac075de5c34dc0971e38f396` |
| FC2 write authority | `tests/unit/applications/_shared/test_fc2_celery_app_name_precedence.py` in plan §5; historic commit `9154971a7ddcfd819137e16c44bf932b44b28093` |
| BND-05 evidence | `RED_AT_PREFIX` at prefix `13b3789c60910ccd3882bfd39641fb5f8d3530fc`, fix `9d0e7c7283f6bc5fac075de5c34dc0971e38f396`, pin `7b7ec4488c504f1c90dba599d5742197dbbf0c1e`; tracked logs under `continuation/RED_FIRST_EXECUTION_FRZ-BND-05_*` |
| FRZ-EXE-02 / FRZ-PLG-05 | `EVIDENCE_MISSING` |
| STRICT host authority | OPEN_RESIDUAL |
| Ticket lifecycle | `plan_approved`; not full DONE |

## AF-W3-FUNCTIONAL-DELIVERY-07 formal implementation landing (2026-11-29)

Session: `INTEGRAX | ARCH-FREEZE | W3 | FC-SUPPLY-GATES-TYP | AF-W3-FUNCTIONAL-DELIVERY-07`. Verified baseline ancestor `8f60682dbae7f6c647b0472e29e9791a8958ba5a` on `origin/development`.

**Formal implementation landing:** SATISFIED for approved firm FC2 scope (reuse AF-W3-PT-FC2-01 / AF-W3-PT-FC1-02; no mechanism re-implementation). A4-032 OTLP and sandbox residuals remain out of firm scope.

| Requirement | Result | Residual owner |
|---|---|---|
| Production adapters / capacity / queue / memory wiring | `EXISTING_IMPLEMENTATION` — reuse on train | — |
| `queue_worker_wiring` fail-closed + NT-BND-05-2 closed-root boundary | GREEN @ head | — |
| `wiring_posture.py` + Celery `app_name` precedence | GREEN @ head | — |
| Importlib b1/b2 caller threading on production paths | NOT_CLAIMED in FC2 | T-IGX-051-I |
| FRZ-PRD-03 / REL-07 / REL-09 / REL-10 | Mechanisms on train; OP-B evidence per RW inventory | PT-Q02 |

**Qualification (this session, one pytest process):** FC2 firm subset + `NT-BND-05-2`: 28/28 PASS (`tests/unit/architecture/test_rw_bnd05_provider_switch_gate.py::test_nt_bnd_05_2_provider_imports_stay_on_the_closed_list` plus FC2 modules).

**PT-Q02:** PENDING. **G2:** OPEN. **FRZ promotion:** NONE.

## Lifecycle state (implementation landing)

implemented_pending_pt_q02
