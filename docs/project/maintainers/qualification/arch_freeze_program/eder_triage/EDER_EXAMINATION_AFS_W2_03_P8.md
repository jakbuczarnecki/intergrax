# EDER examination of the rows P5 listed as not examined (AFS-W2-03-P8)

Specification: docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md

Tree examined: development at `09cba1adb` (includes #1781, so OD-031 / F-0140 UAEP fail-closed has landed).
Implementer session: local_a107a227-4b62-4408-a894-686a2b04748a.

Author: the implementer of this package. This is NOT an independent reading. It changes no register row,
no product file and claims no closure. Verdicts are my reading of code at the tree above; "not checked"
means exactly that. Missing independent review is not stated again per row.

Verdict values: FIXED, PRESENT, PARTLY, NOT A PRODUCT DEFECT, UNDETERMINED. "Fix pre-G2" = a product
change is needed before gate G2 (invariant I-1: no product code change after G2).

## 1. Result in short

- Product fixes still needed before G2: the sandbox leg of F-0141 (S), and the two P5 findings
  EDER-D-0072 and EDER-F-0149 (carried from P5, not re-examined here). Everything else examined here needs
  no product change, or waits for an Operator decision (D-0125 / R40, EX-D8-01 / R38).
- One claim contradicts code: `MCP_SERVER_X_GAP_REGISTER.md` line 84 says a concurrent session cap lives in
  `mcp_engine_concurrency.py`; the file caps concurrent tool calls only (D-0109). Corrected claim (docs, allowed
  after G2) or a session cap (M).
- One test defect, not a product defect: `tests/qualification/pdc_x/d2/test_d2_memory_retention.py` fails today
  (see section 6).

## 2. EDER rows

| Row | Closure condition (one line) | Verdict at HEAD | Evidence | Fix pre-G2 |
|---|---|---|---|---|
| F-0024 | Tracked accepted-limitation record plus FRZ-PRD decisions in the FRZ checklist plus independent review | NOT A PRODUCT DEFECT | `PLATFORM_ENTERPRISE_FREEZE_ACCEPTANCE_CHECKLIST.md` lines 68-97, 249-253: FRZ-PRD-01..12 OPEN by Path B design | No |
| F-0129 | Provider imports and enum switches in runtime/applications confined to named composition roots, gated | PARTLY (mostly FIXED for imports) | Gate `tests/unit/architecture/test_rw_bnd05_provider_switch_gate.py` (closed list `CLOSED_PROVIDER_ROOTS`, DP-18; passes in run R3). Switches remain in `runtime/notifications/factory.py`, `runtime/transport/bootstrap.py`, `runtime/capacity/production_adapters.py` as lazy imports inside the roots. Earlier verification (B record) said PARTIAL. Whether each of those three modules is a listed root: not checked | No product fix; closure is a doc/review step |
| F-0164 | Tier-0 upward-edge scan covers all edges; EBH-5/6/7 claim clauses true | FIXED for scan coverage | `tests/unit/architecture/test_bnd03_tier0_upward_edges_gate.py` passes (R1). Doc clauses ("hold only from 8bfee643f", freeze-selection membership): not checked | No |
| F-0174 | `build_impact_map.py --since-sha` runs for the 12 certification SHAs without unmapped files | UNDETERMINED | `EVOL_X_TREE_IMPACT_RULES` in `intergrax/platform/enterprise_audit/impact_map.py` ~250-262 names 7 trees. The 12-SHA run was NOT run (the SHAs are in untracked workspace logs) | Only if the run fails: S, `impact_map.py` |
| D-0073 | Tool operation recovery does not import Nexus error codes into runtime/tools | FIXED | `intergrax/runtime/tools/tool_operation_recovery.py` imports `RuntimeErrorCode` from `intergrax.contracts.runtime_error_code`; no Nexus import in `runtime/tools` (grep). Gate run at exact SHA: not done | No |
| D-0074 | Skill execution pinning: durable KV store authoritative when both backends supplied | FIXED | `intergrax/skills/skill_execution_pinning_wiring.py` ~29-45; `tests/unit/skills/test_skill_execution_pinning_durability_guard.py` passes (R1) | No |
| D-0084 | Product manifest registry without dynamic import | FIXED | `intergrax/applications/_shared/product_manifest_registry.py` has no `import_module`/`importlib`, register-based; `test_bnd03b_product_manifest_registry_gate.py` passes (R1) | No |
| D-0165 | EBH-7 decision register COMPLETED with sqlite+duckdb log and JUnit link | NOT A PRODUCT DEFECT | `EBH_7_OPERATOR_DECISION_REGISTER.md` L11 still `AUTHORIZED`; no committed log link found | No (qualification evidence step) |

## 3. Parts P5 left unread

| Part | Verdict | Evidence | Fix pre-G2 |
|---|---|---|---|
| F-0141 guardrail leg | FIXED | `integrations/providers/llm_guardrail/_factory.py`: pattern fallback only with lab opt-in, `_require_vendor_engine` raises `IntegrationConfigurationError`; `_pattern_policy.py` raises unless `allow_pattern_fallback`; `test_chained_backend.py` passes (R2) | No |
| F-0141 sandbox leg | PRESENT | `intergrax/runtime/nexus/uaep/uaep_executor.py:207` `self._sandbox_manager = sandbox_manager or SandboxSessionManager()` (parameter at :188): a missing manager silently becomes a default one in every posture. OTLP leg fails closed (`runtime_event_delivery_wiring.py:111-115`, per P5). So F-0141 overall PARTLY | Yes, package A1 (S) |
| F-0144 Celery leg | FIXED | `runtime/capacity/production_adapters.py:31` `CELERY_BACKEND_KIND = "intent_only"`; K8s backend without `INTERGRAX_KUBERNETES_URL` raises `CapacityBackendNotConfiguredError` unless posture `CI_DETERMINISTIC` (lines 100-120); `applications/_shared/production_capacity_wiring.py:33-40` has no fully-qualified member; `test_fc2_capacity_fail_closed.py` passes (R2). ELASTIC doc-line reconcile clause: not checked | No |
| F-0145 Kafka/RabbitMQ | FIXED | `applications/_shared/queue_worker_wiring.py:159-163` raises `UnsupportedQueueBackendError`; `:295-297` eager worker forbidden in production; `:335` memory broker refused in strict; `test_fc2_queue_worker_fail_closed.py` passes (R2) | No |
| F-0113 remaining clauses | FIXED for gate and contract-leaf rule; S2b scope-authority clause UNDETERMINED | `uv run python scripts/maintenance/check_agent_registry_bypass.py` printed `OK`, exit 0; `test_check_agent_registry_bypass_ast.py` passes (R2). S2d = commit `fab086f37`. S2b clause: not found, not checked | No |
| F-0126 stub reaching a result | FIXED | `model_inference/adapters/stub_vision.py` (label `object.stub`, provenance STUB) is referenced only from `registry/vision_adapter_registry.py`; `create()` (~92) raises unless `lab_opt_in.selector == "stub"`; `vision_profile.py:74-75,136-137` requires lab opt-in; `triton_vision.py:56` raises `VisionBackendUnconfiguredError`; tests `test_fc3_vision_fail_closed.py`, `test_t_igx_198_vision_stub_lab_only.py` pass (R2). A manual `register("stub", ...)` bypass is theoretical | No |

## 4. Capability-gap rows

Judgement rule: a gap needs a pre-G2 fix only if it contradicts something the product claims. A dormant
capability marked NOT_COMPOSED (gate `scripts/gates/not_composed_declarations.py`, record
`AFS_NOT_COMPOSED_REACHABILITY_RECORD.md`), a NOT_CLAIMED or OUTSIDE_FROZEN_SCOPE exclusion (contract manifest)
is a corrected claim, not a defect.

### 4.1 MCP rows

| Rows | Closure condition | Verdict | Evidence | Fix pre-G2 |
|---|---|---|---|---|
| D-0099 | MCP protocol revision pinned | Missing functionality, claim honest | No code constant; `MCP_SERVER_X_CONTRACT_AND_PROTOCOL_MATRIX.md:18` says "revision = installed fastmcp @ qual SHA"; `uv.lock` pins fastmcp | No |
| D-0104 | Multi-definition ASGI compose | Missing functionality; wording overstated | `intergrax/applications/_shared/mcp_host_mount.py` has only `mount_mcp_definition_on_harness_host` (single definition); gap register line 82 says "reconciled in P2-P8 (scoped)". R-P8-01 (harness_auth None): `identity_wiring.py:46 resolve_mcp_composition_harness_auth` returns None so a fail-closed host refuses composition; appears addressed, not fully verified | No code; wording fix in docs |
| D-0109 | Concurrent MCP session cap | PRESENT as claim contradiction | `intergrax/applications/_shared/mcp_engine_concurrency.py` has `McpEngineConcurrentCallAdmission` (tool calls only); no session cap found by grep; gap register line 84 claims one. R-P7-03 (result bound for custom tools, `P7 package` line 85) and R-P7-04 (server deadline) are recorded residuals | Corrected claim (docs), or session cap in `mcp_engine_concurrency.py` (M); recommended: corrected claim |

### 4.2 PDC platform rows by domain

| Domain, rows | Verdict | Evidence | Fix pre-G2 |
|---|---|---|---|
| D1: D-0113 (R003 attestation), D-0114 (R012 rollback) | FIXED on the strict path | Ed25519 verifier `production_agent_capability_runtime.py:187`; `strict_serving_package_trust.py` (revocation state, publisher keys); `strict_production_serving_launcher.py:406`; lab composition refused in strict; `reference_production_lifecycle.py:198` (W3-23 R43). Tests `d1/test_d1_adversarial_lifecycle.py`, `test_d1_upgrade_retire.py`, `d1_repair/test_d1_repair_revocation_recheck.py` pass (R1) | No |
| D1: D-0115 (R013 revocation trigger), D-0116 (R014 retire), D-0117 (R018 skill lifecycle) | Capability exists, not composed (EX-D1-03, D1-05, D1-06) | `respond_to_emergency_revocation` called only at `admin_service.py:1760`; `mark_retired` and `AgentManagerCommandFacade` without production callers; marked NOT_COMPOSED | No |
| D2: D-0118 (R005 freshness), D-0120 (R015 memory retention) | Not composed (EX-D2-03) | `register_memory_retention_sweep_task`, `register_reindex_queue_hook`, `source_observer` without production callers; NOT_COMPOSED | No |
| D2: D-0119 (R014 sensitive data) | FIXED | Default egress restricted, untrusted never system role: W3-12 commits `92ea4013c`, `af03e9aaa` | No |
| D3: D-0121 (R009 refusal), D-0122 (R015 capability mismatch) | FIXED at adapter level; `required_llm_features` not composed (EX-D3-02) | `d3/test_d3_r009_refusal.py`, `test_d3_r006_r015_fail_closed.py` pass (R2; 2 skipped, optional extra llm-anthropic, source gate covers the Claude adapter) | No |
| D4: D-0123 (R005 drain) | FIXED | W3-11/W3-04 commits `44bccb21c`, `cb8551a9f`, `b1d6fa20b`; `d4/test_xd05_drain_background_work.py` passes (R2) | No |
| D4: D-0124 (R007 OS-process crash) | Missing functionality, claim excluded | Crash detector is test-side only; EX-D4-02 NOT_CLAIMED in the contract manifest | No |
| D4: D-0125 (R015, EDER-D-0125) | PARTLY | `applications/contracts/environment_profile/sub_profiles.py:517 business_agents_deploy_enabled: bool = False` still in generic `HostDeploymentProfile` although its docstring bars product vocabulary; consumers `presets.py:393`, `business_agent_deploy_wiring.py:35`, `applications/governed_contractor_application/package.json:331`; test `d4/test_d4_no_product_vocabulary.py` pins the field set. W3-23 R40 NEEDS-DECISION | Only after Operator decision: move flag to a product-owned key (S/M; package A4) |
| D5: D-0126..D-0128 (evaluator rows) | Mixed: EX-D5-01 groundedness NOT_CLAIMED (no shipped judge; `judge.groundedness` only in `d5/test_d5_evaluators.py`); EX-D5-02 NOT_COMPOSED (`build_eval_run_evidence_report`, `read_eval_run_evidence`); EX-D5-03 delivered (PR #1079); EX-D5-04 OUTSIDE_FROZEN_SCOPE | Mapping of each row id to its EX id: not checked row by row | No |
| D5: D-0129 (evidence provenance), D-0130 (R014 eval PASS cannot authorize promotion) | FIXED | `d5/test_xd08_eval_pass_cannot_authorize_promotion.py` passes (R2). EX-D5-05 (tenant on `OnlineEvaluationObservation`): not checked | No |
| D6: D-0131 (R007 static secret gate) | FIXED | `scripts/maintenance/check_static_secret_literals.py` plus `d6/test_d6_secrets.py::test_d6_r007_product_source_has_no_raw_secret_findings` and the seeded-negative tests pass (R2) | No |
| D6: D-0132 (R009 credential revocation) | FIXED for the tested path | Test passes (R2); EX-D6-02 composition part: not checked | No |
| D6: D-0133 (R015 provider boundary) | FIXED | W3-14 record line 36 CLOSED; `test_xd06_provider_boundary.py` passes (R2) | No |
| D6: D-0134 (R016 plugin provenance) | FIXED | `runtime/security/defense_plugin_loader.py` provenance policy; installed-tree digest check present in `intergrax/core/plugins/admission.py` (`installed_digest_resolver`, `installed_tree_digest`); tests pass (R2). Digest on a real installed file: not run | No |
| D6: D-0135 (R020 audit trail), D-0136 (R024 security config) | FIXED | `runtime/security/security_audit_trail.py` hash chain `verify_chain`, durable evidence-plane variant, `applications/_shared/security_audit_trail_wiring.py`; `assert_product_host_security_configuration` called from `harness_host_runtime.py:383,756`. Honest limit: truncated tail or whole-chain rewrite undetected | No |
| D7: D-0137..D-0140 (recurrence, misfire, retry budget, dead letter) | Library implemented; retry policy not composed (EX-D7-02) | `runtime/long_running/recurrence.py`; `d7/test_d7_recurrence.py`, `test_d7_dead_letter.py` pass (R2) | No |
| D7: D-0141 (R016 identity on enqueue) | PARTLY | Library and `test_d7_enqueue_identity.py` pass (R2). Production `TaskRequest(` producers: 11 sites in `intergrax/` and `applications/` (e.g. `memory/retention_sweep.py:280`, `runtime/task/worker_bootstrap.py:328`, `runtime/vendor_knowledge/sync_jobs.py:250`, `tools/providers/message_bus/service.py:69`); a grep for `identity=` near the call found 10 hits in total, which of the sites set it was not verified. EX-D7-03 is an Operator-decision item | No pre-G2 fix identified; per-producer check: not checked |
| D8: D-0142..D-0151 (artifact store) | Store, governed port, retention, spill, taxonomy implemented under `intergrax/runtime/nexus/artifacts/`; EX-D8-02 NOT_COMPOSED (`artifact_store` never assigned to `RuntimeContext`); EX-D8-03 dormant behind NC; AUDIT_EVIDENCE producer delivered (`produce_audit_evidence_artifact`, `7fcfe5dbf`) | d8 tests pass (R2). Tenant scope in the artifact write path (D-0143): not checked separately | Only if the Operator decides retention must be composed in shipped hosts (EX-D8-01, W3-23 R38): package A5 |

## 5. Fix packages (disjoint files)

| Package | Rows | Files | Size | Condition |
|---|---|---|---|---|
| A1 | F-0141 sandbox leg | `intergrax/runtime/nexus/uaep/uaep_executor.py` (+ its unit test) | S | Needed. Require an explicit sandbox manager in strict posture (typed refusal), lab/default keeps the default. Same file as #1781 (landed): rebase on development |
| A2 | EDER-D-0072 (from P5, not re-examined) | `intergrax/runtime/nexus/tools/invoker.py` (+ test) | S-M | Per P5 |
| A3 | EDER-F-0149 uvicorn sites (from P5, not re-examined) | the `uvicorn.run` sites named in P5 | S | Per P5 |
| A4 | D-0125 | `applications/contracts/environment_profile/sub_profiles.py`, `presets.py`, `business_agent_deploy_wiring.py`, `applications/governed_contractor_application/package.json`, `d4/test_d4_no_product_vocabulary.py` | S-M | Only after Operator decision (W3-23 R40) |
| A5 | EX-D8-01 retention composition | shipped host wiring files (not enumerated) | M | Only after Operator decision (W3-23 R38) |
| A6 | F-0174 | `intergrax/platform/enterprise_audit/impact_map.py` | S | Only if the 12-SHA run fails |
| D1 (docs) | D-0104, D-0109 | `MCP_SERVER_X_GAP_REGISTER.md` lines 82, 84 | S | Allowed after G2; alternatively a session cap in `mcp_engine_concurrency.py` (M) |

## 6. Test run and test defect

All runs plain `uv run pytest`, no xdist, no network; no goal exists for this session so `test-claim`/`test-record` were not used.

- R1: tier-0 gate, bnd03b gate, pinning durability guard, plus 31 D1/D2 files: passed except the item below.
- R2: 26 files (D3-D8, vision, guardrail, capacity, queue worker, registry-bypass AST): 386 passed, 2 skipped, exit 0.
- R3: `test_d2_memory_retention.py` plus `test_rw_bnd05_provider_switch_gate.py`: 14 passed, 1 failed.
- Failing: `tests/qualification/pdc_x/d2/test_d2_memory_retention.py::test_expired_memory_is_forgotten_and_its_vector_entry_tombstoned`
  (line 182). The test fixes `_NOW = 2026-11-12` (line 65) and gives the "future" entry `valid_until = _NOW + 30 days`
  (2026-12-12), but `is_memory_entry_active` (`intergrax/memory/memory_temporal.py:41`) uses the real clock when
  no `as_of` is passed, so the entry became expired on 2026-12-12. A date that went stale, not a product defect;
  reported, not repaired here (outside scope). Fix in the test: derive dates from the real clock or pass `as_of`.

Not run: the 12-SHA impact-map run (F-0174), any gate at an exact certification SHA, any independent review.
