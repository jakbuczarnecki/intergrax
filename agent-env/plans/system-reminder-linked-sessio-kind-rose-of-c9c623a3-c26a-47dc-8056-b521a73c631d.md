# K1-C plan: tenant, supply chain, trust, gates and dependencies

## Context

AF-CLOSE lane K1-C covers the RW rows of 051-A, B/N, C, F and H, FIND-AF2-09/10, and the architecture part of
FRZ-SEC (live FRZ-SEC-04 excluded, Path B). This is a plan only. Nothing starts before `GO K1-C`.

**Status:** accepted as a draft for waves 2-3. On hold until `GO K1-C`, which comes after GA.3. Ticket numbers
arrive before `GO`. E1-E8 and E10 are decided (see "Operator decisions"). E9 stays out of K1-C.

**Key framing.** `arch-freeze/rw-train` is already in `development` (`11787a7e1`, ancestor of HEAD `646e63953`).
Most 051 code has landed. These batches cover residuals, missing composition, proof strength and open decisions.
They do not re-implement 051. FIND-AF2-11 (trust) is in scope here, see Contradiction C1.

**Evidence level.** All findings come from static reads at `646e63953`. No test was run. "DONE" means the code is
present. It does not mean qualified. The FINDs close only by independent acceptance at the FREEZE SHA
(gap register :42-44). No batch records a PASS.

Aliases: `S/` = `intergrax/applications/_shared/`, `AD/` = `intergrax/agent_distribution/`, `CTX/` =
`intergrax/context/`, `NX/` = `intergrax/runtime/nexus/`, `T/` = `tests/unit/`. Matrix =
`ARCH_FREEZE_FRZ_ACCEPTANCE_MATRIX.md`. Ticket plans are `governance/tickets/plans/PLAN_T-IGX-051-*.md`.

## Rules for every batch

- One new ticket, `T-IGX-<NN>-<L>` (NN >= 078). The orchestrator assigns the id at `GO` (K0.1 may use 078),
  after checking that it is free on origin. Plan digest and `Approved:` line come first.
- Worktree `D:\Projekty\_wt\intergrax\<slug>` (slug <= 24). Commits carry the `Ref:` trailer.
- Red-first test, then the fix. One `uv run pytest` under `D:/Projekty/_wt/_locks/pytest.lock`, then
  `uv run python -m scripts.governance.igx_gov ticket` (`--profile smoke` when runtime or agents change).
- Independent REVIEW_PASS. Status file in `.tmp/session/arch-freeze/close/status/<id>.json`.
- Add `pytest.mark.gate` only to tests in the batch that run green. CI selects `gate and not no_ci`
  (`.github/workflows/unit-tests.yml:292`), and most 051 tests are `unit` only. Gate marks may need the OP-A
  item 4 authorization.
- No real keys, feeds, backends or production config. Missing composition fails closed.
- Product-path edits invalidate IIAC activation (ACT-N11). The rebind happens only after G2 (D-1).
- All batches land before G2.

## Order

| Slot | Writer 1 | Writer 2 | Why |
|---|---|---|---|
| 1 | B1 trust (after K1-A releases `NX/context`, `NX/prompts`) | B2 gates/deps (after K1-B releases `intergrax/contracts`) | disjoint |
| 2 | B3 supply composition (after 043-H and 043-A/B/C) | idle for K1-C | `environment_wiring.py` |
| 3 | B4 supply residuals | | same hotspot, needs B1 and K1-A |
| 4 | B5 tenant | | 051-A goes last (rw_plan `lane_order`, `serialization_pairs`) |

D-4 limits writers to two across all lanes, so these are K1-C slots inside master wave 3.

---

## B1: trust boundary (051-C residual, FIND-AF2-11)

No product change was found under 051-C itself.

| Item | Current | Required (MEP-AF2_v2.1.md:299,412) |
|---|---|---|
| EX-D2-01 | MISSING. `CTX/formatter.py:47-53` sends RAG, web, memory and id-less tool output as `system`. Same at `NX/prompts/websearch_prompt_builder.py:96-101` (called from `NX/tools/plan_context_invocation.py:312`). Check the compaction summary at `NX/context/ucl_orchestration.py:902-907`. `CTX/contracts.py:39-55` and `intergrax/llm/messages.py:366-383` have no untrusted class. Gated NT-01 asserts `system` (`T/context/test_trust_fail_closed.py:53`) | Injected content cannot reach `system` |
| EX-D2-02 | MISSING. INTERNAL default at `CTX/policy/egress.py:23` and `CTX/contracts.py:288`; gate used at `NX/context/context_engine.py:331-333`; no classifier | Unclassified content gets the most restrictive class |
| EX-D2-05 | MISSING. `CTX/planner.py` (15 sizing sites, :165-:620) sizes content only. NT-05 (`test_trust_fail_closed.py:101`) pins the omission of `tool_calls` | Size the full message |
| EX-D2-07 | MISSING. `intergrax/llm/messages.py:243-245` rejects only blank ids; orphans survive (`CTX/planner.py:174-188`, `CTX/budget/mandatory_base_messages.py:111-114`) | STRICT refuses orphan tool results |
| EX-L-05, D2-R004 | PARTIAL, unmeasured (needs `dev-ci-rag`; `rag-guard.yml` runs `-m gate` only). DP-33 measurement unverified | Measured, recorded result |

- **Write set:** `CTX/{formatter,contracts,planner}.py`, `CTX/policy/egress.py`,
  `CTX/budget/{mandatory_base_messages,message_token_cost}.py`, `intergrax/llm/messages.py`,
  `NX/context/{context_engine,ucl_orchestration}.py`, `NX/prompts/websearch_prompt_builder.py`,
  `T/context/test_trust_fail_closed.py`.
- **Design (needs decision E1):** the fragment contract carries a trust class. `system` is only for host-authored
  sources. Everything else goes out as a delimited untrusted-data block in a non-system role. Reuse
  `session_history_chat_message_from_fragment` and the existing egress filter. Do not add a second pipeline.
- **Test:** `uv run pytest tests/unit/context tests/unit/runtime/nexus/context -q`
- **Acceptance:** rewritten NT-01, NT-04 and NT-05 prove the MEP wording and were red first. A STRICT orphan is
  refused. A host-authored system fragment is unchanged. The L-05 measurement is recorded, or recorded as not run
  with the reason. Correct the "green" claims in `PLAN_T-IGX-051-C.md:46-51`, `T-IGX-051-C.md:43` and
  `T_AF2_RW_TRUST_TRAIN_DISPOSITION.md:21-23`. Replace the SUPERSEDED approval basis OD-AF-AUTO-03 (ODR :106).
- **FRZ:** no direct row is cited. Closes the product part of FIND-AF2-11. Evidence input for FRZ-SEC-08.
- **Risk:** prompt goldens and provider role ordering (a non-system block between tool call and tool result).
- **Dependencies:** E1; K1-A slot for the `NX/` files.

## B2: gates and dependencies (051-F product residual, FRZ-REG-09, 051-H)

| Item | Current | Required |
|---|---|---|
| Promotion binding | PARTIAL. `intergrax/runtime/architecture/agent_promotion.py:62-63` only needs a non-empty ticket. The script side accepts any approved ticket (`scripts/gates/check_mvp_promotion_gates.py:143-150`, :16 undecided) | Ticket bound to agent and stage; an unrelated ticket is denied |
| Eval digest | PARTIAL. `enforce_eval_run_digests` (`intergrax/contracts/evaluation_contracts.py:548-565`) has no product caller | Enforced on the product eval path |
| get_steps | Code DONE (`evaluation_contracts.py:523-546`, `uaep_executor.py:1055-1057`). Residue: `platform_proofs/scenarios/indirect_prompt_injection/application/agent.py:174`, `.../ai_incident_investigation/application/investigator_agent.py:223`. No test references `resolve_eval_scenario_steps` | Residue aligned and tested |
| RuntimeEvent schema | DONE (`intergrax/contracts/runtime_event.py:40-41,66,143-164`) | gate mark only |
| NOT_COMPOSED | flag defaults False | moved to B3 (same file) |
| FRZ-REG-09 | Original red cause is gone: direct `ollama` imports exist only under `intergrax/llm_adapters/providers/`. No NT-REG-09-1/-2 (matrix ~:928-940). Outside the scan: LKW `benchmarks/local_model_qualification/environment.py:108`, and `langchain_ollama` in `rag/embedding/providers/ollama_embedding_provider.py:15,42` | NT tests; disposition both outliers; close D6-R007, D3-R022, D5-R014. Ban lists go to K3 |
| 051-H deps | Part A DONE (`scripts/maintenance/check_dependency_ownership.py:36-37`, `T/architecture/test_rw_deps_core_ownership_declared.py`, already gate). Part B not needed | No code. Doc fix (`DEPENDENCY_OWNERSHIP.md:73` claims a smoke job that does not exist) goes to K4 |
| FRZ-DEBT-04 | `NT-DEBT-04` only checks that the digest function exists, weaker than matrix :975 | **K1-F** owns the zero-PARTIAL inventory and the exactly-once gate over 13 ids (no gate found). B2 supplies only the digest behaviour (C2) |

- **Write set:** `intergrax/runtime/architecture/agent_promotion.py` and its product callers (list them in the
  ticket plan), the eval product call site (identify before the digest; if none exists, escalate E8, do not invent
  one), the two `platform_proofs` agents, `T/architecture/test_rw_gates_{promotion_unrelated_ticket_denied,eval_digest_denied,runtime_event_schema}.py`,
  `T/multimedia/test_rw_runtime_no_vendor_sdk_outside_providers.py`, new
  `T/architecture/test_rw_gates_eval_steps_and_vendor_sdk.py`. `evaluation_contracts.py` only if needed.
- **Test:** `uv run pytest tests/unit/architecture/test_rw_gates_promotion_unrelated_ticket_denied.py tests/unit/architecture/test_rw_gates_eval_digest_denied.py tests/unit/architecture/test_rw_gates_runtime_event_schema.py tests/unit/architecture/test_rw_deps_core_ownership_declared.py tests/unit/architecture/test_rw_gates_eval_steps_and_vendor_sdk.py tests/unit/multimedia/test_rw_runtime_no_vendor_sdk_outside_providers.py -q`
- **Acceptance:** wrong-stage and wrong-agent tickets are denied in product code. A run without a digest is
  denied at the real call site. Both residues are fixed or dispositioned. NT-REG-09 is green.
- **FRZ:** FRZ-REG-09 (with K3 ban lists). Dependency part of FRZ-DEBT-02/03. FRZ-DEBT-04: digest input to K1-F only.
- **Also for FRZ-DEBT-02/03** (matrix :949-967, mostly docs, route to K4/K0.4): close the transitional
  authority items (OWN-02/05, CMP-08, D8-R017/R018), remove or ratify the COMPAT-X shims, freeze the register,
  add `uv sync --frozen` CI evidence. A shim removal that touches product code needs its own write set.
- **Risk:** the plan contradicts itself (`PLAN_T-IGX-051-F.md:88` expects CI, :71 excludes `.github`).
  051-F lifecycle still reads in_progress and 051-H plan_approved.
- **Dependencies:** K1-B slot for `intergrax/contracts`; Ollama merge ordering (MCP P8) if provider files change.

## B3: supply strict-root composition (051-B/N, FIND-AF2-10 part 1)

| Item | Current | Required |
|---|---|---|
| EX-D1-01 | DONE on the composed path (`AD/trust.py:131-164`, `AD/admin_service.py:213-225,767-892,1044`). Revision admission does not re-verify (:2136-2166) | Re-verify, or record why not |
| EX-D1-02 | PARTIAL. `require_composed_trust_admission=False` (`S/deploy_activate_pipeline.py:102`, raise :142-143); `S/production_lifecycle.py:215-220` and `S/reference_production_lifecycle.py:196-201` omit it. GCA strict refuses lab but accepts None (`.../single_node_profile_v1_strict_startup.py:45,61-62`); `package_b_strict_production_serving_command.py:124-130` passes no composition | Strict roots require composed trust admission |
| FRZ-SEC-06 (D6-R016) | PARTIAL. `require_provenance=False` (`intergrax/runtime/security/defense_plugin_loader.py:57`); `S/environment_wiring.py:202` does not require it (G-05); see `intergrax/core/security_bootstrap.py:44-48`. Root test 06-1b is absent. The recorded opt-in test does not prove matrix :637 | Strict root requires provenance, proven at the root |
| EX-D6-03, FRZ-PLG-05 | PARTIAL. `intergrax/core/plugins/installed_digest.py:120`, `admission.py:244-261,287`; resolver defaults None; no product constructor | Strict path wires the installed digest |
| EX-D6-02, F-D6-04 | MISSING. `assert_strict_security_configuration` (`S/security_assembly_resolver.py:331`) is called by tests only; NT-08 absent. The validator is DONE (:194-329) | Called at the strict root; NT-08 |
| A-01 | DONE (`deploy_activate_pipeline.py:210-233`) | none |

- **Write set:** `S/{deploy_activate_pipeline,production_lifecycle,reference_production_lifecycle,production_agent_capability_runtime,environment_wiring,security_assembly_resolver}.py`,
  `intergrax/runtime/security/defense_plugin_loader.py`, `intergrax/core/security_bootstrap.py`,
  `intergrax/core/plugins/{admission,installed_digest}.py`, the two GCA host files, `AD/admin_service.py`
  (re-verify only), the supply tests below.
- **Test:** `uv run pytest tests/unit/agent_distribution/test_rw_supply_attestation_and_revocation.py tests/unit/applications/test_rw_supply_strict_validator_refuses_weak.py tests/unit/applications/test_rw_supply_trust_hook_before_persist.py tests/unit/runtime/security/test_rw_supply_defense_plugin_provenance_required.py tests/unit/core/plugins/test_rw_supply_installed_file_digest.py tests/unit/architecture/test_rw_gates_not_composed_raises.py tests/unit/applications/test_rw_supply_strict_root_composition.py -q` (last file new)
- **Acceptance:** on every strict root, absent trust, provenance, digest or strict config refuses at startup.
  Each refusal is proven through the root constructor, not a helper flag. Lab behaviour is unchanged.
- **FRZ:** FRZ-SEC-06; FRZ-PLG-05 (shared with 043-A). FIND-AF2-10 part.
- **Risk:** the shipped GCA strict command has no composition today, so it would refuse to start (E2).
- **Dependencies:** E2, E3; serialization 043-H before 051-B (`package_b_...` file); `*_wiring.py` hotspot (043-B/C).

## B4: supply residuals (051-B/N, FIND-AF2-10 part 2), partly decision-gated

| Item | Current | Required | Gate |
|---|---|---|---|
| D6-09 (A-12) | MISSING. Control off outside production (`NX/tools/plan_context_invocation.py:150-162`), on at `intergrax/tools/providers/rag/service.py:212-223` | One consistent fail-closed rule | no owner (051-K has no ticket) |
| D6-11 | Strip DONE (`intergrax/contracts/agent_run.py:38`); tenant-less resource open (`intergrax/runtime/security/tenant_scope.py:31-32`) | Defined tenant-less rule | E5 |
| D5-12 | Lock token DONE (`runtime/architecture/online_evaluation_registry.py:260-290`) | Oracle test (held out) | none |
| D3-12, D8-14 | DONE (`llm_adapters/governance/quota.py:25-48`, Q-SUP-06) | gate mark | none |
| NT-RW-SUP-11, 12a | held out | add or record why not | Q-SUP |
| EX-D6-01, F-D6-02 | Mechanism DONE (`runtime/security/security_audit_trail.py`); no product caller of `resolve_security_audit_trail_wiring` (`S/security_audit_trail_wiring.py:37`) | Composed on the strict host; tail anchor stated | E4 |
| D1-R017 | PARTIAL. Only a lab in-memory trail (`AD/admin_service.py:180-193,2194-2248`) | Durable sink or stated host duty | E4 |
| EX-D1-03 | Not composed: nothing in product calls `respond_to_emergency_revocation` | Trigger or stated host duty | E3 |
| EX-D1-04 | Code DONE (`admin_service.py:229-262,1785-1945`); read side unverified | verify with a test | none |
| EX-D8-01 | PARTIAL. `NX/artifacts/retention.py:265-324` has no product caller | Composition or responsibility statement | E6 |

- **Write set:** `NX/tools/plan_context_invocation.py`, `NX/artifacts/retention.py`,
  `intergrax/runtime/security/{tenant_scope,security_audit_trail}.py`, `S/security_audit_trail_wiring.py`,
  `S/environment_wiring.py` (composition), `AD/admin_service.py`, the tests below.
- **Test:** `uv run pytest tests/unit/runtime/security/test_rw_supply_audit_trail_tamper_evidence.py tests/unit/runtime/security/test_rw_supply_fail_open_set.py tests/unit/runtime/nexus/test_rw_supply_retention_and_legal_hold.py tests/unit/agent_distribution/test_rw_supply_attestation_and_revocation.py tests/unit/applications/test_rw_supply_residuals_composition.py -q` (last file new)
- **Acceptance:** each row ends as code with a red-first test, or as an Operator decision recorded in ODR. Nothing
  stays silently open.
- **Record repair first** (ticket text, no product code): no recorded answers to Q-SUP-03/05/09/11
  (`PLAN_T-IGX-051-B.md:420-432`) or Q-AB-02/04/06/07 (`PLAN_T-IGX-051-N.md:249-252`), yet GM-AB-1/Q-AB-04
  behaviour is coded (`admin_service.py:229`). GM-AB-06/07 propose T-AF2-RW-SUPPLY-STRICT before freeze
  (DEFER_ALLOWED=no). A4-040 re-decision is not recorded (ODR :60). `T-IGX-051-N.md` holds two copies with
  conflicting status. Proposed id 051-I is already used by A4-007.
- **FRZ:** FIND-AF2-10 remainder. Evidence input for FRZ-SEC-09.
- **Dependencies:** B3; B1 (nexus prompt path); K1-A release of `NX/tools`, `NX/artifacts`.

## B5: tenant residual (051-A, FIND-AF2-09)

DONE in code, only re-run and gate-mark: EX-D4-04 (`runtime/sandbox/hosted_session.py:26-79`,
`S/environment_wiring.py:216-219,481-496`), EX-D8-04 run binding (`NX/artifacts/governed_access.py:107-398`),
EX-D5-05 (`runtime/architecture/online_evaluation_models.py:27-34`), G-12 in process
(`AD/admin_service.py:412-421,686-809`), R-P8-01 with GAP-11 facades (`S/mcp_harness_principal.py:154-222`),
TENANT-X re-pin (`tests/qualification/tenant_x/_replay_x_carrier_reconciliation.py`). R-P8-01 still needs
X-A8-022 and an independent audit.

| Item | Current | Required |
|---|---|---|
| FRZ-TEN-10 | **Code missing.** `tenant_id: str = "default"` in `applications/{dispute_sim,governed_contractor,local_workspace}_application/serving/schemas.py:11` and `applications/attestation_demo/serving/fastapi_router.py:20`; `or "default"` at LKW `serving/fastapi_router.py:57`; also LKW `serving/workspace_routes.py:412`, `S/checkpoint_introspection_routes.py:29`, `intergrax/scaffold/new_application_product.py:782`. `nt_ten_10` (`T/applications/test_nt_ten_red_first_probes.py:53-74`) checks only an observation field | No default tenant on serving paths, proven by an AST detector (none exists) |
| EX-D2-06 (Part H) | PARTIAL vs plan :133-135. `S/memory_provider_admission.py:126-160` refuses only LAB+STRICT+fails-closed, exempts PRODUCT, ignores org memory; `environment_wiring.py:419-423` builds a tenantless SessionManager; the test matches the narrow rule | Plan rule, or a recorded narrowing (E7) |
| Hosted session residue | raw tenant at `environment_wiring.py:306,327-336,419-436` | use the same binding as A, or show it is not tenant-bearing |
| F-D2-11 residue (GAP-07) | `intergrax/rag/retrieval/retrieval_service.py:253` passes no tenant | pass the tenant |
| EX-D8-03, EX-L-02 audit | binding DONE; sink is an in-memory list with no reader (`intergrax/tools/registry/wiring.py:84-94`, `environment_wiring.py:464-468`) | host audit port (Q-TEN-05, E4) |
| TEN-02, TEN-07 | code landed (`check_runtime_event_tenant_propagation.py:13-16`; probe :101-117); matrix text stale | re-run; send matrix refresh to K4 |
| TEN-12 | delta gate and D1-D8 negative map unverified | verify; record the map |
| G-12 cross-process CAS (GAP-02), principal binding (Q-TEN-07), sandbox provider isolation (GAP-05) | open | decision or PROD-Q disposition, no code |

- **Write set:** the TEN-10 files above and their direct callers, `S/{memory_provider_admission,environment_wiring}.py`,
  `retrieval_service.py`, `tools/registry/wiring.py` (only if E4 says compose),
  `T/applications/test_rw_tenant_*.py`, `T/applications/test_nt_ten_red_first_probes.py`, new
  `T/applications/test_rw_tenant_no_default_literal.py`.
- **Test:** `uv run pytest tests/unit/applications/test_rw_tenant_no_default_literal.py tests/unit/applications/test_nt_ten_red_first_probes.py tests/unit/applications/test_rw_tenant_strict_unscoped_memory.py tests/unit/applications/test_rw_tenant_hosted_session_per_tenant.py tests/unit/applications/test_rw_tenant_mcp_client_asserted_tenant.py tests/unit/applications/test_rw_tenant_online_evaluation_observation.py tests/unit/agent_distribution/test_rw_tenant_install_cas.py tests/unit/rag/governance/test_rw_tenant_reindex_hook_scope.py tests/unit/runtime/nexus/test_rw_tenant_artifact_read_binding.py tests/unit/runtime/sandbox/test_rw_tenant_hosted_session_per_tenant.py tests/unit/tools/providers/test_rw_tenant_storage_workspace_keys.py tests/qualification/tenant_x -q`
  Add to the same command the application tests that build the changed request schemas.
- **Acceptance:** the detector was red on current hits and is green after; a request without a tenant is rejected
  or the tenant comes from the authenticated principal; every table row is fixed, verified or dispositioned.
- **FRZ:** FRZ-TEN-10, TEN-02, TEN-07, TEN-12; FIND-AF2-09 (with PT-WF); evidence input for FRZ-SEC-01.
  Matrix :222-233 already shows TEN-01..12 PASS (FREEZE revalidation pending, T-B7-TEN-REVAL), while rw_plan
  still lists 02/07/10 as CODE_FIX. K4 reconciles this.
- **Risk:** removing the default is an API break for lab clients and scaffolded applications.
- **Dependencies:** E4, E7; 043-G and 043-H first; B3 and B4 (`environment_wiring.py`).
  Some 051-A commits predate ticket approval; record that, do not rewrite history.

---

## FRZ-SEC architecture part (all OPEN; matrix :114-123, :449-458)

| Row | Remaining work | Route |
|---|---|---|
| 01 tenant isolation | A/B split (DP-34/39), Operator ruling, PT-D01/D10 qualification | B5 evidence, then K4/W6. DP-34/35 has no register row (ODR :121) |
| 02 secret refs | requalification (PT-D10); register still PARTIAL after D6-R008 removal | K4/W6 |
| 03 raw secrets | NEG-P; the matrix says requalify only, the PDC register says incomplete (`intergrax/core/security/raw_secret_gate.py` exists) | verify first; wiring to K3 |
| 04 auth bypass | architecture part: 043-C NT-SEC-04 (`T/runtime/interactions/test_fc3_inbound_verifier_fail_closed.py`, unit only), 051-A; check DIM16 S2b durability debt | K1-E (043-C). Live profiles excluded |
| 05 sandbox | doc patch plus AW-7C PHYSQ replay (needs authorization); E2B/Modal/Daytona NOT_CLAIMED (ODR :34) | K4, E9 |
| 06 plugin trust | code plus checklist L223 doc patch (OD-AF-18), PT-FC2 | **B3**, doc to K4 |
| 07 bounded claim | doc patch and Operator ruling on "Not established" bounds | K4, Operator |
| 08 data propagation | evidence mapping and qualification | K4 after B1 |
| 09 retention/redaction | matrix: DECISION, owner UNASSIGNED (A7-033), BLOCKS. DW0-10 assigns AF-CLOSE K1-C plus a responsibility statement; matrix update to K4 | **B4**, doc to K4 |
| 10 encryption/residency | doc patch, or N/A with evidence | K4 |

Path B removes only PRD-01/02 and the live parts of PRD-03/08 and SEC-04 (checklist :66, MEP :274-277).
MEP :700 requires zero open or blocked architecture rows.

## To K3 (scripts/.github; authorized once by OP-A item 4)

1. `scripts/gates/check_not_composed_reachability.py:50-52` fails open: any exception prints OK, on a synthetic context.
2. `scripts/gates/check_eval_digest_enforcement.py:57-58` passes with no input.
3. `scripts/gates/check_mvp_promotion_gates.py:16,143-150`: make stage and ticket binding mandatory (follows B2).
4. `check_agent_promotion_eval_gate.py`: planned assertions are missing; its caller has no caller. Gates 1-4 are not wired into CI.
5. Add `ollama` to the ban lists: `scripts/maintenance/check_{agents_no_vendor_sdk_imports,agents_vendor_imports,agent_step_security,integration_vendor_imports}.py` (line 15; the last also lacks openai and anthropic).
6. Wire `check_static_secret_literals.py` (review allowlist :67-80), `check_sandbox_isolation_strength.py` (D6-R007/R010) and `check_dependency_ownership.py`.
7. After verification: D6-R007 text in `scripts/qualification/pdc_x_requirements.py:1522-1534`.
8. FRZ-DEBT-04 inventory gate, if built as a script; possible `rag-guard.yml` change for L-05.

Not mine: KR-07 (K1-D), KR-09 (K3), FRZ-FRZ-10 (K3.1).

## Write-set overlaps

| Path | K1-C | Other claim | Order |
|---|---|---|---|
| `NX/context/{context_engine,ucl_orchestration}.py`, `NX/prompts/websearch_prompt_builder.py` | B1 | **K1-A** (`NX/**`), also `NX/context/degradation_ladder.py` neighbours | K1-A first, then B1 rebases |
| `NX/tools/plan_context_invocation.py`, `NX/artifacts/retention.py` | B4 | **K1-A** | K1-A first |
| `intergrax/contracts/**` (`evaluation_contracts.py`) | B2 | **K1-B**; 043-G/H, 051-D/G | K1-B first |
| `platform_proofs` agents, LKW/GCA/dispute_sim serving, `intergrax/scaffold/` | B2, B5 | **K1-B** only if its typing or boundary fixes reach them | check against the K1-B plan |
| `S/environment_wiring.py` | B3, B4, B5 | 043-A/B/C | 043 first, B3, B4, B5 |
| GCA `package_b_...command.py` | B3 | 043-H | 043-H first |
| `llm_adapters/governance/quota.py` | gate mark only | 051-D | no edit planned |
| `runtime/task/worker_bootstrap.py`, `S/harness_host_runtime.py` | in 051-A/B ticket sets; not edited here | 043-A/G/J | keep it so |
| `intergrax/rag/**` (B5 retrieval), ollama providers | B2 (disposition), B5 | **K1-D**; KR-16 stale RAG tests lack `tenant_id` (owner PT-WB) | B5 states it to K1-D; KR-16 stays there |

No K1-A or K1-B plan file existed when this was written. Overlaps come from the master plan lane definitions and
the K0.4 assignment rules. WORKLIST and the sibling plans must be intersected again before `GO`.
Under K0.4, 043 rows get an `exec_lane` by path, so 043-A/C rows on K1-C paths may be added to this lane.
`rw_plan.ticket_write_sets` is truncated to 80 paths and was not used as an authority.

## Contradictions

C1-C3 are resolved by the orchestrator.

- **C1 (resolved):** FIND-AF2-11 and 051-C belong to K1-C (K1-A as `touches`). Master section 5 listed it in K1-A.
- **C2 (resolved):** DEBT-04 goes to K1-F; K1-C supplies only the digest behaviour. REG-09 stays in K1-C as
  planned; Ollama provider changes follow K1-D and MCP P8.
- **C3 (resolved):** FRZ-TEN-10 belongs to B5. The matrix and rw_plan name 051-A, the 051-A ticket had moved it to
  PT-WF Part JA, and 043-J has no trace of it.
- **C4 (K4, recorded by the orchestrator):** FRZ-CFG-02/06 read PASS and also BLOCKS/CODE_FIX 043-C. Matrix
  :441/:522 cite a removed `ollama` import.

## Operator decisions

Accepted by the Operator on 2026-11-26 ("Accept recommendations").
Record: `.tmp/session/arch-freeze/close/OP-A_RECORD.md`; wording: `DECISIONS_W0.md` in the same folder.

| Id | DW0 | Topic | Decision | Applies to |
|---|---|---|---|---|
| E1 | 05 | Trust classes, `system` role, egress default | only host-authored content in `system`; unclassified = most restrictive, with explicit host classification | B1 |
| E2 | 06 | GCA strict without composed trust | fail closed; document the required host composition | B3 |
| E3 | 07 | Publisher keys, verifier, revocation (plan also listed attested plugin digests) | ports plus refusal only; real values are host duty (PROD-Q, Path B) | B3, B4 |
| E4 | 08 | Durable audit/evidence backend, chain anchor, tenant audit port (Q-TEN-05) | port plus in-repo reference; state the host duty and the truncation limit | B4, B5 (`tools/registry/wiring.py` is now in scope) |
| E5 | 09 | Tenant-less resources | deny unless declared global | B4 |
| E6 | 10 | Retention composition, FRZ-SEC-09 owner | owner is AF-CLOSE K1-C; responsibility statement | B4 |
| E7 | 11 | Part H scope, GAP-02, Q-TEN-02/04/07/10/13 | follow the plan rule if no product host breaks, else ratify the narrow rule with a reason | B5 |
| E8 | 12 | Eval digest call site | research in B2; escalate before adding a call site | B2 |
| E9 | none | AW-7C PHYSQ replay; sandbox provider isolation | out of AF-CLOSE K1-C (forbidden without authorization) | none |
| E10 | 13 | Q-SUP-03/05/09/11, Q-AB-02/04/06/07, A4-040 | **still unanswered:** one batched sitting at OP-C, before B3 and B4 | B3, B4 |

- B3 and B4 do not start before the OP-C sitting. This also holds for D6-09 and D5-12 inside B4.
- OP-A item 4 (one-time authorization): K0.1 gate marks under `tests/`, and K3 tickets touching `scripts/`,
  `.github/` or `tests/`, may get `Approved:` lines from the signing delegate after independent REVIEW_PASS.
  Push, PR and merge to origin stay with the Operator. This covers the "To K3" list. The record does not mention
  gate marks added by K1-C batches; confirm that at `GO`.

## Verification

- Per batch: red-first output, the single pytest command, `igx_gov ticket`, independent review.
- Before `GO`: re-check cited lines at the new HEAD (waves 2 land first) and re-intersect write sets with
  WORKLIST and the sibling plans.
- Lane close: every row of the B1-B5 tables is fixed, verified or has a recorded decision; K3 and K4 hand-offs
  are listed in WORKLIST; `git symbolic-ref HEAD` succeeds. Closing the FINDs is left to the FREEZE acceptance.
