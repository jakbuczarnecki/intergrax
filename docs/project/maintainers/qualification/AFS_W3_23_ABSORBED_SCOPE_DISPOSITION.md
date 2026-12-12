# AFS-W3-23 absorbed scope and residual decision: disposition record

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (AFS-W3-23, section "AFS-W3-23 Absorbed scope and residual decision"; consumed by AFS-G2-01, condition "absorbed scope landed or dispositioned").

First checked at `development` `b0350ca2f`; re-checked after merging `origin/development` `8faedb935` (2026-12-12, range `b0350ca2f..8faedb935`, 12 merged PRs, #1708-#1721). Rows whose cited files changed in that range (R33, R34, R35) were re-read; rows naming Campaign B items (R24, R31, R32, R36, R37) were compared with the refreshed `ECS-S5-27/CAMPAIGN_B_CLOSURE_RECORD.md`. Every commit named below was tested with `git merge-base --is-ancestor <sha> HEAD` and passes. File and line references were read in this tree. No product test was run for this record (documentation only); where a row says "pinned by" a test, the test file and line exist, and the record does not claim a run.

## Status

**AFS-W3-23 is NOT accepted.** 10 rows are NEEDS-DECISION (R06, R22, R26, R36-R42). Each of them needs an Operator ruling that no tracked source gives. This record writes no Operator decision and edits no decision register. The row "OD-AF-10" of `ARCH_FREEZE_OPERATOR_DECISION_REGISTER.md` (line 94) is still `OPEN`; the acceptance "decision row present" is therefore not met either.

This record decides nothing. It sorts each absorbed item by what a tracked source decides.

## Method

- Scope list: spec line 609: ownerless `PT-*` nodes, `T-IGX-078-A`, EC-V7-A residuals, `T-IGX-077-*`, Enterprise Campaign product work, OD-AF-10. The absorption rule is `OD-AF-CLOSE-D2` (register line 104) and `MEP-AF2_v2.1.md` line 945.
- Starting lead: an untracked inventory from state `88602c17a`. It is a lead only; each claim was re-checked, and where the tracked sources differ from it, the tracked sources are used (differences are listed at the end).
- Dispositions: LANDED (code or record merged, ancestor of HEAD); VOID (a tracked source says the item is not executed); SUPERSEDED (a tracked source moved the item to another owner or specification); RESIDUAL (not landed here, a named owner or a plain engineering item exists, no decision blocks it); NEEDS-DECISION (a decision that no tracked source gives blocks the item).
- A name that matches an item (for example `OD-FC3` and ticket 043-C) is not treated as proof of identity unless a tracked source says so (`agent-env/plans/archive/af-close/K1-E.md` lines 128-132 forbids closing the ECF aliases by name match).

## Counts

See the final line of the table section; the numbers are computed from the table rows (`COUNTS` line).

## Disposition table

| ID | Item | Disposition | Evidence (checked in the current tree) |
|---|---|---|---|
| R01 | 66 `PT-*` nodes that have an active AFS owner | SUPERSEDED | `arch_freeze_program/ARCH_FREEZE_NODE_AFS_DISPOSITION.md`: 71 `PT-*` rows = 68 MAPPED + 2 VOID + 1 OPTIONAL; footer line 236 `unmapped 0`. Every owning AFS id was checked against the `#### AFS-...` headings of the delivery specification (0 unknown ids). `tests/unit/qualification/test_arch_freeze_afs_reconciliation.py` pins the mapping. No `PT-*` node is ownerless now; the owner tasks track the work. |
| R02 | `PT-S05` | SUPERSEDED | Register row `AF-SPEC-C1` (`ARCH_FREEZE_OPERATOR_DECISION_REGISTER.md:330`): AFS-W3G-03 and AFS-W4E-02 are WITHDRAWN; spec lines 659-664 and 823-824. `PT-S06` keeps active owners (AFS-W3G-04, AFS-W4E-03) and is in R01. |
| R03 | `PT-T01` (T-IGX-065-A, W-21) | LANDED | PR #886, merge `19a1ca9db` (ancestor); node ledger line 344; disposition row maps it to AFS-W2-09. Open residual of the same ticket: R06. |
| R04 | `PT-Q10`, `PT-WE` | VOID | Disposition table lines 62 and 86 (X-4 VOID nodes, no AFS task). |
| R05 | `PT-S07` | RESIDUAL | Disposition table line 75: X-5 optional, executed only if chosen, never blocks CLOSED; carried by AFS-W2-10. |
| R06 | `PT-T01` residual NT-04b and NT-07 (Q-T01-01, detector scope A2-027/A2-049) | NEEDS-DECISION | `governance/tickets/T-IGX-065-A.md:72`: "Q-T01-01 is Operator-only (fixer ticket or accepted residual)"; owner ticket T-IGX-051-J has no file. Cases: `tests/unit/campaign_b/_pt_t01_matrix.py:57,85,214,217`. See D-07. |
| R07 | `T-IGX-078-A` | LANDED | `aabd3925c` (ancestor); node ledger line 293 (`LANDED`); `governance/tickets/T-IGX-078-A.md`. Disposition table line 234 maps it to AFS-W3-23. It is a documentation ticket; its result is the K0.3 bookkeeping merge. |
| R08 | `T-IGX-077-A` seam ledger missing-seam gate | LANDED | `8692e7779`, `68af23402` (ancestors); `scripts/maintenance/seam_ledger_lib.py:19,23,391` (`MISSING_SEAM`, product roots scan); `tests/unit/architecture/test_seam_ledger_gate.py` and `tests/unit/architecture/test_g01_seam_ledger_closed_world.py` exist. |
| R09 | `T-IGX-077-B` closed-world unknown dependency and CW-12 baseline | LANDED | `e419b4d5b` (ancestor); `testing_support/change_safety/discovery/closed_world.py:472` (`UNKNOWN_IN_UNIVERSE_IMPORT`); `tests/unit/architecture/test_closed_world_tier_gate.py`. |
| R10 | `T-IGX-077-C` resume classification is not a directory prefix | LANDED | `1c0b12035` (ancestor); `tests/qualification/trace_x/_trace_x_p6_restart_resume_classification.py:16,296-322` (`G_UNCLEAR` for a file outside the inventory); `test_trace_x_p6_restart_resume_directory_prefix.py`. |
| R11 | EC-V7-A A01 (seam ledger) | LANDED | Same code as R08 (`agent-env/plans/ec-v7-a-product-completion.md:11-20` named the ticket gap; the tickets 077-A..C closed it with Operator acceptance dated 2026-11-26 in the ticket text). |
| R12 | EC-V7-A A02 (closed world) | LANDED | Same code as R09. |
| R13 | EC-V7-A A03 (dynamic import allowlist) | LANDED | Plan line 33 (`VERIFIED_EXISTING_AND_QUALIFIED`); `a766d2a7d` (ancestor); `intergrax/applications/_shared/wiring.py:76`; test `tests/unit/applications/test_a4007_caller_import_refusal.py` exists. |
| R14 | A03 residual callers (`load_agent_class`, certification resolver) | LANDED | `wiring.py:645-660`: `load_agent_class` always fails closed with registered prefixes; `agent_certification_wiring.py` has no direct `import_module`/`importlib` call (grep). |
| R15 | EC-V7-A A04 (Human Decision Store, T-IGX-043-N) | LANDED | `3e7bb5773`, `08efdc7d6` (ancestors); `tests/unit/applications/_shared/test_fc1_harness_strict_persistence_wiring.py` exists. |
| R16 | EC-V7-A A05 EX-D1-07 durable CAS comparison | LANDED | `7ff094a24` (ancestor); `tests/unit/applications/test_rw_recovery_durable_cas_projection.py:59` (`test_rw_rec_05_lifecycle_and_bindings_are_compared`). |
| R17 | A05 residual: enqueue sites without producer identity | LANDED | PR #1034, `2f24e3782` (ancestor); `tests/unit/queueing/test_rw_recovery_producer_identity.py` exists. |
| R18 | A05 residual: Part E reconciler composition | LANDED | PR #1514, `d29c8335c` (ancestor); `AFS_W3_11_RECOVERY_RECORD.md` lines 11-53 (`uncertain_reconciler` composed in `wiring.py`, red-first). |
| R19 | EC-V7-A A06 independent slice (PT-WF G-09, F01-F04) | LANDED | `2c6d7af1a` (ancestor); `tests/unit/applications/test_harness_evaluation_wiring.py`, `tests/unit/debug/test_wf_debug_tenant_authority.py`, `tests/unit/experiments/test_experiment_workflow.py`. |
| R20 | A06 E3 (`intergrax/compat/langchain/documents.py`) | LANDED | `4179af496` (ancestor); `tests/unit/compat/langchain/test_wf_campaign_b_tenant_bridge.py`. |
| R21 | A06 E4 (`experiments/store.py`, `debug/router.py`, `experiments/workflow.py`) | LANDED | `4179af496`, `92f284869` (ancestors). |
| R22 | A06 E2 (`intergrax/runtime/execution/runtime.py`) | NEEDS-DECISION | Plan line 69 and `continuation/WF_E2_E4_STATUS.md`: E2 needs a named Campaign B-1 fail-closed violation. No tracked source names one (`AFS_W2_09_TENANT_CAMPAIGN_B_RECORD.md` has no E2 finding). Only a regression anchor exists: `tests/unit/runtime/execution/test_execution_runtime.py:162`. Nothing tracked says VOID. See D-08. |
| R23 | EC-V7-A A07 (Enterprise Audit Engine, T-IGX-043-I) | LANDED | `1eeb79164`, `bbfb0b957` (ancestors), PR #1000 `0a88d8119`; four `test_wd_*` files under `tests/qualification/ent_audit_x/unit/`; `AFS_W3_21_QUALITY_GATE_CLOSURE.md:124-127` (I1-I4 MET). |
| R24 | A07 residual: Part E manifest and baseline consumers (plan line 81) | RESIDUAL | The plan assigns them to "EC-V7-B", which has no tracked specification (only `ec-v6-ec02-closure.md`, `ec-v7-a-product-completion.md`, `ec-v7-a-r2-gap-closure.md` mention it). The full ENT-AUDIT run is open work of ECS-S5-27 (`enterprise_campaign/HANDOVER_2026-12-12.md` row O-5, A5-015). Owner to name: ECS-S5-27. Re-checked at `8faedb935`: the refreshed Campaign B record keeps the full ENT-AUDIT run open as EQOA-A5-015 (Operator starts it; successor ECS-S6-01, `CAMPAIGN_B_CLOSURE_RECORD.md:61,117`). The Part E consumers remain unowned by any tracked specification. |
| R25 | ECF Group B tickets: FC-3 (T-IGX-043-C), T-IGX-043-N | LANDED | `K1-E.md:25,33` ("landed, unqualified"); `tests/unit/integrations/providers/llm_guardrail/test_fc3_guardrail_fail_closed.py` and four more `test_fc3_*` files exist; 043-N is R15. T-IGX-043-H Part G is the A4-040 question (D-02). |
| R26 | ECF Group B aliases `OD-FC3`, `OD-FC1R`, `OD-SERVE`, `OD-DYN`, `OD-REC-E`, `OD-ENQ` | NEEDS-DECISION | `agent-env/plans/archive/af-close/K0.4.md:16` and `K1-E.md:34,128-132`: item texts are not on disk; the candidate mappings (FC3 to E-03, FC1R to E-13, SERVE to E-08) are by name only; DYN has none; REC-E and ENQ have no mapping. "Do not close them by name match." The earlier inventory called FC3/FC1R LANDED and DYN SUPERSEDED: not supported by a tracked source. See D-09. |
| R27 | `OD-A4-003-CI` (EQOA-A4-003, intergrax must not import applications) | LANDED | `.github/workflows/boundary-gates.yml:42-43` runs `scripts/maintenance/check_intergrax_no_applications_imports.py` (file exists); `eqo_closure/x/EQO_X_HEAD_REBASELINE_SUMMARY.md:70` (`OD-A4-003-CI=A`); AFS-W3G-09 removed the Tier-0 imports (`b7b6dce70`). |
| R28 | EQOA-A6-001, A6-003, A6-004, A6-005, A6-006, A6-007, A6-008 (the "OD-A6" items) | LANDED | A6-001 and A6-006: `f5da6ac62` / merge `0251c639b` (ancestors), `AFS_W2_02_DOC_BATCH_CLOSURE_RECORD.md:208`. A6-003, 004, 005, 007, 008: `AFS_W3_21_QUALITY_GATE_CLOSURE.md:124-127`. The name `OD-A6-001..006` is not a decision id in any tracked source; these are EQOA findings. |
| R29 | EQOA-A6-002 | SUPERSEDED | Listed in `ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md:1332` (task ECS-S3-06); the ECS specification owns it. |
| R30 | `OD-DP54` standalone ECAP executable (T-IGX-052-E) | LANDED | Register row "DP-54 (assigned)" (line 69); PR #993, merge `84d8b7e27` (ancestor); review record `896d2cc96`. |
| R31 | Enterprise Campaign merged product change: strict serving trust requires `publisher_keys` (ECS-S5-13-RES) | LANDED | PR #1692, `ab8f14013` (ancestor); `HANDOVER_2026-12-12.md` section 1. The other merged ECS PRs of that table (#1681, #1670, #1661, #1687, #1686, #1702, #1668) are records or test changes; all merge commits are ancestors. |
| R32 | Enterprise Campaign work not done (22 items, owner decisions O-1..O-6, PRs #1693 #1679 #1657) | SUPERSEDED | Own specification `ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md` and goal `enterprise-campaign`; handover sections 2-4. Not absorbed into the freeze by any tracked source. The product defects found in it (R33-R35) were repaired by merged PRs #1714, #1708, #1715, #1717 and #1709; PRs #1693, #1679 and #1657 are merged (`121b20632`, `becd3238e`, `7a0a44e65`). |
| R33 | ECS-S2-01-RP2: unclassified persistence append at `intergrax/skills/host_lifecycle.py:66` (11 of 243 compat-x tests red on `development` per the PR #1693 verdict) | LANDED | PR #1714, `d2e2a6797` (ancestor). The product append at `host_lifecycle.py:66` (`self.trail.append(`) is unchanged; the gate now classifies it: `tests/qualification/compat_x/_compat_x_event_evolution_inventory.py:125` (enum `SKILL_HOST_LIFECYCLE_EVIDENCE_SINK`), `:134` (in `_NON_EVENT_APPEND_EVIDENCE`), `:625-634` (rule bound to path suffix `skills/host_lifecycle.py`, qualname `record`, callee `self.trail.append`). Pinned by `tests/qualification/compat_x/test_compat_x_event_evolution_ecs_s2_01_f1_skill_lifecycle_site.py` (new, 65 lines) and one line in `test_compat_x_event_evolution_r3_p0_gates.py`. The classification is by exact site, not a wildcard. Not re-run here. |
| R34 | `NexusLoop` builds planner and retry engine without the production posture of its router | LANDED | PR #1708 `6ea648946`, follow-ups #1715 `933af5845` (handoff) and #1717 `8120018b3` (host planner); all ancestors. `intergrax/runtime/nexus/nexus_loop.py:415` (`TaskPlanner(production_mode=production_mode)`), `:418-423` (`RetryEngine(..., production_mode=production_mode)`); `retry_engine.py:41-50,157,164` (routable candidates only in production); `planning/task_planner.py:54-61` plus capability and fallback filtering; `handoff/coordinator.py:40-46,83-94` (refuses a non-routable target, capability lookup posture-aware); `runtime/execution/host_orchestration_planner_classifier_wiring.py:66` (`production_mode=spec.production_mode`, fed by `contracts/host_orchestration_environment.py` and `applications/_shared/host_orchestration_environment_resolution.py`, STRICT mode). Pinned by `tests/unit/runtime/nexus/test_ecs_x_posture_planner_retry_selection.py`, `tests/unit/runtime/nexus/handoff/test_ecs_x_posture_handoff.py`, `tests/unit/applications/test_ecs_x_posture_host_planner.py`. Not re-run here. |
| R35 | DSN with password passed in process arguments | LANDED | PR #1709 `4a143eb83` (ancestor). `tests/qualification/dist_scale_x/_worker_dsn.py` (`worker_env`, `require_worker_dsn`: the DSN travels in the environment); `wl_03_hot_key_contention.py:71` (`env=worker_env(dsn)`) and the other spawners (`wl_02`, `wl_05`, `wl_07`, `p2/p3/p4` workers, `p4_physical_*`) were changed; `"--dsn"` no longer appears in `tests/qualification/dist_scale_x` outside the guard test. Pinned by `test_dist_scale_x_worker_dsn_not_in_argv.py` (spawn argv check, AST scan for `--dsn`, fail-closed without DSN). Test support only. Not re-run here. |
| R36 | `OD-031` = A4-031 = EDER-F-0140: fail closed when the UAEP path has no context engine or LLM adapter | NEEDS-DECISION | `intergrax/runtime/nexus/uaep/uaep_executor.py:373` (`if self._context_engine is not None and self._llm_adapter is not None:` with no `else`); `enterprise_campaign/ECS-S5-17/DISPOSITION.md:13` (exact blocker "Operator decision OD-031"). `EDER_TRIAGE_OPERATOR_LIST.md:17` only recommends. No tracked decision. See D-01. |
| R37 | A4-040 direct `uvicorn.run` | NEEDS-DECISION | Register line 66: decided "out of scope now", re-decision after the RW-SUPPLY report; `ECS-S5-14/EVIDENCE.md:30-32`: no A4-040 disposition recorded (decision D-3 missing); `EDER_TRIAGE_OPERATOR_LIST.md:18` (EDER-F-0149, BLOCKS, rule D-3 per entrypoint class). See D-02. |
| R38 | W-10 (EX-D8-01) artifact retention in the shipped hosts | NEEDS-DECISION | Node ledger line 375 (`OPEN (LKW MET)`): only `legal_application/host/retention_wiring.py` and `local_workspace_application/host/artifact_retention.py` compose retention (grep over `applications/` and `intergrax/applications/`). Scope of "shipped composition" is "an Operator or plan decision" (same row). See D-03. |
| R39 | Retention period of evidence (AF-PKG-D7) | NEEDS-DECISION | Register line 353: "The retention period is not decided". See D-04. |
| R40 | `OD-AF-10` residuals left after the RW train, with FIND-AF2-14 (claimed missing features, DS-EXC, DP-30) and `EDER-D-0125` | NEEDS-DECISION | Register line 94 (`OPEN`); `ARCH_FREEZE_CLOSED_WORLD_GAP_REGISTER.md:49`; `ARCH_FREEZE_W2_04_CLOSED_WORLD_BND03_TYP_RECORD.md:109`; `EDER_INDEPENDENT_VERIFICATION_RECORD_AFS_W2_03_B.md:279`; code `intergrax/applications/contracts/environment_profile/sub_profiles.py:517`. See D-05. |
| R41 | Q-WF-15: JG-5b (ERL tenant scope for `provider_invocation`, `admission_boundary`) stays conditional; NT-15e | NEEDS-DECISION | `RW_PLAN_v21.md:1191`; `T-IGX-065-A.md:73` ("not decided"); `AFS_W3_20_REGRESSION_GATES_RECORD.md:46`; case `_pt_t01_matrix.py:178,226`. See D-06. |
| R42 | D03: three audit files held back by the scan | NEEDS-DECISION | `AFS_W2_02_DOC_BATCH_CLOSURE_RECORD.md:21,32,49` ("Operator decisions, neither is recorded as made"). See D-10. |
| R43 | W-09 (051-N, EX-D1-02): the reference launcher admits `NOT_COMPOSED` | LANDED | Fixed by `ad4d42fa3` (#1342, ancestor): `intergrax/applications/_shared/reference_production_lifecycle.py:198` sets `require_composed_trust_admission=True`; pinned by `tests/unit/applications/test_reference_launcher_trust_admission_enforced.py`. The node ledger row (line 374) was stale and is corrected. |
| R44 | W-19 (051-A): `test_lkw_workspace_tenant_is_never_defaulted` failing | LANDED | Fixed by `d60873e9b` (#1343, ancestor): `applications/local_workspace_application/serving/tenant_authority.py:58-69` returns 400 `tenant_id_required` when the scope has no app; pinned by `tests/unit/applications/test_serving_defaults_tenant_fail_closed.py:112,121`. Not re-run here. Ledger row (line 376) corrected for item (1) only; its items (2) and (4) stay unchecked. |

COUNTS: LANDED 27, VOID 1, SUPERSEDED 4, RESIDUAL 2, NEEDS-DECISION 10 (44 rows; R01 stands for 66 nodes and R04 for 2 nodes).

## Decisions needed

None of these is decided by a tracked source. Each lists options, a recommendation, the consequence, the cost and the code location. "Cost" is the work the chosen option adds.

**D-01 OD-031 (row R36): fail closed without a context engine or an LLM adapter.**
- Location: `intergrax/runtime/nexus/uaep/uaep_executor.py:373` (the `if` has no `else`; `__init__` takes both as optional at lines 194-195). Related: `NexusLoop` already refuses the same case in `production_mode` (`nexus_loop.py:390-394`).
- Options: (a) add an `else` branch that raises `UAEPBlockedError` for a strict or production posture and keeps the skip for a laboratory posture; (b) raise always; (c) accept the skip as a documented limitation.
- Recommendation: (a). It matches `NexusLoop` and the preregistered oracle of ECS-S5-17.
- Consequence: (a)/(b) close A4-031, EDER-F-0140 and the ECS-S5-17 blocker; callers that build the executor without both objects start to fail in the strict posture. (c) leaves a silent skip of canonical context assembly.
- Cost: one branch and about 4 negative tests (unset engine, unset adapter, both, laboratory posture).

**D-02 A4-040 direct `uvicorn.run` (row R37).**
- Location in the tree: `applications/attestation_demo/host/main.py:19`, `applications/intergrax_assistant_application/host/main.py:19`, `applications/lab_application/host/main.py:22`, `applications/poc_template_application/host/main.py:19`, `intergrax/applications/harness/app.py:217`, `intergrax/applications/harness/external_project/app.py:31`, `intergrax/cli/run.py:43`, `intergrax/scaffold/new_application.py:694`. The hosted pattern exists at `intergrax/applications/_shared/hosted_asgi_serving.py:69-78`. The register says "seven applications"; the tree has eight direct sites, so the count must be restated by whoever decides.
- Options: (a) keep "out of scope" and write the exception with its forgone invariants into the freeze documents; (b) per entrypoint class (EDER-F-0149): strict-production paths adopt `run_hosted_application`, development and example serving stays a documented limitation, plus a count gate; (c) convert all.
- Recommendation: (b).
- Consequence: (a) leaves EDER-F-0149 (BLOCKS) open and contradicts the register's "re-decided after RW-SUPPLY"; (b) closes both with a bounded change; (c) changes example and scaffold behaviour.
- Cost: (b) about four host files plus one gate test and a freeze-document exception; (a) one document paragraph.

**D-03 W-10 retention scope (row R38).**
- Location: the hosts without retention composition: `applications/attestation_demo`, `dispute_sim_application`, `governed_contractor_application`, `intergrax_assistant_application`, `lab_application`, `poc_template_application`, `research_application` (host packages) and the scaffold `intergrax/scaffold/new_application.py`. Model: `applications/legal_application/host/retention_wiring.py`.
- Options: (a) only the two hosts that compose it are "shipped composition"; the other hosts are declared out of scope in the freeze documents; (b) compose in every host; (c) compose in the strict-production hosts only.
- Recommendation: (c) combined with D-04.
- Consequence: (a) closes W-10 by wording; (b) is the widest change; (c) ties the claim to the hosts that can run strict.
- Cost: (a) one document row; (b)/(c) one wiring module per host plus its test.

**D-04 Retention period (row R39).** Location: no code; register line 353. Options: set a period (for example the period of the audit regime that applies); keep "no automatic deletion until set". Recommendation: keep the current rule and name an owner and a date. Consequence: an unset period keeps D06 and W-10 open as documentation. Cost: one register row.

**D-05 OD-AF-10 residual package (row R40).** Location: register line 94; `sub_profiles.py:517` (`business_agents_deploy_enabled` in the generic `HostDeploymentProfile`, EDER-D-0125; also `presets.py:393`, `business_agent_deploy_wiring.py:35`, and the pin `tests/qualification/pdc_x/d4/test_d4_no_product_vocabulary.py:46,73`); FIND-AF2-14 (claimed missing features, DP-30); the UPGRADE exception of `Q-RW-19` (register line 58, already decided). Options: (a) accept the listed residuals as freeze exceptions with a reopen condition each; (b) implement them before G2; (c) split: move `business_agents_deploy_enabled` to an application profile (engineering), accept the rest. Recommendation: (c). Consequence: (a) the freeze states what is absent; (b) delays G2; (c) removes a product-vocabulary leak. The register row stays OPEN until the Operator writes it. Cost: (c) one field move, three call sites and the D4 test change; the rest is documentation.

**D-06 Q-WF-15 (row R41).** Location: NT-15e (`tests/unit/campaign_b/_pt_t01_matrix.py:178,226`); the ERL scope for `provider_invocation` and `admission_boundary` (no product edit exists). Options: (a) keep JG-5b conditional and record it as a freeze residual with a reopen condition; (b) build it. Recommendation: (a). Consequence: NT-15e stays HELD_OUT. Cost: one document row.

**D-07 Q-T01-01 (row R06).** Location: `tests/qualification/tenant_x/_r1_silent_substitution.py` (NT-04b) and `tests/qualification/trace_x/_trace_x_p6_restart_resume_classification.py:296-322` (NT-07, A2-049). Options: (a) open a fixer ticket; (b) accept the residual (detector scope). Recommendation: (b) with the known miss written down, because R10 already closed the directory-prefix path. Consequence: (a) widens PT-T01's write set. Cost: (a) a ticket and two detector changes; (b) a record row.

**D-08 E2 (row R22).** Location: `intergrax/runtime/execution/runtime.py`; anchor `tests/unit/runtime/execution/test_execution_runtime.py:162`. Options: (a) declare E2 VOID (no violation named by Campaign B); (b) accept as a residual with the reopen condition "a campaign finding names a `runtime.py` violation". Recommendation: (b). Consequence: (a) closes A06 completely; (b) keeps one named open item. Cost: one document row.

**D-09 ECF Group B aliases (row R26).** Location: none (names without text). Options: (a) the Operator supplies the item text and digest; (b) close them by a decision that names the tickets that carry the content (043-C, 043-N, 043-H) and declares DYN, REC-E and ENQ void aliases. Recommendation: (b). Consequence: without it the K1-E rule keeps six names open. Cost: one decision row.

**D-10 D03 (row R42).** Location: `AFS_W2_02_DOC_BATCH_CLOSURE_RECORD.md:34-49`; the three files are not in the repository. Options: close D03 with the 29 published files, or supply copies that match the digests plus a release ruling on two identifier kinds. Recommendation: close with 29 and record the three digests as lost. Consequence: AFS-W5-03 depends on D03 (record line 32). Cost: one decision row.

Outside the scope list but found: `EDER_INDEPENDENT_VERIFICATION_RECORD_AFS_W2_03_C.md:746` says four EDER rows (D-0296, D-0325, D-0327, D-0380) need an Operator record and that AFS-W3-23 is the nearest task, whose written scope does not list them. They are not rows here; the owner assignment is itself an Operator choice.

## Engineering work found

None open. The three items found at `b0350ca2f` (E-1 skill host lifecycle append, E-2 production posture of planner and retry engine, E-3 DSN in worker argv) were repaired by PRs #1714, #1708/#1715/#1717 and #1709 and are rows R33-R35 (LANDED, with file:line). The two RESIDUAL rows (R05, R24) carry named owners and are not plain engineering work blocked by nothing: R05 is optional by its own source, R24 has no specification that owns it.

## Items named by the lead but not found in a tracked source

"PDC H-1" and "EVOL-X B4 H-2" appear only in the untracked inventory. A search of `docs/`, `governance/` and `agent-env/` finds no such finding id (the only `H-1` hit is the unrelated plan finding `PLAN_T-IGX-051-N.md:287`). They are not in the specification's scope list, so they are not rows. If they exist, their source document must be named. "ECS blockers" are the owner decisions O-1..O-6 and the open items of the Enterprise Campaign handover (row R32); the ECS specification owns them. "Ledger rows after 2026-12-09": the node ledger ends at the section of 2026-12-09 (pin `18068071f`); two of its rows (W-09, W-19) were overtaken by later merges (R43, R44) and are corrected.

## Documents corrected

Both are ordinary paths (not in `governance/merge_policy/protected_paths.yaml`; no digest or test refers to them):

- `arch_freeze_program/ARCH_FREEZE_NODE_LEDGER.md` lines 374 (W-09) and 376 (W-19): a dated correction was appended; the 2026-12-09 text is kept as history.
- `arch_freeze_program/continuation/WF_E2_E4_STATUS.md`: a correction note at the top (E3 and E4 landed; E2 open, see R22).

## Differences from the lead

- LANDED in the lead, not supported: `OD-FC3`/`OD-FC1R` (R26), "`OD-A6-001..006` (f5da6ac62)" (only A6-001 and A6-006 come from that commit; R28), A06 E2 "VOID (inferred)" (R22).
- SUPERSEDED in the lead, not supported: `OD-DYN` (R26); `ECS-*` is superseded only as an own specification (R32).
- Confirmed: T-IGX-078-A, 077-A/B/C, EC-V7-A A01-A05 and A07, PT-T01, OD-A4-003-CI, OD-DP54, OD-031 open, A4-040, W-10, FIND-AF2-14, Q-T01-01, Q-WF-15, D03; the 213 mapped nodes (68 of the 71 `PT-*` nodes).

