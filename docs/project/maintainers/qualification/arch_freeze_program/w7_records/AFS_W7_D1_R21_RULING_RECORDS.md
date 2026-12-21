# AFS-W7-05 D1: R21a, R21b, R21f, R21g, R21h records

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (AFS-W7-05).
Item: AFS-W7-05 (package D1). Subject: M3'''' = `62568be1ca2cd33e0d5365ce842372a41a72ce04`.

## Status of this record

This record writes down what is ruled and where. It marks no FRZ row PASS and claims no qualification status. Rulings are
in `operator_decisions/OD-AF-29-W7-R21-HELD-PATH-FIXPACK-2026-12-19.md` (R21a..R21h, option (a) each). Rows that still lack
evidence keep their gap, written as `OPEN - <class>` with what closes it. Publication of this record is not evidence.

Evidence base for the local runs cited below: `.tmp/proof/w7-05/m3pppp-evidence/` (not committed). Executed tree `2299d6c0`; it
differs from M3'''' `62568be1` only in `tests/unit/governance/test_claude_surface_unchanged.py` (`CLASSIFICATION.md` of that
folder), which none of the cited runs collects.

## R21a - A4-024 / A4-030 / PDC-D2-R012 (rows FRZ-STA-02, FRZ-STA-06, FRZ-CFG-04, FRZ-CFG-07)

- Ruled (OD-AF-29 R21a): A4-024 and A4-030 are closed by the landed fixes. The non-production ambient read is ratified as
  documented laboratory selection that is never read when `production_mode=True`. PDC-D2-R012 (CE-02 NOT ENTERED) is outside
  FRZ-STA-06 and is carried by FRZ-DEBT-04 (R14) and DP-38 (as ruled; the R14 list holds no CE-02 entry, see `AFS_W7_05_CE02_CLOSURE_RECORD.md` section 3).
- The two ratified reads, at M3'''':
  - `intergrax/runtime/task_memory/store.py:79` (`os.environ.get(ENV_TASK_MEMORY_DB, ...)` in `resolve_task_memory_persistence`).
  - `intergrax/runtime/events/store.py:90` (`os.environ.get(ENV_RUNTIME_EVENTS_DB, ...)` in `resolve_runtime_event_persistence`).
  - Both sit behind the guard `db_path is None and not os.environ.get(...)`; the text at `store.py:77` and `:88` states "the
    ambient environment variable is not read" on the production path.
  - Both are classified `FALLBACK`, 1 access each, in `tests/qualification/config_x/test_config_x_runtime_ambient_env_gate.py`
    (`_CLASSIFIED`).
- Evidence present at M3'''': P8c_fc1 (A4-024 production posture), 35 passed. The row-level closure is E-class and is not
  claimed here.
- OPEN - E: `tests/qualification/config_x` (the gate above and the CFG-04/07 nodes) is not in any recorded M3'''' run. It is
  closed by one CONFIG-X run at the final pin (M3^5).

## R21b - A4-025 ambient environment reads (rows FRZ-CFG-01, FRZ-CFG-07, FRZ-CFG-08)

- Ruled (OD-AF-29 R21b): accept the classified inventory as evidence, with a D record that tags each read (typed-profile
  mirror / lab-only / diagnostic); the gate stays a ratchet. The recommendation carried the proviso "provided the record shows
  no read is a provider/vendor/model selector (those are gated by CONFIG-X FC-3)".
- Inventory at M3'''' (counted by loading the gate module): `_CLASSIFIED` has 26 site entries with 31 declared accesses; the
  discovery scan of `intergrax/runtime/` finds 33 accesses. The difference is two reads that are in code but not in
  `_CLASSIFIED` (rows 32-33 below). Update at `112a1eb9` (AFS-W7-05): both readers are now classified INJECTABLE in
  `tests/qualification/config_x/test_config_x_runtime_ambient_env_gate.py:28,33`. OPEN - E: the CONFIG-X run at final M3 has to confirm the gate
  holds; the run at `112a1eb9` is candidate evidence, not final M3 evidence. OD-AF-29 quotes 33 reads; that is the discovery figure. This record tags all 33.
- Gate classes (from the gate file): FALLBACK (explicit argument wins, environment when absent), INJECTABLE (whole mapping can
  be passed, `os.environ` default), AMBIENT (no argument replaces the value), PROOF (token-optimization proof tooling).
- Tag vocabulary below: `mirror` = typed-profile mirror (an explicit argument or an injected mapping overrides the read);
  `lab-only` = laboratory selection ratified by R21a; `diagnostic` = observability, proof or ops tooling that selects no runtime
  behaviour; `UNTAGGED` = does not fit the three R21b tags (an AMBIENT operational input).
- `Selector` states whether the read chooses a provider, vendor, model or backend. `no` = it does not. `backend` = it chooses a
  non-LLM backend or channel. The R21b proviso names provider, vendor and model selectors only; whether a `backend` read falls
  under it is not decided here.

| # | File under `intergrax/runtime/` | Function | Variable | Gate class | n | R21b tag | Selector |
|---|---|---|---|---|---|---|---|
| 1 | `architecture/release_cycle_tracker.py` | `resolve_release_cycle_count` | `W_OPS_RELEASE_CYCLES` | AMBIENT | 1 | diagnostic | no |
| 2 | `attestation/host_attestation.py` | `resolve_host_attestation_sealer_from_env` | `INTERGRAX_EBE_HOST_SIGNING_KEY` | INJECTABLE | 1 | mirror (`environ=` parameter; demo seed only with `lab_demo_seed_opt_in=True`, PDC-D6-R027) | no |
| 3 | `capacity/production_adapters.py` | `resolve_kubernetes_backend` | `INTERGRAX_KUBERNETES_URL` | AMBIENT | 1 | UNTAGGED (URL set: live REST client; unset: `CapacityBackendNotConfiguredError` unless `CI_DETERMINISTIC` posture) | backend |
| 4 | `capacity/prometheus_bridge.py` | `query_gauge` | `INTERGRAX_PROMETHEUS_URL` | AMBIENT | 1 | UNTAGGED (endpoint URL) | no |
| 5 | `events/store.py` | `resolve_runtime_event_persistence` | `ENV_RUNTIME_EVENTS_DB` | FALLBACK | 1 | lab-only (R21a) | no |
| 6 | `external_operations/worker_execution_ownership_revocation_trust.py` | `resolve_worker_execution_revocation_trust_from_environment` | `INTERGRAX_WORKER_EXECUTION_REVOCATION_MAC_KEY` | AMBIENT | 1 | UNTAGGED (MAC key material) | no |
| 7 | `interactions/factory.py` | `resolve_interaction_settings` | `INTERGRAX_INTERACTION_SURFACE` | FALLBACK | 1 | mirror (`surface=` parameter) | backend |
| 8 | `interactions/verification/factory.py` | `resolve_inbound_verifier_settings` | `INTERGRAX_INBOUND_VERIFIER` | FALLBACK | 1 | mirror (`mode=` parameter; `lab_opt_in` fallback) | backend |
| 9 | `interactions/verification/slack_signature.py` | `_env_truthy` | `INTERGRAX_SLACK_VERIFY_SIGNATURE` | AMBIENT | 1 | UNTAGGED (verification toggle) | no |
| 10 | `interactions/verification/slack_signature.py` | `resolve_slack_signing_secret` | `INTERGRAX_SLACK_SIGNING_SECRET` | FALLBACK | 1 | mirror (`explicit` argument) | no |
| 11 | `interactions/verification/teams_signature.py` | `_env_truthy` | `INTERGRAX_TEAMS_VERIFY_SIGNATURE` | AMBIENT | 1 | UNTAGGED (verification toggle) | no |
| 12 | `interactions/verification/teams_signature.py` | `resolve_teams_security_token` | `INTERGRAX_TEAMS_SECURITY_TOKEN` | FALLBACK | 1 | mirror (`explicit` argument) | no |
| 13 | `long_running/recurrence_source.py` | `resolve_host_recurrence_rules` | `ENV_SCHEDULER_RECURRENCE_RULES_FILE` | INJECTABLE | 1 | mirror (`explicit` rules and `environ=`) | no |
| 14 | `long_running/wiring.py` | `_poll_interval_seconds` | `ENV_SCHEDULER_POLL_SECONDS` | FALLBACK | 1 | mirror (default when unset) | no |
| 15-18 | `notifications/backend_contract.py` | `resolve_notification_settings` | `INTERGRAX_NOTIFICATION_BACKEND`, `INTERGRAX_WEBHOOK_URL`, `INTERGRAX_SLACK_WEBHOOK_URL`, `INTERGRAX_TEAMS_WEBHOOK_URL` | FALLBACK | 4 | mirror (`backend=`, `*_webhook_url=` parameters; unset backend raises without `lab_opt_in`) | backend (notification backend) |
| 19-21 | `notifications/factory.py` | `resolve_notification_adapter` | `INTERGRAX_WEBHOOK_URL`, `INTERGRAX_SLACK_WEBHOOK_URL`, `INTERGRAX_TEAMS_WEBHOOK_URL` | AMBIENT | 3 | UNTAGGED (read when `settings` is None; the backend itself arrives as an argument) | no |
| 22 | `observability/composition.py` | `resolve_revision_ordering_db_path` | `INTERGRAX_REVISION_ORDERING_DB` | FALLBACK | 1 | mirror | no |
| 23 | `observability/context_counters.py` | `context_metrics_enabled` | `INTERGRAX_CONTEXT_METRICS` | AMBIENT | 1 | diagnostic | no |
| 24 | `observability/export_bridge.py` | `is_journal_export_enabled` | `INTERGRAX_EXPORT_JOURNAL` | AMBIENT | 1 | diagnostic | no |
| 25 | `sandbox/manager.py` | `resolve_sandbox_root` | `INTERGRAX_SANDBOX_ROOT` | FALLBACK | 1 | mirror | no |
| 26 | `task_memory/store.py` | `resolve_task_memory_persistence` | `ENV_TASK_MEMORY_DB` | FALLBACK | 1 | lab-only (R21a) | no |
| 27 | `token_optimization/proofs/config.py` | `load_universal_token_optimization_proof_config` | variable named by `adapter.api_key_env` | PROOF | 1 | diagnostic (proof tooling, only in `live_adapter` run mode) | no |
| 28 | `token_optimization/proofs/runner.py` | `_compose` | variable named by `config.adapter.api_key_env` | PROOF | 1 | diagnostic | no |
| 29 | `token_optimization/proofs/vllm_prefix_cache_live.py` | `_resolve_env` | caller-supplied name, default value | PROOF | 1 | diagnostic | no |
| 30 | `token_optimization/protected_regions.py` | `get_env_protected_terms` | `PROTECTED_TERMS_ENV_VAR` | INJECTABLE | 1 | mirror (`env=` parameter) | no |
| 31 | `workspace/manager.py` | `resolve_shadow_root` | `INTERGRAX_SHADOW_ROOT` | FALLBACK | 1 | mirror | no |
| 32 | `adaptive/agent_design_search/selection_report.py` | `build_report_store_from_environment` | `ENV_SELECTION_REPORT_DB`, `INTERGRAX_AGGREGATE_ACCOUNTING_DB` | INJECTABLE at `112a1eb9` (gate l.28; was not in `_CLASSIFIED` at M3'''') | 1 | mirror (`environ=`; with `production_mode=True` an unset path raises `DurableReportStoreRequired`; in-memory only when `production_mode=False`) | no |
| 33 | `execution/budget/owner_accounting_factory.py` | `build_owner_accounting_from_environment` | `INTERGRAX_AGGREGATE_ACCOUNTING_DB` | INJECTABLE at `112a1eb9` (gate l.33; was not in `_CLASSIFIED` at M3'''') | 1 | mirror (`environ=`; same production posture) | no |

The first column numbers rows in the order of the gate table; rows 15-18 and 19-21 group several accesses of one site. The
authoritative counts are those above (26 entries, 31 declared, 33 found).

Result of the proviso check:

- No read selects an LLM provider, vendor or model. The `PROOF` reads (rows 27-29) take an API-key variable name from a proof
  configuration file; they run only in proof tooling.
- Three reads select a non-LLM backend or channel: row 3 (Kubernetes backend by URL presence), rows 7-8 (interaction surface,
  inbound verifier mode) and rows 15-18 (notification backend). Rows 7, 8 and 15-18 have an explicit argument that wins over the
  environment and a typed fail-closed path; row 3 does not.
- Reads that fit none of the three tags (`UNTAGGED`): rows 3, 4, 6, 9, 11 and 19-21.
- OPEN - O: the Operator or auditor rules whether the `backend` selectors and the `UNTAGGED` reads are inside R21b "no hidden
  ambient state" as classified inventory entries, or need a tag of their own. Nothing in this record widens R21b.
  Ruled (OD-AF-41 ruling 4, Operator, 2026-12-21; supersedes this open question): the `backend` selectors (rows 3, 7, 8 and
  15-18) and the `UNTAGGED` reads (rows 3, 4, 6, 9, 11 and 19-21) are infrastructure endpoint or posture reads, not provider,
  vendor or model selection. Row 3 is named explicitly: `INTERGRAX_KUBERNETES_URL` in
  `intergrax/runtime/capacity/production_adapters.py:109` (`resolve_kubernetes_backend`). No row status changes.
- OPEN - E: `tests/qualification/config_x` is not in any recorded M3'''' run (closed by one CONFIG-X run at the final pin).

## R21f - PDC-D2-R005 (FRZ-STA-05) and PDC-D8-R007 (FRZ-STA-07)

- Ruled (OD-AF-29 R21f): the exceptions EX-D2-03 and EX-D8-02 are PASS_SCOPED (not composed / dormant in shipped hosts). They are
  outside STA-05 and STA-07. STA-05 means durable stale fences (`test_sxf_q09`); STA-07 means the POLICY_DURABILITY
  classification. The exceptions are cited in both rows and dispositioned in FRZ-DEBT-04 (R14).
- Citation added to the rows: `PLATFORM_ENTERPRISE_FREEZE_ACCEPTANCE_CHECKLIST.md`, rows FRZ-STA-05 (EX-D2-03, PDC-D2-R005)
  and FRZ-STA-07 (EX-D8-02, PDC-D8-R007). No claim is added.
- Evidence at M3'''': see the R21h node map below (P18 STATE-X 747 passed, 6 skipped).

## R21g - FRZ-HRN-08: row U transport parity and CE-02 (justification record)

- Ruled (OD-AF-29 R21g): pause / resume / autonomy parity is reclassified as outside the frozen scope, with this justification
  record. Only cancel parity is claimed. CE-02 stays with PDC-X and FRZ-DEBT-04 (R14; as ruled, the R14 list holds no CE-02 entry, see `AFS_W7_05_CE02_CLOSURE_RECORD.md` section 3). The recommendation was conditional on the
  frozen scope never having promised pause parity; the blanket approval confirms it.
- Facts that justify it (`HARNESS_FINAL_CURRENT_HEAD_CERTIFICATION.md`, section "Row U, CE-02 and FRZ-HRN traceability"):
  - Cancel parity between HTTP and MCP is tested by `tests/unit/applications/test_runtime_control_cancel_transport_parity.py`
    (allowed, denied and cross-tenant cancel).
  - No HTTP or MCP entry point exposes pause; checkpoint resume and autonomy control are HTTP only, so parity for them cannot be
    tested (nothing to compare).
  - The scorecard row U reads "transport parity partial -> CTRL-X" (`HARNESS_FINAL_CURRENT_HEAD_CERTIFICATION.md`, section 4).
  - CE-02 compaction is assigned by ADR-PDC-02 and DP-38 (FRZ-HRN-08 to PDC-X); this is an assignment, not a closure claim.
- Claim after this record: cancel parity only. The pause-only residual is outside FRZ-HRN-08's frozen scope by R21g.
- OPEN - E: `test_runtime_control_cancel_transport_parity.py` is not in any recorded qualification run at M3''''. R21g asks for it
  in the Q6 run; it is closed by that run at the final pin.

## R21h - STATE-X NOT RUN nodes (rows FRZ-REC-01, FRZ-REC-04, FRZ-REC-06, FRZ-STA-04, FRZ-STA-05)

- Ruled (OD-AF-29 R21h): KNOWN_RED class ENV (I-8) for the five Redis nodes with the reopen condition "Redis service available"
  (same shape as R11). The q29 node: create the baseline worktree at `4ed4c01d` under `.tmp/state-x-r1r1-baseline` and run it (E).
  The D record maps each of STA-04/05 and REC-01/04/06 to non-Redis nodes; if it cannot, option (b).
- Run: P18 STATE-X, `tests/qualification/state_x`, local, tree `2299d6c0` (see above): **747 passed, 6 skipped, 0 failed**,
  343.36 s. The six skips are:
  - 5 x `tests/qualification/state_x/_r3_r2_support.py:300`, "Redis unavailable for R3-R2 qualification: Timeout connecting to
    server": `test_r3_r2_q25_redis_atomic_claim`, `q26_redis_post_effect_uncertain`, `q27_redis_completed_replay`,
    `q28_redis_tenant_separation`, `q29_redis_stale_fence_rejected` (defined in `_r3_r2_qualification_tests.py`).
  - 1 x `test_state_x_final_r1_r1_soundness.py:168`: "baseline worktree not present; operator may add at 4ed4c01d...".
- KNOWN_RED entries: section 2b of `arch_freeze_program/KNOWN_RED_REGISTER.md` (R21h-ENV-01..05). They are not KR rows: the
  classification gate `tests/unit/docs/test_known_red_classification.py` pins the table at 46 rows, so a KR-47 row needs a change in
  that test, which is outside D1. OPEN - D: add the KR row when the pin allows.
- Non-Redis node map. The nodes are the registered primary evidence of `PRIMARY_FRZ_CRITERION_EVIDENCE`
  (`tests/qualification/state_x/_state_x_final_support.py:475-640`), in criterion order. All were collected and **passed** in P18
  (parametrised nodes: all variants passed). None of them is one of the five Redis nodes.

| Row | Non-Redis nodes (state_x) | P18 |
|---|---|---|
| FRZ-STA-04 | `test_r3_r2_q12_tenant_isolation` [in-memory, sqlite]; `test_r3_r2_q18_compensation_tenant_isolation` [in-memory, sqlite]; `test_r4_r1_worker_recovery_cross_tenant_checkpoint_denied` | passed |
| FRZ-STA-05 | `test_r3_r2_q17_compensation_fence_supersession` [in-memory, sqlite]; `test_r4_q04_no_task_materialization_before_restore_validation`; `test_r3_r4_q10_stale_fence_completion_rejected`; `test_sxf_q09_stale_state_evidence_registered` | passed |
| FRZ-REC-01 | `test_r3_r2_q30_expired_running_uncertain_not_reclaimable_queue` [in-memory, sqlite]; `test_r3_r2_q32_crash_window_canonical_production_path_no_duplicate_effect` [in-memory, sqlite] | passed |
| FRZ-REC-04 | `test_r6_q18_inspection_replay_is_read_only`; `test_r3_r2_q23_retryable_redelivery_canonical_idempotency_replay` [in-memory, sqlite] | passed |
| FRZ-REC-06 | `test_r3_r2_q32_crash_window_canonical_production_path_no_duplicate_effect` [in-memory, sqlite]; `test_r5_q1_old_checkpoint_newer_terminal_restore_skew_fails_closed` | passed |

- Further P18 nodes that carry the checklist rows named by the audit (all passed): REC-09 `test_r5_q1_old_checkpoint_newer_terminal_restore_skew_fails_closed`
  and `test_r4_r1_worker_recovery_cross_tenant_checkpoint_denied`; STA-08 `test_r6_q16_new_execution_mints_independent_identity` and
  `test_r4_r1_q1_worker_recovery_positive_runtime_reconciles_identity`; REC-05 `test_r6_q03_no_first_class_fork_contract` and
  `test_r6_q38_frz_rec_05_completeness_gate_pass`; REC-08 `test_r5_q38_frz_rec_08_completeness_gate`; REC-10
  `test_r3_r3_q13_corrupt_approver_provenance_fail_closed`, `test_r4_q05_empty_task_snapshot_rejected`,
  `test_r5_q1_terminal_backend_corruption_is_not_treated_as_absence`.
- The map is possible, so option (b) is not needed for these five rows.
- OPEN - E: the q29 baseline run (worktree at `4ed4c01d`, `test_state_x_final_r1_r1_soundness.py:168`) is not done. The five Redis
  nodes stay skipped until a Redis service is available (reopen condition above). Neither is claimed.

## Correction of fact (AFS-W7-10, 2026-12-21, facts at M3 `026479a835588a281517cf302e390e6770b725bc`)

This correction changes no ruling, status or rating; the R21f text above (lines 104-108) is left as written. Status moves await the Operator.

- EX-D2-03 ("not composed") is unchanged by this correction.
- EX-D8-02 ("dormant in shipped hosts") holds for the context-side D8 runtime: no production code assigns `RuntimeContext.artifact_store`, `ArtifactReferenceResolver` has no non-test caller, and spill (`intergrax/runtime/nexus/tools/plan_context_invocation.py:69`) is inert while `artifact_store` is `None`. It does not hold for the worker side: the retention sweep, its audit recorder and evidence producer are composed in the legal and local_workspace hosts (`applications/legal_application/host/factory.py:250`, `applications/local_workspace_application/host/background_worker_factory.py:155-159`, `intergrax/runtime/task/worker_bootstrap.py:166`). No host supplies an artifact governance port.
- Related EX-D7-02 fact: recurrence is reachable by explicit host configuration only (`recurrence_rules` or `INTERGRAX_SCHEDULER_RECURRENCE_RULES_FILE`, T-IGX-180-A); the retry budget and dead-letter are not reachable (no `retry_policy` at the three production `DocumentStoreTaskWorker` sites).
- See "Facts at M3 (2026-12-21)" in `platform_domain_completeness/PDC_EXCEPTION_REGISTER.md`.
