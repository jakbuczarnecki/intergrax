# © Artur Czarnecki. All rights reserved.

"""ECS-S2-01-RP7 production delta dispositions: the closing re-pin before ECS-S6-01.

At the fixed base below the gate's own functions (``_row_head_freshness``) were run per path: every changed
production path whose latest change is not covered by an existing row head, and every path in the RP4 pending
sets, gets one path-exact row here (head = the base). The causing change of each row is the latest commit that
touched the path since the RP6 base; earlier commits since that base are named in the row text. Each
description was written from the diff of the causing commit. The witness is a test file that exists and
references the module (usually changed by the causing PR); it was not executed by this record and is therefore
a named witness, not a ``witness=PASS`` claim. Where no test references the module this is stated in the
evidence text (``NO WITNESS TEST``). Produced by the implementer of ECS-S2-01-RP7 (see ``REPIN_7.md``); not an
independent verification.
"""

from __future__ import annotations

from typing import Final

# `development` at `eb6cc42ef` (AHS-W1-03 #1947), the fixed base of ECS-S2-01-RP7.
ECS_S2_01_RP7_QUALIFICATION_HEAD: Final[str] = "eb6cc42ef97953ab57c356db8e6dbd34581ef6a6"

ECS_S2_01_RP7_PROD_DELTA_BATCHES: Final[tuple[tuple[str, str, str], ...]] = (
    # --- cae11076d AFS-W3-22-P16 #1936
    (
        "applications/local_workspace_application/background_ingest/handler.py",
        (
            "AFS-W3-22-P16 #1936: The background ingest handler creates its Task with canonical_identity bound "
            "to the job tenant and requested_by (falling back to background_ingest); an import is tidied. No "
            "test asserts the identity passed here (the only test of the change, "
            "test_run_route_canonical_identity.py, covers the run route), hence NO WITNESS TEST."
        ),
        "NO WITNESS TEST",
    ),
    (
        "applications/local_workspace_application/model_runtime_proof/stages.py",
        (
            "AFS-W3-22-P16 #1936: The model runtime proof stages pass lkw_request_identity(tenant_id, "
            "MANAGED_WORKSPACE_USER_ID) as the canonical identity of their Tasks; the rest of the diff is "
            "import reordering and formatting. No test asserts the identity passed here (the only test of the "
            "change, test_run_route_canonical_identity.py, covers the run route), hence NO WITNESS TEST."
        ),
        "NO WITNESS TEST",
    ),
    (
        "applications/local_workspace_application/serving/fastapi_router.py",
        (
            "AFS-W3-22-P16 #1936: run_task passes canonical_identity to the Task; bind_run_request_identity now "
            "returns the bound body together with the identity and sets the host tenant on the body, so a "
            "conflicting body tenant is refused before execution. The route test asserts both: the host tenant "
            "reaches the task canonical identity and a conflicting body tenant is refused with 400 and never "
            "executed."
        ),
        "applications/local_workspace_application/tests/serving/test_run_route_canonical_identity.py",
    ),
    (
        "applications/local_workspace_application/serving/tenant_authority.py",
        (
            "AFS-W3-22-P16 #1936: New lkw_request_identity(tenant_id, user_id) builds the canonical identity of "
            "an LKW request and is exported. The run route test exercises it through the run route."
        ),
        "applications/local_workspace_application/tests/serving/test_run_route_canonical_identity.py",
    ),
    (
        "applications/local_workspace_application/serving/workspace_routes.py",
        (
            "AFS-W3-22-P16 #1936: The managed workspace route passes the lkw.managed_workspace identity into "
            "its Task. No test asserts the identity passed here (the only test of the change, "
            "test_run_route_canonical_identity.py, covers the run route), hence NO WITNESS TEST."
        ),
        "NO WITNESS TEST",
    ),
    (
        "applications/local_workspace_application/tests/serving/test_run_route_canonical_identity.py",
        (
            "AFS-W3-22-P16 #1936: Test file added: two tests on the run route (host-bound tenant reaches the "
            "task canonical identity; a conflicting body tenant is refused with 400 and never executed). The "
            "file is its own witness (a test change; no product behaviour)."
        ),
        "applications/local_workspace_application/tests/serving/test_run_route_canonical_identity.py",
    ),
    (
        "applications/local_workspace_application/tests/test_lkw_evidence_live_smoke.py",
        (
            "AFS-W3-22-P16 #1936: Test file only: the evidence live smoke binds the host tenant, an OTLP "
            "loopback endpoint and a governance seed, and a new test asserts that synthesize is refused at the "
            "default autonomy. The file is its own witness (a test change; no product behaviour)."
        ),
        "applications/local_workspace_application/tests/test_lkw_evidence_live_smoke.py",
    ),
    (
        "applications/local_workspace_application/workspaces/ask_service.py",
        (
            "AFS-W3-22-P16 #1936: The ask service passes the host tenant canonical identity into its Task. No "
            "test asserts the identity passed here (the only test of the change, "
            "test_run_route_canonical_identity.py, covers the run route), hence NO WITNESS TEST."
        ),
        "NO WITNESS TEST",
    ),
    (
        "applications/local_workspace_application/workspaces/document_indexing.py",
        (
            "AFS-W3-22-P16 #1936: Document indexing passes the host tenant canonical identity into its Task; "
            "the rest of the diff is import reordering and formatting. No test asserts the identity passed here "
            "(the only test of the change, test_run_route_canonical_identity.py, covers the run route), hence "
            "NO WITNESS TEST."
        ),
        "NO WITNESS TEST",
    ),
    (
        "applications/local_workspace_application/workspaces/hybrid_ask_execution.py",
        (
            "AFS-W3-22-P16 #1936: Hybrid ask execution passes the host tenant canonical identity into its Task; "
            "most of the diff is import reordering and formatting (58 lines added, 94 removed). No test asserts "
            "the identity passed here (the only test of the change, test_run_route_canonical_identity.py, "
            "covers the run route), hence NO WITNESS TEST."
        ),
        "NO WITNESS TEST",
    ),
    (
        "intergrax/memory/stores/sqlite_user_profile_store.py",
        (
            "AFS-W3-22-P16 #1936: the store is guarded by an RLock and opens its connection with "
            "check_same_thread=False, so it can be built on one thread and used from request threads; every "
            "operation runs under the lock. The updated unit test builds the store on one thread and reads, "
            "writes and writes in parallel from other threads."
        ),
        "tests/unit/memory/test_sqlite_user_profile_store.py",
    ),
    # --- 18a748188 AFS-W3-22-P15 #1934
    (
        "applications/local_workspace_application/tests/workspaces/test_web_url_end_to_end.py",
        (
            "AFS-W3-22-P15 #1934: Test file only: the rag_e2e_bundle fixture provisions the host tenant, an "
            "OTLP loopback endpoint, the ingest governance seed and an offline embedding. The file is its own "
            "witness (a test change; no product behaviour)."
        ),
        "applications/local_workspace_application/tests/workspaces/test_web_url_end_to_end.py",
    ),
    # --- 5f88e8110 ECS-S5-42-P31 #1948
    (
        "intergrax/agents/persistence/checkpoint_store.py",
        (
            "ECS-S5-42-P31 #1948: A corrupt stored checkpoint now raises CheckpointDurableCorruptionError and "
            "the write is rolled back instead of being decoded or overwritten."
        ),
        "tests/unit/agents/persistence/test_ecs_s5_42_p31_persistence_fixes.py",
    ),
    (
        "intergrax/agents/persistence/compensation_queue_store.py",
        (
            "ECS-S5-42-P31 #1948: The in-memory enqueue uses setdefault, so a second enqueue of the same job no "
            "longer overwrites the stored one."
        ),
        "tests/unit/agents/persistence/test_ecs_s5_42_p31_persistence_fixes.py",
    ),
    (
        "intergrax/applications/_shared/queue_worker_wiring.py",
        ("ECS-S5-42-P31 #1948: Clients opened during worker wiring are closed when any exception occurs while wiring."),
        "tests/unit/applications/test_ecs_s5_42_p31_queue_worker_wiring_cleanup.py",
    ),
    (
        "intergrax/experiments/store.py",
        (
            "ECS-S5-42-P31 #1948: The notes merge of set_decision starts with BEGIN IMMEDIATE, so two writers "
            "cannot merge from the same read."
        ),
        "tests/unit/experiments/test_ecs_s5_42_p31_set_decision_write_lock.py",
    ),
    (
        "intergrax/integrations/providers/relational_store/postgresql/adapter.py",
        (
            "ECS-S5-42-P31 #1948: Three changes since the RP6 base. #1948 (latest): the connection is rolled "
            "back when execute or commit fails. #1943 (P28): after a cancel timeout the connection is discarded "
            "(_close_quietly on a daemon thread). #1929 (P26): the cancel is bounded by a worker thread and a "
            "join timeout. The witness is the cancel test; the P31 rollback has its own test, "
            "tests/unit/integrations/test_ecs_s5_42_p31_postgresql_execute_rollback.py."
        ),
        "tests/unit/integrations/providers/relational_store/test_postgresql_cancel_bound.py",
    ),
    (
        "intergrax/runtime/enterprise_reliability/sqlite_provider_invocation_store.py",
        (
            "ECS-S5-42-P31 #1948: Two changes. #1948 (latest): the docstring states that an orphan outcome is "
            "accepted by contract (no behaviour change). #1929 (P26): the WAL enable is retried and the schema "
            "is created atomically only if absent (_create_schema_if_absent). The witness covers the schema "
            "initialisation."
        ),
        "tests/unit/runtime/enterprise_reliability/test_sqlite_provider_invocation_store_schema_init.py",
    ),
    (
        "intergrax/runtime/execution/sqlite_decision_checkpoint_persistence.py",
        (
            "ECS-S5-42-P31 #1948: An update bumps the stored snapshot revision (snapshot_revision = "
            "snapshot_revision + 1) in SQL, so concurrent snapshot updates cannot reuse a revision."
        ),
        "tests/unit/runtime/test_ecs_s5_42_p31_sqlite_stores.py",
    ),
    (
        "intergrax/runtime/task_memory/stores/sqlite_task_memory_store.py",
        (
            "ECS-S5-42-P31 #1948: Prefix queries escape LIKE wildcards (_escape_like with ESCAPE) so a key with "
            "percent or underscore matches only itself."
        ),
        "tests/unit/runtime/test_ecs_s5_42_p31_sqlite_stores.py",
    ),
    # --- c4dd28946 AHS-W2-01 #1945
    (
        "intergrax/runtime/adaptive/agent_design_search/contracts.py",
        (
            "AHS-W2-01 #1945: new models W2ToolPolicyDeclaration and W2DeclaredConfigurationSurface (data only, "
            "extra forbidden, frozen) and an optional declared_surface field on W2AgentCandidateDraft."
        ),
        "tests/unit/runtime/adaptive/agent_design_search/test_ahs_w2_01_static_gate.py",
    ),
    (
        "intergrax/runtime/adaptive/agent_design_search/experience_strategy.py",
        (
            "AHS-W2-01 #1945: propose_w2_with_experience drops drafts whose executed digest "
            "(w2_executed_digest) is in the blocked set, so a declared surface cannot bypass a block list. The "
            "witness file imports propose_w2_with_experience and the static gate; it was not read for this "
            "specific drop."
        ),
        "tests/unit/runtime/adaptive/agent_design_search/test_ahs_w2_01_static_gate.py",
    ),
    (
        "intergrax/runtime/adaptive/agent_design_search/static_gate.py",
        (
            "AHS-W2-01 #1945: the W2 static gate validates a declared configuration surface "
            "(validate_w2_declared_surface with the operator-owned W2StaticGatePolicy: capabilities, "
            "references, tool policy, scenarios, prompt assets, schemas, network access), binds the surface "
            "into w2_configuration_digest (None leaves the digest unchanged) and adds w2_executed_digest."
        ),
        "tests/unit/runtime/adaptive/agent_design_search/test_ahs_w2_01_static_gate.py",
    ),
    (
        "intergrax/runtime/adaptive/agent_design_search/w2_search.py",
        (
            "AHS-W2-01 #1945: the controller dedups candidates on the executed digest and archives the declared "
            "surface in agent_contract_snapshot. The witness reads the stored snapshot "
            "(agent_contract_snapshot)."
        ),
        "tests/unit/runtime/adaptive/agent_design_search/test_ahs_w2_01_static_gate.py",
    ),
    # --- 5227dd463 ECS-S5-42-P29 #1941
    (
        "intergrax/queueing/providers/document_store/colocated_worker.py",
        (
            "ECS-S5-42-P29 #1941: Two changes. #1941 (P29, latest): a claim lease bound (_CLAIM_LEASE_SECONDS), "
            "lease_expired_during_handler and _settle_delivery_mismatch for a delivery that no longer matches "
            "its claim. #1921 (P20): the consumer loop survives a failed iteration with an exponential backoff "
            "(_failure_backoff_seconds)."
        ),
        "tests/unit/queueing/test_document_store_worker_loop_resilience.py",
    ),
    (
        "intergrax/runtime/governance/sqlite_stage_approval_store.py",
        (
            "ECS-S5-42-P29 #1941: The self-approval refusal compares persons through _same_person (NFKC and "
            "casefold folding), so a differently cased or composed approver name is still the same person."
        ),
        "tests/unit/runtime/governance/test_sqlite_stage_approval_store.py",
    ),
    (
        "intergrax/runtime/nexus/agents/catalog_declarative_invoker.py",
        (
            "ECS-S5-42-P29 #1941: The declarative binding is per run (a ContextVar) and the blocking call runs "
            "to completion (_run_blocking_to_completion), so concurrent runs do not share a binding."
        ),
        "tests/unit/agents/persistence/test_catalog_declarative_invoker.py",
    ),
    (
        "intergrax/runtime/policy/runtime_policy_engine.py",
        (
            "ECS-S5-42-P29 #1941: _stamp_admitted_bundle stamps the admitted bundle provenance on the "
            "meaningful side effect decision."
        ),
        "tests/unit/runtime/policy/test_meaningful_side_effect_bundle_provenance.py",
    ),
    (
        "intergrax/runtime/resilience/dependency_attempt_execution_boundary.py",
        (
            "ECS-S5-42-P29 #1941: Two changes. #1941 (P29, latest): permit release waits are bounded "
            "(_RELEASE_WAIT_SECONDS = 30), an unfinished release is tracked (_track_unfinished_release) and the "
            "record is retired when the release ends. #1920 (P21): a failed scheduling of the release clears "
            "the attempt record so a drain does not wait for it, and records the lifecycle failure. The witness "
            "was changed by both PRs."
        ),
        "tests/unit/runtime/resilience/test_dependency_attempt_boundary_release_leak.py",
    ),
    (
        "intergrax/skills/registry/bootstrap.py",
        (
            "ECS-S5-42-P29 #1941: The default skill bootstrap is guarded by a lock and its latch registers "
            "again when the shipped bundles are missing from the catalog."
        ),
        "tests/unit/skills/test_harness_reliability_smoke.py",
    ),
    # --- e8d67040e AFS-W3-22-P18 #1939
    (
        "intergrax/platform/enterprise_audit/data/changed_since_impact_map.v1.json",
        (
            "AFS-W3-22-P18 #1939: the generated map gains entries for uca_acquisition_strategy.py, "
            "admission_wiring.py, governance_evidence_persistence.py, meaningful_side_effect_authorization.py "
            "and mse_hitl_effect_gate.py (29 lines). The witness asserts the shipped map equals the generator "
            "output and that rules name existing manifest checks; it does not name the new entries one by one."
        ),
        "tests/qualification/pdc_x/p6_impact/test_p6_impact_map_coverage.py",
    ),
    (
        "intergrax/platform/enterprise_audit/impact_map.py",
        (
            "AFS-W3-22-P18 #1939: PDC_DOMAIN_IMPACT_RULES gain the entries listed for the JSON map "
            "(uca_acquisition_strategy.py to the PLG checks, runtime modules to the STA/REC/TEN and GOV "
            "checks). The witness checks rule prefixes, rule check ids and generator output; it does not name "
            "the new entries one by one."
        ),
        "tests/qualification/pdc_x/p6_impact/test_p6_impact_map_coverage.py",
    ),
    # --- 64fba7a67 ECS-S5-42-P28 #1943
    (
        "intergrax/distributed/providers/redis_idempotency_store.py",
        (
            "ECS-S5-42-P28 #1943: Two changes. #1943 (P28, latest): the readers refuse a legacy row "
            "(_reject_if_legacy_row) and the docstring states the limits. #1927 (P25): the claim script has a "
            "legacy-key guard (outcome 7) and the redrive reconcile runs as one atomic Lua script "
            "(_reconcile_redrive_script)."
        ),
        "tests/unit/runtime/tools/test_ecs_s5_42_p28_inmemory_parity_and_redis_readers.py",
    ),
    (
        "intergrax/runtime/execution/delegated_execution/correlation_persistence.py",
        (
            "ECS-S5-42-P28 #1943: Two changes. #1943 (P28, latest): new "
            "DelegatedCorrelationBackfillCorruptRowsError; the backfill skips a corrupt row, goes on with the "
            "rest and reports it. #1929 (P26): the _QUERY_TENANT_ID index field is written into each row."
        ),
        "tests/unit/runtime/execution/test_delegated_execution_query.py",
    ),
    (
        "intergrax/runtime/execution/delegated_execution/correlation_query_persistence.py",
        (
            "ECS-S5-42-P28 #1943: Two changes. #1943 (P28, latest): _legacy_payload_tenant_hint; a legacy row "
            "without the tenant index field that does not decode is skipped only when its payload names another "
            "tenant, otherwise the read fails closed. #1929 (P26): rows of other tenants are skipped without "
            "decoding."
        ),
        "tests/unit/runtime/execution/test_delegated_execution_query.py",
    ),
    (
        "intergrax/runtime/tools/in_memory_idempotency_store.py",
        (
            "ECS-S5-42-P28 #1943: The redrive reconcile never deletes a STARTED row with a live lease (parity "
            "with the durable stores); the rest of the diff is typing modernisation and import reordering."
        ),
        "tests/unit/runtime/tools/test_ecs_s5_42_p28_inmemory_parity_and_redis_readers.py",
    ),
    # --- 1898e587e ECS-S5-42-P27 #1942
    (
        "intergrax/runtime/execution/budget/aggregate_accounting.py",
        (
            "ECS-S5-42-P27 #1942: Two changes. #1942 (P27, latest): a stored usage record is rebuilt through "
            "ModelUsage unchanged (integral 3 or 3.0 accepted; fractional, negative, boolean or non-numeric "
            "counts refused) and a corrupt record raises AggregateAccountingError naming the record. #1922 "
            "(P22): model usage is validated before any append (_validate_usages) and reserve and model calls "
            "share one id namespace. The witness is the P22 validation test; the P27 replay refusal is in "
            "tests/unit/runtime/execution/budget/test_ecs_s5_42_p27_budget_fixes.py."
        ),
        "tests/unit/runtime/execution/budget/test_ecs_s5_42_p22_usage_validation.py",
    ),
    (
        "intergrax/runtime/execution/budget/consumption.py",
        (
            "ECS-S5-42-P27 #1942: The governed consumption helpers report each charged model call and each "
            "token usage to the per-step recorder (record_llm_call_for_step, record_llm_token_usage_for_step)."
        ),
        "tests/unit/runtime/execution/budget/test_ecs_s5_42_p27_budget_fixes.py",
    ),
    (
        "intergrax/runtime/execution/budget/ledger.py",
        (
            "ECS-S5-42-P27 #1942: Two changes. #1942 (P27, latest): a reservation with unreleased child "
            "reservations cannot be released (ExecutionBudgetReservationError) and the docstring states the "
            "single-process limit. #1926 (P24): holds are booked on the record that reserves each dimension "
            "(_split_by_holder_unlocked), child holds are rebuilt from unreleased reservations on restore and "
            "children are settled before their parents. The witness is the P24 holds test; the P27 release "
            "order is in tests/unit/runtime/execution/budget/test_ecs_s5_42_p27_budget_fixes.py."
        ),
        "tests/unit/runtime/execution/budget/test_ecs_s5_42_p24_ledger_holds.py",
    ),
    (
        "intergrax/runtime/execution/budget/persistence.py",
        (
            "ECS-S5-42-P27 #1942: Two changes. #1942 (P27, latest): the snapshot decoder refuses boolean, "
            "negative, NaN and infinite values. #1926 (P24): the durable ledger guards mutate-and-persist with "
            "one lock and a fenced ledger (a newer attempt in storage) never writes. The witness is the P24 "
            "durable ledger test; the P27 decoder cases are in "
            "tests/unit/runtime/execution/budget/test_ecs_s5_42_p27_budget_fixes.py."
        ),
        "tests/unit/runtime/execution/budget/test_ecs_s5_42_p24_durable_ledger.py",
    ),
    (
        "intergrax/runtime/execution/budget/step_usage.py",
        (
            "ECS-S5-42-P27 #1942: Per-step usage is recorded by a context-bound recorder fed by the consumption "
            "helpers instead of a ledger difference between two reads; a call without reported token usage "
            "makes the step usage unknown, and the step duration is measured."
        ),
        "tests/unit/runtime/execution/budget/test_ecs_s5_42_p27_budget_fixes.py",
    ),
    (
        "intergrax/runtime/nexus/engine/runtime_state.py",
        (
            "ECS-S5-42-P27 #1942: finalize_llm_tracker overwrites the answer stats with run totals only when a "
            "registered adapter made a call; otherwise the stats already on the answer are kept."
        ),
        "tests/unit/runtime/nexus/engine/test_ecs_s5_42_p27_finalize_llm_tracker.py",
    ),
    (
        "intergrax/runtime/nexus/uaep/uaep_executor.py",
        ("ECS-S5-42-P27 #1942: The UAEP executor calls runtime_state.finalize_llm_tracker for the answer it builds."),
        "tests/unit/runtime/nexus/engine/test_ecs_s5_42_p27_finalize_llm_tracker.py",
    ),
    # --- d1a42578c ECS-S5-42-P25 #1927
    (
        "intergrax/agents/persistence/compensation_queue_worker.py",
        (
            "ECS-S5-42-P25 #1927: The worker claims and processes jobs one at a time (_process_claim); a failed "
            "job is logged and reported as failed instead of aborting the batch."
        ),
        "tests/unit/agents/persistence/test_compensation_queue_worker.py",
    ),
    (
        "intergrax/runtime/nexus/tools/invoker.py",
        (
            "ECS-S5-42-P25 #1927: Two changes. #1927 (P25, latest): no retry on StaleClaimError and every "
            "physical submit is admitted. #1920 (P21): the in-flight set discards a settled attempt through "
            "_discard_inflight_attempt under its lock. The witness is the P25 admission test; the P21 race has "
            "tests/unit/runtime/nexus/tools/test_runtime_tool_invoker_inflight_set_p21.py."
        ),
        "tests/unit/runtime/nexus/tools/test_ecs_s5_42_p25_admission_every_attempt.py",
    ),
    (
        "intergrax/runtime/tools/sqlite_idempotency_store.py",
        ("ECS-S5-42-P25 #1927: The redrive reconcile does not delete a row whose lease is still live."),
        "tests/unit/runtime/tools/test_ecs_s5_42_p25_redrive_and_legacy_key.py",
    ),
    # --- c627dc172 ECS-S5-42-P26 #1929
    (
        "intergrax/integrations/providers/delegated_execution/subprocess/provider.py",
        (
            "ECS-S5-42-P26 #1929: The delegated outcome is UNKNOWN instead of FAILED when the delegate was "
            "already invoked."
        ),
        "tests/unit/runtime/execution/test_delegated_execution_subprocess_provider_s2d.py",
    ),
    (
        "intergrax/integrations/providers/document_store/cassandra/adapter.py",
        ("ECS-S5-42-P26 #1929: Query paging is keyset based with a cursor codec instead of an offset scan."),
        "tests/unit/integrations/providers/document_store/test_cassandra.py",
    ),
    (
        "intergrax/integrations/providers/document_store/cassandra/client.py",
        ("ECS-S5-42-P26 #1929: Client support for the keyset paging of the adapter, plus import and formatting tidy."),
        "tests/unit/integrations/providers/document_store/test_cassandra.py",
    ),
    (
        "intergrax/runtime/execution/delegated_execution/local_provider.py",
        (
            "ECS-S5-42-P26 #1929: The local provider reports UNKNOWN instead of FAILED when the delegate was "
            "already invoked."
        ),
        "tests/unit/runtime/execution/test_delegated_execution_provider.py",
    ),
    # --- 19bebb820 AFS-W3-22-P11 #1915
    (
        "intergrax/integrations/providers/collaboration_suite/google_workspace/__init__.py",
        (
            "AFS-W3-22-P11 #1915: the package exports GoogleWorkspaceCollaborationSuiteClient. No test imports "
            "the exported name, hence NO WITNESS TEST."
        ),
        "NO WITNESS TEST",
    ),
    (
        "intergrax/integrations/providers/conversation_channel/_shared_row.py",
        (
            "AFS-W3-22-P11 #1915: new augment_notification_row_with_conversation adds the conversation category "
            "to the notification-owned registry row."
        ),
        "tests/unit/integrations/providers/conversation_channel/test_notification_owned_rows.py",
    ),
    (
        "intergrax/integrations/providers/conversation_channel/discord/register.py",
        (
            "AFS-W3-22-P11 #1915: the Discord conversation registration augments the notification-owned row "
            "instead of registering its own manifest."
        ),
        "tests/unit/integrations/providers/conversation_channel/test_notification_owned_rows.py",
    ),
    (
        "intergrax/integrations/providers/conversation_channel/register_all.py",
        (
            "AFS-W3-22-P11 #1915: new register_notification_owned_conversation_integrations registers the "
            "conversation side of the notification-owned rows."
        ),
        "tests/unit/integrations/providers/conversation_channel/test_notification_owned_rows.py",
    ),
    (
        "intergrax/integrations/providers/conversation_channel/slack/register.py",
        (
            "AFS-W3-22-P11 #1915: the Slack conversation registration augments the notification-owned row "
            "instead of registering its own manifest."
        ),
        "tests/unit/integrations/providers/conversation_channel/test_notification_owned_rows.py",
    ),
    (
        "intergrax/integrations/providers/conversation_channel/teams/register.py",
        (
            "AFS-W3-22-P11 #1915: the Teams conversation registration augments the notification-owned row "
            "instead of registering its own manifest."
        ),
        "tests/unit/integrations/providers/conversation_channel/test_notification_owned_rows.py",
    ),
    (
        "intergrax/integrations/providers/conversation_channel/telegram/register.py",
        (
            "AFS-W3-22-P11 #1915: the Telegram conversation registration augments the notification-owned row "
            "instead of registering its own manifest."
        ),
        "tests/unit/integrations/providers/conversation_channel/test_notification_owned_rows.py",
    ),
    (
        "intergrax/integrations/providers/notification_channel/telegram/__init__.py",
        (
            "AFS-W3-22-P11 #1915: the package exports create_telegram_notification_channel. No test imports the "
            "exported name, hence NO WITNESS TEST."
        ),
        "NO WITNESS TEST",
    ),
    (
        "intergrax/integrations/registry/bootstrap_core.py",
        ("AFS-W3-22-P11 #1915: the core bootstrap registers the Slack conversation integration."),
        "tests/unit/integrations/providers/conversation_channel/test_notification_owned_rows.py",
    ),
    (
        "intergrax/integrations/registry/bootstrap_extended.py",
        (
            "AFS-W3-22-P11 #1915: the extended bootstrap ends with the call to "
            "register_notification_owned_conversation_integrations; the rest of the diff is import reordering "
            "(184 changed lines)."
        ),
        "tests/unit/integrations/providers/conversation_channel/test_notification_owned_rows.py",
    ),
    (
        "intergrax/integrations/registry/catalog.py",
        (
            "AFS-W3-22-P11 #1915: new registration_row accessor; augment_integration_contract_specs uses it and "
            "raises UnknownIntegrationError when the owner row is missing. The witness tests the augment "
            "dispatch through the owner row; it does not test the missing-row error."
        ),
        "tests/unit/integrations/test_catalog_augment_wrap_factory.py",
    ),
    # --- b24ae8240 AFS-W3-22-P13 #1925
    (
        "intergrax/contracts/tools/marketplace_gap_acquisition_strategy.py",
        (
            "AFS-W3-22-P13 #1925: new neutral module holding MARKETPLACE_GAP_ACQUISITION_STRATEGY_ID "
            '("marketplace.gap_acquisition.v1", value unchanged) so the tools layer does not import the '
            "marketplace engine for the constant. No test pins the import boundary, hence NO WITNESS TEST "
            "(tests/unit/tools/test_marketplace_gap02_p2_integration.py asserts the strategy id value, not the "
            "boundary)."
        ),
        "NO WITNESS TEST",
    ),
    (
        "intergrax/marketplace/acquisition/uca_acquisition_strategy.py",
        (
            "AFS-W3-22-P13 #1925: the strategy imports the id from the neutral module instead of defining it; "
            "the rest is formatting. No test pins the relocation, hence NO WITNESS TEST (value unchanged)."
        ),
        "NO WITNESS TEST",
    ),
    (
        "intergrax/tools/marketplace_qualified_capability_binding_provider.py",
        (
            "AFS-W3-22-P13 #1925: the provider imports the strategy id from the neutral module instead of "
            "defining a private copy; imports reordered. No test pins the import boundary, hence NO WITNESS "
            "TEST."
        ),
        "NO WITNESS TEST",
    ),
    (
        "intergrax/tools/marketplace_qualified_capability_qualification_provider.py",
        (
            "AFS-W3-22-P13 #1925: the provider imports the strategy id from the neutral module instead of "
            "defining a private copy; formatting. No test pins the import boundary, hence NO WITNESS TEST."
        ),
        "NO WITNESS TEST",
    ),
    (
        "intergrax/tools/marketplace_qualified_tool_execution_intent_preparation.py",
        (
            "AFS-W3-22-P13 #1925: the preparation imports the strategy id from the neutral module instead of "
            "intergrax.marketplace.acquisition; imports reordered. No test pins the import boundary, hence NO "
            "WITNESS TEST."
        ),
        "NO WITNESS TEST",
    ),
    (
        "intergrax/tools/marketplace_qualified_tool_stage_context_resolver.py",
        (
            "AFS-W3-22-P13 #1925: the resolver imports the strategy id from the neutral module instead of "
            "defining a private copy. No test pins the import boundary, hence NO WITNESS TEST."
        ),
        "NO WITNESS TEST",
    ),
    # --- c1a4e3841 ECS-S2-01-F2 #1931
    (
        "intergrax/memory/stores/sqlite_experience_consent_registry.py",
        (
            "ECS-S2-01-F2 #1931: the store stamps SCHEMA_EXPERIENCE_CONSENT_STORE_VERSION = 1 through PRAGMA "
            "user_version and refuses other versions. The witness is the unit test that covers the schema "
            "version; the persisted family is classified by "
            "tests/qualification/compat_x/test_compat_x_persisted_memory_experience_families.py."
        ),
        "tests/unit/memory/test_experience_consent_registry.py",
    ),
    (
        "intergrax/memory/stores/sqlite_trusted_experience_store.py",
        (
            "ECS-S2-01-F2 #1931: the payload is stamped with SCHEMA_TRUSTED_EXPERIENCE_V1 = "
            '"trusted_experience.v1" and checked on decode. The persisted family is classified by '
            "tests/qualification/compat_x/test_compat_x_persisted_memory_experience_families.py."
        ),
        "tests/unit/memory/test_sqlite_trusted_experience_store.py",
    ),
    # --- 56f6f6797 ECS-S5-42-P20 #1921
    (
        "intergrax/fastapi_core/execution/adapters/in_flight_adapter.py",
        (
            "ECS-S5-42-P20 #1921: the adapter releases the run in the finally of shutdown (_release_once) and a "
            "failing release callback is logged instead of masking the shutdown."
        ),
        "tests/unit/applications/test_in_flight_adapter_shutdown_release.py",
    ),
)
