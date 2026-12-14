# © Artur Czarnecki. All rights reserved.

"""AFS-W2-08-P53 production delta dispositions for paths changed by merged PRs after their last covered head.

Each row describes the net change of the path since the ledger window base (or since its previous row where
that is newer) and names the PR. The head of a row is the squash-merge commit on `development` of the latest
PR that changed the path. The evidence file is part of that PR or already existed and exercises the module; the
evidence files of this module were run together with the ledger files. Path-exact; not an independent replay.
"""

from __future__ import annotations

from typing import Final

_H_CAE11076D: Final[str] = (
    "cae11076d8e9e7a56d9c82d48d58a8d44b052b8d"  # AFS-W3-22-P16: bind the evidence smoke to the host tenant; pass canoni
)
_H_621C7B920: Final[str] = (
    "621c7b920d5fb9ea86c069e85e0776c1b2cc4581"  # AFS-W3-22-P17: settle red LKW siblings on the strict host (fixtures, l
)
_H_18A748188: Final[str] = (
    "18a74818830eaf01bfbd66b0172883cbc2721273"  # AFS-W3-22-P15: web URL RAG e2e fixture provisions host tenant, OTLP an
)
_H_5F88E8110: Final[str] = (
    "5f88e81103c763a67e129d7e631173c4264def99"  # ECS-S5-42-P31: small defects from the S5-42 verification triage (#1948
)
_H_D1A42578C: Final[str] = (
    "d1a42578cfb13a424b4e73997d29d4af2f475655"  # ECS-S5-42-P25: admit every physical submit, atomic redrive reconcile,
)
_H_B534A3AA8: Final[str] = (
    "b534a3aa8e343f689744ef57068814c38c25a09f"  # AFS-W2-08-P39: gate the architecture tests that no CI job runs (#1785)
)
_H_448058CB2: Final[str] = (
    "448058cb28dd35c6cfa3d6b6e6bbf1a70b22b507"  # ECS-S5-42-P32: Redis str-keyed reads, active-claim parity, cluster-saf
)
_H_B24AE8240: Final[str] = (
    "b24ae824087336e0aa646430704180892d392bac"  # AFS-W3-22-P13: neutral gap acquisition strategy id; tools stop importi
)
_H_56F6F6797: Final[str] = (
    "56f6f67977bf3787e06c9ffbea0f9b2e31332e2c"  # ECS-S5-42-P20: consumer survives a failed iteration; adapter releases
)
_H_19BEBB820: Final[str] = (
    "19bebb8209cf78f4b5c3a98f6b61a40d7907e7f6"  # AFS-W3-22-P11: align provider conformance tests with current contracts
)
_H_C627DC172: Final[str] = (
    "c627dc172d11a3a27f87c3c32ef4fc77605cd6cf"  # ECS-S5-42-P26: fix Cassandra query paging, tenant-scoped correlation r
)
_H_C1A4E3841: Final[str] = (
    "c1a4e38412afae33270938a619e4fdcf7d801542"  # ECS-S2-01-F2: classify trusted experience and consent stores as persis
)
_H_E8D67040E: Final[str] = (
    "e8d67040e392dc10e0e64deb21ef201ebedeadf6"  # AFS-W3-22-P18: map PDC-touched modules to domain checks; add marketpla
)
_H_5227DD463: Final[str] = (
    "5227dd463c2c47b71a8a78216f7ac205b927fc8d"  # ECS-S5-42-P29: bound release waits, per-run declarative binding, misma
)
_H_C4DD28946: Final[str] = (
    "c4dd2894630dc35003d4271d1297f1fc3995b6bf"  # AHS-W2-01: complete the W2 static gate for declared configuration surf
)
_H_0D9B8DD7C: Final[str] = (
    "0d9b8dd7ca5d414fc025a3da0bda9146655744f2"  # AFS-W3-22-P24: accept the planner pre-model default allow without a bu
)
_H_9C207B42B: Final[str] = (
    "9c207b42b485857dc563b7e3780b0e3e2f233053"  # AFS-W3-22-P21: repair unowned reds of CI full run 49224895551 (#1950)
)
_H_1898E587E: Final[str] = (
    "1898e587e2f0f3782ffd5b6d8d715b5947f5cbc3"  # ECS-S5-42-P27: ledger release order, replay and snapshot validation, p
)
_H_64FBA7A67: Final[str] = (
    "64fba7a672a80d677917f24753c1d67408da7c14"  # ECS-S5-42-P28: in-memory redrive lease parity, Redis reader legacy gua
)

AFS_W2_08_P53_QUALIFICATION_HEADS: Final[frozenset[str]] = frozenset(
    {
        _H_CAE11076D,
        _H_621C7B920,
        _H_18A748188,
        _H_5F88E8110,
        _H_D1A42578C,
        _H_B534A3AA8,
        _H_448058CB2,
        _H_B24AE8240,
        _H_56F6F6797,
        _H_19BEBB820,
        _H_C627DC172,
        _H_C1A4E3841,
        _H_E8D67040E,
        _H_5227DD463,
        _H_C4DD28946,
        _H_0D9B8DD7C,
        _H_9C207B42B,
        _H_1898E587E,
        _H_64FBA7A67,
    }
)

AFS_W2_08_P53_PROD_DELTA_ROWS: Final[tuple[tuple[str, str, str, str], ...]] = (
    (
        _H_CAE11076D,
        "applications/local_workspace_application/background_ingest/handler.py",
        "AFS-W3-22-P16 #1936: the ingest task is built with the canonical identity of the tenant its host-owned job "
        "resolved (lkw_request_identity); the task result type import is tidied",
        "applications/local_workspace_application/tests/workspaces/test_background_task_failure.py",
    ),
    (
        _H_CAE11076D,
        "applications/local_workspace_application/model_runtime_proof/stages.py",
        "AFS-W3-22-P16 #1936: the model runtime proof stages pass the canonical identity of the proof tenant into the "
        "LKW tasks; formatting only otherwise",
        "applications/local_workspace_application/tests/model_runtime/test_model_runtime_proof.py",
    ),
    (
        _H_CAE11076D,
        "applications/local_workspace_application/serving/fastapi_router.py",
        "AFS-W3-22-P16 #1936: bind_run_request_identity returns the bound body and its canonical identity, and "
        "run_task hands that identity to the executor; the host tenant authority is unchanged",
        "applications/local_workspace_application/tests/serving/test_run_route_canonical_identity.py",
    ),
    (
        _H_CAE11076D,
        "applications/local_workspace_application/serving/tenant_authority.py",
        "AFS-W3-22-P16 #1936: adds lkw_request_identity, the canonical RequestIdentity of a tenant an LKW authority "
        "already resolved (never a raw client assertion), and exports it",
        "applications/local_workspace_application/tests/serving/test_run_route_canonical_identity.py",
    ),
    (
        _H_621C7B920,
        "applications/local_workspace_application/serving/workspace_routes.py",
        "AFS-W3-22-P17 #1951: the live-access binding routes are mounted only when the caller supplies a "
        "remote-resource lookup port; a host without one mounts none (the runtime authority stays), and a lookup port "
        "without its connection port and live catalog still refuses as an incomplete wiring",
        "applications/local_workspace_application/tests/serving/test_knowledge_surface_http.py",
    ),
    (
        _H_621C7B920,
        "applications/local_workspace_application/tests/_vendor_knowledge_e2e_plugin.py",
        "AFS-W3-22-P17 #1951: the RAG e2e environment uses the process-restart qualification document store, the host "
        "tenant, the loopback OTLP endpoint and the test ingest governance seed instead of an in-memory store; test "
        "support only",
        "applications/local_workspace_application/tests/workspaces/test_atlassian_lkw_e2e.py",
    ),
    (
        _H_621C7B920,
        "applications/local_workspace_application/tests/lkw_collaborative_governance_seed.py",
        "AFS-W3-22-P17 #1951: adds use_offline_lexical_embedding, a deterministic bag-of-words test double that "
        "replaces only the embedding provider call (a lexical stand-in, not a semantic model); test support only",
        "applications/local_workspace_application/tests/workspaces/test_managed_workspace_api.py",
    ),
    (
        _H_621C7B920,
        "applications/local_workspace_application/tests/serving/test_knowledge_surface_http.py",
        "AFS-W3-22-P17 #1951: the test mounts the router with host dependencies resolved from the strict host "
        "settings and a durable qualification document store; test only",
        "applications/local_workspace_application/tests/serving/test_knowledge_surface_http.py",
    ),
    (
        _H_CAE11076D,
        "applications/local_workspace_application/tests/serving/test_run_route_canonical_identity.py",
        "AFS-W3-22-P16 #1936: new test: the run route hands the executor the canonical identity its tenant authority "
        "resolved; test only",
        "applications/local_workspace_application/tests/serving/test_run_route_canonical_identity.py",
    ),
    (
        _H_CAE11076D,
        "applications/local_workspace_application/tests/test_lkw_evidence_live_smoke.py",
        "AFS-W3-22-P16 #1936: the evidence smoke is bound to the host tenant (the harness workspace of the host "
        "tenant and the default local principal) and uses the ingest governance seed; test only; replay: the file was "
        "run, all tests pass except test_lkw_evidence_live_smoke_synthesize and test_lkw_evidence_live_smoke_pipeline "
        "(write_failed with ask_requires_human_approval), which are not claimed",
        "applications/local_workspace_application/tests/test_lkw_evidence_live_smoke.py",
    ),
    (
        _H_621C7B920,
        "applications/local_workspace_application/tests/workspaces/test_ask_workspace_contract.py",
        "AFS-W3-22-P17 #1951: the test reads the store the strict host really composes instead of injecting an "
        "in-memory double; test only",
        "applications/local_workspace_application/tests/workspaces/test_ask_workspace_contract.py",
    ),
    (
        _H_621C7B920,
        "applications/local_workspace_application/tests/workspaces/test_atlassian_lkw_e2e.py",
        "AFS-W3-22-P17 #1951: the e2e test runs on the strict host with the shared RAG e2e support instead of its own "
        "harness composition; test only",
        "applications/local_workspace_application/tests/workspaces/test_atlassian_lkw_e2e.py",
    ),
    (
        _H_621C7B920,
        "applications/local_workspace_application/tests/workspaces/test_google_workspace_lkw_e2e.py",
        "AFS-W3-22-P17 #1951: the e2e test runs on the strict host with the shared RAG e2e support instead of its own "
        "harness composition; test only",
        "applications/local_workspace_application/tests/workspaces/test_google_workspace_lkw_e2e.py",
    ),
    (
        _H_621C7B920,
        "applications/local_workspace_application/tests/workspaces/test_managed_workspace_api.py",
        "AFS-W3-22-P17 #1951: the test provisions ingest governance for the host tenant itself and uses the offline "
        "lexical embedding instead of an in-memory store override; test only",
        "applications/local_workspace_application/tests/workspaces/test_managed_workspace_api.py",
    ),
    (
        _H_18A748188,
        "applications/local_workspace_application/tests/workspaces/test_web_url_end_to_end.py",
        "AFS-W3-22-P15 #1934: the rag_e2e_bundle fixture sets the host tenant, the OTLP loopback endpoint and the "
        "test ingest governance seed, so the strict host boots; test only; replay: 2 of 3 tests pass, "
        "test_web_url_end_to_end_real_rag_ask_proof errors in setup with "
        "local_workspace_host_tenant_authority_missing and is not claimed",
        "applications/local_workspace_application/tests/workspaces/test_web_url_end_to_end.py",
    ),
    (
        _H_621C7B920,
        "applications/local_workspace_application/tests/workspaces/test_workspace_lifecycle.py",
        "AFS-W3-22-P17 #1951: the lifecycle test opens every host on one file-backed durable store with the host "
        "tenant, as strict composition requires; test only",
        "applications/local_workspace_application/tests/workspaces/test_workspace_lifecycle.py",
    ),
    (
        _H_CAE11076D,
        "applications/local_workspace_application/workspaces/ask_service.py",
        "AFS-W3-22-P16 #1936: the ask task is built with canonical_identity=lkw_request_identity(tenant, "
        "lkw.managed_workspace)",
        "applications/local_workspace_application/tests/workspaces/test_ask_workspace_contract.py",
    ),
    (
        _H_CAE11076D,
        "applications/local_workspace_application/workspaces/document_indexing.py",
        "AFS-W3-22-P16 #1936: the indexing task is built with canonical_identity=lkw_request_identity(tenant, "
        "lkw.managed_workspace); imports and one error line are reformatted",
        "applications/local_workspace_application/tests/workspaces/test_managed_file_intake.py",
    ),
    (
        _H_CAE11076D,
        "applications/local_workspace_application/workspaces/hybrid_ask_execution.py",
        "AFS-W3-22-P16 #1936: the hybrid ask task is built with canonical_identity=lkw_request_identity(tenant, "
        "lkw.managed_workspace); imports are reordered",
        "applications/local_workspace_application/tests/workspaces/test_ask_workspace_contract.py",
    ),
    (
        _H_5F88E8110,
        "intergrax/agents/persistence/checkpoint_store.py",
        "ECS-S5-42-P31 #1948: a stored checkpoint that does not parse or validate rolls the transaction back and "
        "raises CheckpointDurableCorruptionError",
        "tests/unit/agents/persistence/test_ecs_s5_42_p31_persistence_fixes.py",
    ),
    (
        _H_5F88E8110,
        "intergrax/agents/persistence/compensation_queue_store.py",
        "ECS-S5-42-P31 #1948: the in-memory store keeps the first job per tenant and idempotency key (setdefault) "
        "instead of replacing it",
        "tests/unit/agents/persistence/test_ecs_s5_42_p31_persistence_fixes.py",
    ),
    (
        _H_D1A42578C,
        "intergrax/agents/persistence/compensation_queue_worker.py",
        "ECS-S5-42-P25 #1927: compensation jobs are claimed one at a time so each holds its lease only while it runs; "
        "a failed job is logged and reported as failed without aborting the rest, and a job whose execution raised "
        "keeps its unresolved claim and is quarantined as uncertain when the lease expires",
        "tests/unit/agents/persistence/test_compensation_queue_worker.py",
    ),
    (
        _H_5F88E8110,
        "intergrax/applications/_shared/queue_worker_wiring.py",
        "ECS-S5-42-P31 #1948: the wiring tracks the clients it opened and closes them when a later wiring step fails",
        "tests/unit/applications/test_ecs_s5_42_p31_queue_worker_wiring_cleanup.py",
    ),
    (
        _H_B534A3AA8,
        "intergrax/autonomous_work/work_stage_capability_loop.py",
        "AFS-W2-08-P39 #1785: the capability loop no longer imports the runtime default execution identity authority; "
        "it takes an ExecutionIdentityAuthorityPort as a constructor argument and mints execution identities through "
        "it (the contract port lives in intergrax.contracts)",
        "tests/integration/autonomous_work/test_capability_discovery_closed_loop.py",
    ),
    (
        _H_448058CB2,
        "intergrax/contracts/delegated_execution_provider.py",
        "ECS-S5-42-P32 #1955: docstring only; the request digest deliberately excludes tenant_id (it is persisted in "
        "every invocation binding and re-verified on load); the digest value is unchanged",
        "tests/unit/runtime/execution/test_delegated_execution_provider.py",
    ),
    (
        _H_B24AE8240,
        "intergrax/contracts/tools/marketplace_gap_acquisition_strategy.py",
        "AFS-W3-22-P13 #1925: new neutral identity of the marketplace gap acquisition strategy, one definition shared "
        "by the marketplace engine and the tools layer (the value is unchanged)",
        "tests/unit/tools/test_marketplace_qualified_capability_binding_provider.py",
    ),
    (
        _H_448058CB2,
        "intergrax/distributed/providers/redis_idempotency_store.py",
        "ECS-S5-42-P32 #1955: hash fields are read by bytes or str keys (decode_responses clients); a cluster client "
        "or a CROSSSLOT rejection makes a two-key legacy claim raise RedisClusterLegacyGuardError before any row is "
        "written; operation identity is checked before ownership",
        "tests/unit/runtime/tools/test_ecs_s5_42_p32_redis_str_keys_active_claim_parity_cluster.py",
    ),
    (
        _H_5F88E8110,
        "intergrax/experiments/store.py",
        "ECS-S5-42-P31 #1948: the decision write takes the write lock before it reads (BEGIN IMMEDIATE), so merged "
        "notes cannot go stale",
        "tests/unit/experiments/test_ecs_s5_42_p31_set_decision_write_lock.py",
    ),
    (
        _H_56F6F6797,
        "intergrax/fastapi_core/execution/adapters/in_flight_adapter.py",
        "ECS-S5-42-P20 #1921 (net since the window base): the in-flight execution adapter decorator counts dispatches "
        "in progress, refuses new ones after stop_intake, serves as an active work source for the hosted shutdown "
        "drain, and its releases run even when the inner shutdown raises",
        "tests/unit/applications/test_in_flight_adapter_shutdown_release.py",
    ),
    (
        _H_19BEBB820,
        "intergrax/integrations/providers/collaboration_suite/google_workspace/__init__.py",
        "AFS-W3-22-P11 #1915: the package exports GoogleWorkspaceCollaborationSuiteClient; export only",
        "tests/unit/integrations/providers/test_conversation_channel_providers.py",
    ),
    (
        _H_19BEBB820,
        "intergrax/integrations/providers/conversation_channel/_shared_row.py",
        "AFS-W3-22-P11 #1915: new helper that contributes the conversation_channel category to a row owned by "
        "notification_channel; the row factory dispatches on integration_category and the owning factory never "
        "receives that keyword",
        "tests/unit/integrations/providers/conversation_channel/test_notification_owned_rows.py",
    ),
    (
        _H_19BEBB820,
        "intergrax/integrations/providers/conversation_channel/discord/register.py",
        "AFS-W3-22-P11 #1915: the discord conversation package augments the discord row owned by notification_channel "
        "(idempotent) instead of registering its own manifest",
        "tests/unit/integrations/providers/conversation_channel/test_notification_owned_rows.py",
    ),
    (
        _H_19BEBB820,
        "intergrax/integrations/providers/conversation_channel/register_all.py",
        "AFS-W3-22-P11 #1915: new entry that adds conversation_channel to the notification-owned rows (slack, teams, "
        "discord, telegram)",
        "tests/unit/integrations/providers/conversation_channel/test_notification_owned_rows.py",
    ),
    (
        _H_19BEBB820,
        "intergrax/integrations/providers/conversation_channel/slack/register.py",
        "AFS-W3-22-P11 #1915: the slack conversation package augments the slack row owned by notification_channel "
        "(idempotent) instead of registering its own manifest",
        "tests/unit/integrations/providers/conversation_channel/slack/test_registry_boundaries.py",
    ),
    (
        _H_19BEBB820,
        "intergrax/integrations/providers/conversation_channel/teams/register.py",
        "AFS-W3-22-P11 #1915: the teams conversation package augments the teams row owned by notification_channel "
        "(idempotent) instead of registering its own manifest",
        "tests/unit/integrations/providers/conversation_channel/test_notification_owned_rows.py",
    ),
    (
        _H_19BEBB820,
        "intergrax/integrations/providers/conversation_channel/telegram/register.py",
        "AFS-W3-22-P11 #1915: the telegram conversation package augments the telegram row owned by "
        "notification_channel (idempotent) instead of registering its own manifest",
        "tests/unit/integrations/providers/conversation_channel/test_notification_owned_rows.py",
    ),
    (
        _H_C627DC172,
        "intergrax/integrations/providers/delegated_execution/subprocess/provider.py",
        "ECS-S5-42-P26 #1929: a worker that completed with a failing exit or bad output ends as UNKNOWN with a "
        "completion time, no longer FAILED, because its effects may exist",
        "tests/unit/runtime/execution/test_delegated_execution_subprocess_provider_s2d.py",
    ),
    (
        _H_C627DC172,
        "intergrax/integrations/providers/document_store/cassandra/adapter.py",
        "ECS-S5-42-P26 #1929: the Cassandra document store declares survives_process_restart as true (AFS-W2-03-P12 "
        "#1810) and now serves keyset query pages: a bounded limit, `next_cursor` from a signed cursor codec bound to "
        "partition, prefix and upper bound, and a refusal of data_equalities and sort queries",
        "tests/unit/integrations/providers/document_store/test_cassandra.py",
    ),
    (
        _H_C627DC172,
        "intergrax/integrations/providers/document_store/cassandra/client.py",
        "ECS-S5-42-P26 #1929: the CQL client reads a partition in clustering order with bound-parameter lower, after "
        "and upper bounds (prepared statements per bound combination) so paging does not rescan; formatting and "
        "typing modernised",
        "tests/unit/integrations/providers/document_store/test_cassandra.py",
    ),
    (
        _H_19BEBB820,
        "intergrax/integrations/providers/notification_channel/telegram/__init__.py",
        "AFS-W3-22-P11 #1915: the package exports create_telegram_notification_channel; the rest is line wrapping",
        "tests/unit/integrations/providers/notification_channel/test_webhook.py",
    ),
    (
        _H_19BEBB820,
        "intergrax/integrations/registry/bootstrap_core.py",
        "AFS-W3-22-P11 #1915: the core bootstrap also contributes the slack conversation channel to the slack row",
        "tests/unit/integrations/providers/conversation_channel/slack/test_registry_boundaries.py",
    ),
    (
        _H_19BEBB820,
        "intergrax/integrations/registry/bootstrap_extended.py",
        "AFS-W3-22-P11 #1915: the extended bootstrap registers the notification-owned conversation contributions; the "
        "rest is import wrapping",
        "tests/unit/integrations/providers/conversation_channel/test_notification_owned_rows.py",
    ),
    (
        _H_19BEBB820,
        "intergrax/integrations/registry/catalog.py",
        "AFS-W3-22-P11 #1915: the catalog gains a registration sink and a contribution path, so the slack, teams, "
        "discord and telegram conversation packages add the conversation_channel category and contract spec to the "
        "row owned by their notification_channel package instead of registering a second row; the rest is format",
        "tests/unit/integrations/providers/conversation_channel/test_notification_owned_rows.py",
    ),
    (
        _H_B24AE8240,
        "intergrax/marketplace/acquisition/uca_acquisition_strategy.py",
        "AFS-W3-22-P13 #1925: the engine imports the strategy id from the neutral contract instead of defining it; "
        "the rest is format",
        "tests/unit/tools/test_marketplace_qualified_capability_binding_provider.py",
    ),
    (
        _H_C1A4E3841,
        "intergrax/memory/stores/sqlite_experience_consent_registry.py",
        "AHS-XP-03 #1891 and ECS-S2-01-F2 #1931: the SQLite consent registry (consents and revocations survive a new "
        "instance) keeps a store version in PRAGMA user_version; version 0 is adopted as 1, any other value is "
        "refused",
        "tests/unit/memory/test_experience_consent_registry.py",
    ),
    (
        _H_C1A4E3841,
        "intergrax/memory/stores/sqlite_trusted_experience_store.py",
        "AHS-XP-03 #1891 and ECS-S2-01-F2 #1931: the SQLite trusted experience store (every statement keyed by tenant "
        "and workspace) writes a payload schema_version; rows without it are read as v1, any other version is refused",
        "tests/unit/memory/test_sqlite_trusted_experience_store.py",
    ),
    (
        _H_CAE11076D,
        "intergrax/memory/stores/sqlite_user_profile_store.py",
        "AFS-W3-22-P16 #1936: the store shares one connection across threads (check_same_thread=False) and every use "
        "holds an RLock",
        "tests/unit/memory/test_sqlite_user_profile_store.py",
    ),
    (
        _H_E8D67040E,
        "intergrax/platform/enterprise_audit/data/changed_since_impact_map.v1.json",
        "AFS-W3-22-P18 #1939: maps the marketplace acquisition strategy to ENT-A-PLG-01..03 and further PDC-touched "
        "modules to their domain checks",
        "tests/qualification/ent_audit_x/unit/test_changed_since_impact_map.py",
    ),
    (
        _H_E8D67040E,
        "intergrax/platform/enterprise_audit/impact_map.py",
        "AFS-W3-22-P18 #1939: the impact map lists the marketplace gap acquisition strategy under ENT-A-PLG-01..03 "
        "(proved by the ebh_5 one-pass entrypoint) and the PDC-touched modules under their domain checks",
        "tests/qualification/ent_audit_x/unit/test_changed_since_impact_map.py; "
        "tests/qualification/ebh_5/test_ebh_5_factory_rpl_one_pass.py",
    ),
    (
        _H_5227DD463,
        "intergrax/queueing/providers/document_store/colocated_worker.py",
        "ECS-S5-42-P20 #1921 and ECS-S5-42-P29 #1941: the consumer survives a failed iteration; the claim lease (300 "
        "s) is not renewed while a handler runs, and a handler that outlives it is detected "
        "(lease_expired_during_handler)",
        "tests/unit/queueing/test_document_store_worker_loop_resilience.py",
    ),
    (
        _H_C4DD28946,
        "intergrax/runtime/adaptive/agent_design_search/contracts.py",
        "AHS-W2-01 #1945: adds the declared configuration surface contracts (tool policy declaration and the declared "
        "surface, data only, extra fields forbidden)",
        "tests/unit/runtime/adaptive/agent_design_search/test_ahs_w2_01_static_gate.py",
    ),
    (
        _H_C4DD28946,
        "intergrax/runtime/adaptive/agent_design_search/experience_strategy.py",
        "AHS-W2-01 #1945: recalled drafts whose executed digest is blocked are dropped before annotation",
        "tests/unit/runtime/adaptive/agent_design_search/test_ahs_w2_01_static_gate.py",
    ),
    (
        _H_C4DD28946,
        "intergrax/runtime/adaptive/agent_design_search/static_gate.py",
        "AHS-W2-01 #1945: the static gate validates every declared reference before dispatch, and the configuration "
        "digest covers the declared surface; a separate executed digest covers only the values that run",
        "tests/unit/runtime/adaptive/agent_design_search/test_ahs_w2_01_static_gate.py",
    ),
    (
        _H_C4DD28946,
        "intergrax/runtime/adaptive/agent_design_search/w2_search.py",
        "AHS-W2-01 #1945: the search gates drafts against the baseline and de-duplicates on the executed values, so a "
        "declared surface cannot make an identical run distinct",
        "tests/unit/runtime/adaptive/agent_design_search/test_ahs_w2_01_static_gate.py",
    ),
    (
        _H_0D9B8DD7C,
        "intergrax/runtime/diagnostics/diagnostic_subsystem_failure_evidence.py",
        "AFS-W3-22-P24: when the persistence boundary refuses a repeated failure record, the already accepted record "
        "of the same execution is returned if it reports the same failure (first record authoritative, same tenant "
        "only); a record that differs in anything but the observation time still raises",
        "tests/unit/runtime/diagnostics/test_diagnostic_subsystem_failure_evidence.py",
    ),
    (
        _H_5F88E8110,
        "intergrax/runtime/enterprise_reliability/sqlite_provider_invocation_store.py",
        "ECS-S5-42-P26 #1929 and ECS-S5-42-P31 #1948: the v1 schema is created in one write transaction re-checked "
        "under the lock, the WAL switch retries a bounded number of times, and an outcome without an intent row is "
        "accepted by contract (only a conflicting final outcome or another tenant's invocation is rejected)",
        "tests/unit/runtime/test_ecs_s5_42_p31_sqlite_stores.py",
    ),
    (
        _H_9C207B42B,
        "intergrax/runtime/execution/budget/aggregate_accounting.py",
        "ECS-S5-42-P22 #1922 and AFS-W3-22-P21 #1950: usage token counts are validated once before the record is "
        "frozen; typing fixes without a behavior change",
        "tests/unit/runtime/execution/budget/test_ecs_s5_42_p22_usage_validation.py",
    ),
    (
        _H_1898E587E,
        "intergrax/runtime/execution/budget/consumption.py",
        "ECS-S5-42-P27 #1942: the governed consumption helpers record each call and its token usage for the active "
        "step",
        "tests/unit/runtime/execution/budget/test_ecs_s5_42_p27_budget_fixes.py",
    ),
    (
        _H_9C207B42B,
        "intergrax/runtime/execution/budget/execution_usage_records.py",
        "AFS-W3-22-P21 #1950: the run id is typed as RunId when the execution id is derived; typing only",
        "tests/unit/runtime/execution/budget/test_ecs_s5_42_p22_usage_validation.py",
    ),
    (
        _H_1898E587E,
        "intergrax/runtime/execution/budget/ledger.py",
        "ECS-S5-42-P24 #1926 and ECS-S5-42-P27 #1942: a reservation can be released only after all its child "
        "reservations were released; limits are per process",
        "tests/unit/runtime/execution/budget/test_ecs_s5_42_p27_budget_fixes.py",
    ),
    (
        _H_1898E587E,
        "intergrax/runtime/execution/budget/persistence.py",
        "ECS-S5-42-P24 #1926 and ECS-S5-42-P27 #1942: snapshot fields reject booleans, negative and non-finite "
        "numbers with RunBudgetLedgerSnapshotError",
        "tests/unit/runtime/execution/budget/test_ecs_s5_42_p27_budget_fixes.py",
    ),
    (
        _H_9C207B42B,
        "intergrax/runtime/execution/budget/price_table.py",
        "AFS-W3-22-P21 #1950: the price table checks that providers is a list and reads the rates once; typing fixes, "
        "same results",
        "tests/unit/runtime/execution/budget/test_ahs_xp_02_price_table_and_durable_owner.py",
    ),
    (
        _H_9C207B42B,
        "intergrax/runtime/execution/budget/sqlite_accounting_store.py",
        "AFS-W3-22-P21 #1950: typing only: the context manager exit accepts object arguments",
        "tests/unit/runtime/execution/budget/test_ahs_xp_02_price_table_and_durable_owner.py",
    ),
    (
        _H_1898E587E,
        "intergrax/runtime/execution/budget/step_usage.py",
        "ECS-S5-42-P27 #1942: a per-step recorder bound to the step's own context counts every governed call and "
        "token usage; a call without reported usage makes the step usage unknown, never under-counted",
        "tests/unit/runtime/execution/budget/test_ecs_s5_42_p27_budget_fixes.py",
    ),
    (
        _H_64FBA7A67,
        "intergrax/runtime/execution/delegated_execution/correlation_persistence.py",
        "AFS-W2-03-P15 #1868, ECS-S5-42-P26 #1929 and ECS-S5-42-P28 #1943: the correlation store derives its "
        "durability from the injected store, carries an indexed query_tenant_id, and reports undecodable backfill "
        "rows with DelegatedCorrelationBackfillCorruptRowsError (corrupt rows are not modified, the cursor resumes "
        "the scan)",
        "tests/unit/runtime/execution/test_delegated_execution_query.py",
    ),
    (
        _H_64FBA7A67,
        "intergrax/runtime/execution/delegated_execution/correlation_query_persistence.py",
        "ECS-S5-42-P26 #1929 and ECS-S5-42-P28 #1943: a query skips rows indexed to another tenant without decoding "
        "them, and a legacy undecodable payload is attributed to a tenant only by a best-effort hint, otherwise it "
        "fails closed",
        "tests/unit/runtime/execution/test_delegated_execution_query.py",
    ),
    (
        _H_C627DC172,
        "intergrax/runtime/execution/delegated_execution/local_provider.py",
        "ECS-S5-42-P26 #1929: a delegate that was invoked and then timed out or raised ends as UNKNOWN, no longer "
        "FAILED, because its effects may exist",
        "tests/unit/runtime/execution/test_delegated_execution_provider.py",
    ),
    (
        _H_9C207B42B,
        "intergrax/runtime/execution/root_execution_production_composition.py",
        "AFS-W3-22-P21 #1950: requested configuration is typed as object values and max_parallel_nodes is checked to "
        "be an int that is not a bool",
        "tests/integration/runtime/adaptive/agent_design_search/test_production_execution_path.py",
    ),
    (
        _H_5F88E8110,
        "intergrax/runtime/execution/sqlite_decision_checkpoint_persistence.py",
        "ECS-S5-42-P31 #1948: a checkpoint blob update also increments snapshot_revision",
        "tests/unit/runtime/test_ecs_s5_42_p31_sqlite_stores.py",
    ),
    (
        _H_5227DD463,
        "intergrax/runtime/governance/sqlite_stage_approval_store.py",
        "ECS-S5-42-P29 #1941: the self-approval refusal compares identities trimmed, NFKC-normalised and casefolded; "
        "stored identities stay as given",
        "tests/unit/runtime/governance/test_sqlite_stage_approval_store.py",
    ),
    (
        _H_5227DD463,
        "intergrax/runtime/nexus/agents/catalog_declarative_invoker.py",
        "ECS-S5-42-P29 #1941: the run's session user lives in a per-run context binding, never in the shared binding "
        "object, so one invoker serves concurrent runs",
        "tests/unit/agents/persistence/test_catalog_declarative_invoker.py",
    ),
    (
        _H_1898E587E,
        "intergrax/runtime/nexus/engine/runtime_state.py",
        "ECS-S5-42-P27 #1942: run totals overwrite the answer stats only when a registered adapter made a call; "
        "otherwise the measured or unknown stats stay",
        "tests/unit/runtime/nexus/engine/test_ecs_s5_42_p27_finalize_llm_tracker.py",
    ),
    (
        _H_9C207B42B,
        "intergrax/runtime/nexus/retry/retry_types.py",
        "AFS-W3-22-P21 #1950: RetryRecord is the Task contract's TaskRetryRecord instead of a field-for-field copy",
        "tests/unit/runtime/nexus/retry/test_retry_coordinator.py",
    ),
    (
        _H_D1A42578C,
        "intergrax/runtime/nexus/tools/invoker.py",
        "ECS-S5-42-P21 #1920 and P25 #1927 (net since the window base): a swap drains the in-flight attempts within "
        "the bounded drain and retires the invoker atomically, on expiry it fails with the typed timeout error and "
        "leaves pool, boundary and admission untouched; an attempt refused because the invoker or its boundary no "
        "longer admits is reported as NOT_STARTED, not UNCERTAIN; every physical submit is admitted, a stale claim is "
        "not retried, and one terminal classification covers a failed physical attempt",
        "tests/unit/runtime/nexus/tools/test_ecs_s5_42_p25_admission_every_attempt.py",
    ),
    (
        _H_1898E587E,
        "intergrax/runtime/nexus/uaep/uaep_executor.py",
        "ECS-S5-42-P27 #1942: the executor finalizes the LLM tracker on the answer",
        "tests/unit/runtime/nexus/engine/test_ecs_s5_42_p27_finalize_llm_tracker.py",
    ),
    (
        _H_0D9B8DD7C,
        "intergrax/runtime/observability/reconstruction/bundleless_policy_decisions.py",
        "AFS-W3-22-P24: the bundleless reconstruction admits the PRE_MODEL engine rules that evidence callers record "
        "(default.pre_llm_allow, default.pre_llm_context, default.pre_model_agent_id, reasoning.planner_model_denied)",
        "tests/unit/runtime/observability/reconstruction/test_decision_provenance_bundleless.py",
    ),
    (
        _H_5227DD463,
        "intergrax/runtime/policy/runtime_policy_engine.py",
        "ECS-S5-42-P29 #1941: a bound engine stamps the admitted policy bundle (id, version, digest) on meaningful "
        "side effect decisions; an unbound engine stamps none",
        "tests/unit/runtime/policy/test_meaningful_side_effect_bundle_provenance.py",
    ),
    (
        _H_5227DD463,
        "intergrax/runtime/resilience/dependency_attempt_execution_boundary.py",
        "ECS-S5-42-P21 #1920 and ECS-S5-42-P29 #1941: a wait on a permit release is bounded (30 s); on expiry the "
        "release is not reported as done and the permit stays accounted until it really finishes",
        "tests/unit/runtime/resilience/test_dependency_attempt_boundary_release_leak.py",
    ),
    (
        _H_5F88E8110,
        "intergrax/runtime/task_memory/stores/sqlite_task_memory_store.py",
        "ECS-S5-42-P31 #1948: the prefix listing escapes LIKE wildcards and the backslash (ESCAPE clause), so a "
        "prefix matches literally",
        "tests/unit/runtime/test_ecs_s5_42_p31_sqlite_stores.py",
    ),
    (
        _H_448058CB2,
        "intergrax/runtime/tools/in_memory_idempotency_store.py",
        "ECS-S5-42-P32 #1955: operation identity is checked before ownership in the active-claim path",
        "tests/unit/runtime/tools/test_ecs_s5_42_p32_redis_str_keys_active_claim_parity_cluster.py; "
        "tests/unit/runtime/tools/test_pcm_side_effect_coordination.py",
    ),
    (
        _H_448058CB2,
        "intergrax/runtime/tools/sqlite_idempotency_store.py",
        "ECS-S5-42-P32 #1955: operation identity is checked before ownership in the active-claim path",
        "tests/unit/runtime/tools/test_ecs_s5_42_p32_redis_str_keys_active_claim_parity_cluster.py; "
        "tests/unit/runtime/tools/test_pcm_side_effect_coordination.py",
    ),
    (
        _H_5227DD463,
        "intergrax/skills/registry/bootstrap.py",
        "ECS-S5-42-P29 #1941: the shipped skill bundle registration is thread-safe (RLock) and its latch holds only "
        "while the catalog still has every shipped bundle",
        "tests/unit/skills/test_harness_reliability_smoke.py",
    ),
    (
        _H_B24AE8240,
        "intergrax/tools/marketplace_qualified_capability_binding_provider.py",
        "AFS-W3-22-P13 #1925: the tools layer takes the strategy id from the neutral contract and no longer imports "
        "the marketplace engine; the rest is import order and format",
        "tests/unit/tools/test_marketplace_qualified_capability_binding_provider.py",
    ),
    (
        _H_B24AE8240,
        "intergrax/tools/marketplace_qualified_capability_qualification_provider.py",
        "AFS-W3-22-P13 #1925: the tools layer takes the strategy id from the neutral contract and no longer defines "
        "it; the rest is format",
        "tests/unit/tools/test_marketplace_qualified_capability_binding_provider.py",
    ),
    (
        _H_B24AE8240,
        "intergrax/tools/marketplace_qualified_tool_execution_intent_preparation.py",
        "AFS-W3-22-P13 #1925: the intent preparation takes the strategy id from the neutral contract; the rest is "
        "import order",
        "tests/unit/tools/test_marketplace_qualified_capability_binding_provider.py",
    ),
    (
        _H_B24AE8240,
        "intergrax/tools/marketplace_qualified_tool_stage_context_resolver.py",
        "AFS-W3-22-P13 #1925: the stage context resolver takes the strategy id from the neutral contract instead of "
        "defining it",
        "tests/unit/tools/test_marketplace_qualified_capability_binding_provider.py",
    ),
)
