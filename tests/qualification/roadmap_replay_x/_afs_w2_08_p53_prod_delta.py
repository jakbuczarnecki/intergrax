# © Artur Czarnecki. All rights reserved.

"""AFS-W2-08-P53 production delta dispositions for paths changed by merged PRs after their last covered head.

Each row describes the net change of the path since the ledger window base (or since its previous row where
that is newer) and names the PR. The head of a row is the squash-merge commit on `development` of the latest
PR that changed the path. The evidence file is part of that PR or already existed and exercises the module; the
evidence files of this module were run together with the ledger files. Path-exact; not an independent replay.
"""

from __future__ import annotations

from typing import Final

_H_56F6F6797: Final[str] = (
    "56f6f67977bf3787e06c9ffbea0f9b2e31332e2c"  # ECS-S5-42-P20: consumer survives a failed iteration; adapter releases
)
_H_19BEBB820: Final[str] = (
    "19bebb8209cf78f4b5c3a98f6b61a40d7907e7f6"  # AFS-W3-22-P11: align provider conformance tests with current contracts
)
_H_2F77A1645: Final[str] = (
    "2f77a1645dad2eb1b2f85fa0a8d74d98ed19fbf5"  # ECS-S5-42-P22: validate model usage before append; one id namespace fo
)
_H_D1A42578C: Final[str] = (
    "d1a42578cfb13a424b4e73997d29d4af2f475655"  # ECS-S5-42-P25: admit every physical submit, atomic redrive reconcile,
)
_H_3999A1CE9: Final[str] = (
    "3999a1ce914862caad32b0fa792015274715a1b1"  # ECS-S5-42-P21: in-flight set race, boundary release leak, interleaving
)
_H_B24AE8240: Final[str] = (
    "b24ae824087336e0aa646430704180892d392bac"  # AFS-W3-22-P13: neutral gap acquisition strategy id; tools stop importi
)
_H_F6EE098F5: Final[str] = (
    "f6ee098f551124786ada7ad05329e86de70e0f57"  # ECS-S5-42-P24: exclusive reservation holds, locked durable budget pers
)
_H_C627DC172: Final[str] = (
    "c627dc172d11a3a27f87c3c32ef4fc77605cd6cf"  # ECS-S5-42-P26: fix Cassandra query paging, tenant-scoped correlation r
)
_H_C1A4E3841: Final[str] = (
    "c1a4e38412afae33270938a619e4fdcf7d801542"  # ECS-S2-01-F2: classify trusted experience and consent stores as persis
)

AFS_W2_08_P53_QUALIFICATION_HEADS: Final[frozenset[str]] = frozenset(
    {
        _H_56F6F6797,
        _H_19BEBB820,
        _H_2F77A1645,
        _H_D1A42578C,
        _H_3999A1CE9,
        _H_B24AE8240,
        _H_F6EE098F5,
        _H_C627DC172,
        _H_C1A4E3841,
    }
)

AFS_W2_08_P53_PROD_DELTA_ROWS: Final[tuple[tuple[str, str, str, str], ...]] = (
    (
        _H_56F6F6797,
        "intergrax/fastapi_core/execution/adapters/in_flight_adapter.py",
        "ECS-S5-42-P20 #1921 (net since the window base): the in-flight execution adapter decorator counts dispatches "
        "in progress, refuses new ones after stop_intake, serves as an active work source for the hosted shutdown "
        "drain, and its releases run even when the inner shutdown raises",
        "tests/unit/applications/test_in_flight_adapter_shutdown_release.py",
    ),
    (
        _H_56F6F6797,
        "intergrax/queueing/providers/document_store/colocated_worker.py",
        "ECS-S5-42-P20 #1921: the colocated worker consumer survives a failed iteration, and a claim slot held by the "
        "caller is handed over to the claimed rows; the claim failure path releases the slot",
        "tests/unit/queueing/test_document_store_worker_loop_resilience.py",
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
        _H_2F77A1645,
        "intergrax/runtime/execution/budget/aggregate_accounting.py",
        "AHS-XP-02 #1886, ECS-S5-42-P9 #1892 and ECS-S5-42-P22 #1922 (net since the window base): new Execution-owned "
        "aggregate accounting port and price source; search-wide consumption is accounted as append-only canonical "
        "records, totals are re-derivable from the executions' per-model usage and the price source (verify fails on "
        "a mismatch), the port holds no budget of its own, an execution of unknown cost is reported, and model usage "
        "is validated before it is appended with one id namespace for reserve and model calls",
        "tests/unit/runtime/execution/budget/test_ecs_s5_42_p22_usage_validation.py",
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
        _H_D1A42578C,
        "intergrax/runtime/tools/sqlite_idempotency_store.py",
        "ECS-S5-42-P25 #1927: the SQLite tool idempotency ledger migrates its schema under the locked schema "
        "migration helper; the rest is import order and typing",
        "tests/unit/runtime/tools/test_ecs_s5_42_p25_redrive_and_legacy_key.py",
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
        _H_D1A42578C,
        "intergrax/distributed/providers/redis_idempotency_store.py",
        "ECS-S5-42-P25 #1927: the Redis ledger reconciles a redrive in one atomic script and its acquire script fails "
        "closed with a legacy-key outcome when a row exists under the pre tenant-escape key encoding, since that row "
        "may belong to another tenant; typing modernised",
        "tests/unit/runtime/tools/test_ecs_s5_42_p25_redrive_and_legacy_key.py",
    ),
    (
        _H_3999A1CE9,
        "intergrax/runtime/resilience/dependency_attempt_execution_boundary.py",
        "AFS-W2-08-P42 #1812, AFS-W2-08-P48 #1817 and ECS-S5-42-P21 #1920 (net since the window base): a shutdown "
        "that wins the race surfaces DependencyAttemptExecutionBoundaryClosedError instead of a private exception or "
        "a foreign CancelledError, and drain waits for active acquire calls and pending acquire terminals so a permit "
        "release is never lost; a permit release whose scheduling fails clears its attempt record so the drain does "
        "not wait for it, and a failed scheduling is reported as a lifecycle failure",
        "tests/unit/runtime/resilience/test_dependency_attempt_boundary_release_leak.py",
    ),
    (
        _H_B24AE8240,
        "intergrax/contracts/tools/marketplace_gap_acquisition_strategy.py",
        "AFS-W3-22-P13 #1925: new neutral identity of the marketplace gap acquisition strategy, one definition shared "
        "by the marketplace engine and the tools layer (the value is unchanged)",
        "tests/unit/tools/test_marketplace_qualified_capability_binding_provider.py",
    ),
    (
        _H_B24AE8240,
        "intergrax/marketplace/acquisition/uca_acquisition_strategy.py",
        "AFS-W3-22-P13 #1925: the engine imports the strategy id from the neutral contract instead of defining it; "
        "the rest is format",
        "tests/unit/tools/test_marketplace_qualified_capability_binding_provider.py",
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
    (
        _H_F6EE098F5,
        "intergrax/runtime/execution/budget/ledger.py",
        "ECS-S5-42-P24 #1926: a reservation holds its amount exclusively on the record that reserves each dimension "
        "(never on a shared parent), holds are rebuilt from the records, children are settled before their parents, "
        "and a consumption already spent is still part of the hold; an over-reservation, a duplicate grant or an "
        "unknown reservation is refused",
        "tests/unit/runtime/execution/budget/test_ecs_s5_42_p24_ledger_holds.py",
    ),
    (
        _H_F6EE098F5,
        "intergrax/runtime/execution/budget/persistence.py",
        "ECS-S5-42-P24 #1926: one lock spans mutating the ledger and persisting it, so two threads of one run no "
        "longer persist the same state twice, and a ledger superseded by a newer attempt of the Run is fenced and "
        "never writes",
        "tests/unit/runtime/execution/budget/test_ecs_s5_42_p24_durable_ledger.py",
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
        _H_C627DC172,
        "intergrax/runtime/enterprise_reliability/sqlite_provider_invocation_store.py",
        "ECS-S5-42-P26 #1929: the v1 schema is created in one BEGIN IMMEDIATE transaction re-checked under the write "
        "lock, so a parallel first start never sees a partial schema; the WAL switch retries a bounded number of "
        "times while the database is locked",
        "tests/unit/runtime/enterprise_reliability/test_sqlite_provider_invocation_store_schema_init.py",
    ),
    (
        _H_C627DC172,
        "intergrax/runtime/execution/delegated_execution/correlation_persistence.py",
        "AFS-W2-03-P15 #1868 and ECS-S5-42-P26 #1929: the durability of the delegated correlation store is derived "
        "from the injected document store, and every record also carries an indexed `query_tenant_id`",
        "tests/unit/runtime/execution/test_delegated_execution_query.py",
    ),
    (
        _H_C627DC172,
        "intergrax/runtime/execution/delegated_execution/correlation_query_persistence.py",
        "ECS-S5-42-P26 #1929: a correlation query skips rows indexed to another tenant without decoding their "
        "payload; rows of the same tenant and legacy rows without the index are still decoded and fail closed",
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
        _H_C627DC172,
        "intergrax/integrations/providers/delegated_execution/subprocess/provider.py",
        "ECS-S5-42-P26 #1929: a worker that completed with a failing exit or bad output ends as UNKNOWN with a "
        "completion time, no longer FAILED, because its effects may exist",
        "tests/unit/runtime/execution/test_delegated_execution_subprocess_provider_s2d.py",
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
)
