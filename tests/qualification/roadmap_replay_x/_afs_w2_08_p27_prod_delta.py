# © Artur Czarnecki. All rights reserved.

"""AFS-W2-08-P27 production delta disposition (SQLite schema migrations run under one write lock, #1755)."""

from __future__ import annotations

from typing import Final

# Squash-merge commit of #1755 on `development`; the evidence below is part of that commit. Path-exact; not an
# independent replay.
AFS_W2_08_P27_QUALIFICATION_HEAD: Final[str] = "ca45bab16b9e414e9f1001d458533c2721210242"

_EV_RACE: Final[str] = "tests/unit/runtime/persistence/test_sqlite_schema_migration_race.py"

_STORE_DISPOSITION: Final[str] = (
    "AFS-W2-08-P27 #1755: the store's schema setup runs under BEGIN IMMEDIATE through locked_schema_migration, "
    "so two first openers of one database file cannot both see a column missing and race on ALTER TABLE; "
    "table layout and store behaviour after setup are unchanged"
)

AFS_W2_08_P27_PROD_DELTA_BATCHES: Final[tuple[tuple[str, ...], ...]] = (
    (
        "intergrax/agents/persistence/checkpoint_store.py",
        "intergrax/agents/persistence/compensation_queue_store.py",
        "intergrax/runtime/context_lifecycle/sqlite_repository.py",
        "intergrax/runtime/execution/sqlite_decision_checkpoint_persistence.py",
        "intergrax/runtime/human/store.py",
        "intergrax/runtime/task_memory/stores/sqlite_task_memory_store.py",
        "intergrax/runtime/tools/sqlite_idempotency_store.py",
        _STORE_DISPOSITION,
        _EV_RACE,
    ),
    (
        "intergrax/experiments/store.py",
        "intergrax/runtime/long_running/store.py",
        _STORE_DISPOSITION,
        _EV_RACE,
    ),
    (
        "intergrax/utils/sqlite_schema_migration.py",
        "AFS-W2-08-P27 #1755: new locked_schema_migration context manager; it runs its body in one BEGIN IMMEDIATE "
        "transaction on the caller's connection (commit on return, rollback on error, connection stays open)",
        _EV_RACE,
    ),
)
