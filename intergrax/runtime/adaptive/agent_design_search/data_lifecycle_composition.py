# © Artur Czarnecki. All rights reserved.

"""LAB composition of the ADAS data lifecycle: retention, legal hold and purge (AHS-W6-06).

One function wires ``AdasDataLifecycleService`` over the durable stores of the LAB host, including the
promotion journal it reads so that a candidate of an unfinished promotion is kept. It only builds:
composing deletes nothing, and every hold, compaction or purge still needs its own administrator
decision. The retention policy is the caller's; there is no default period. It refuses outside the
isolated LAB environment (W6-03).
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime

from intergrax.memory.contracts.experience_consent import (
    ExperienceEnvironment,
    experience_environment_from_env,
)
from intergrax.runtime.adaptive.agent_design_search.archive import AdasRetentionPolicy
from intergrax.runtime.adaptive.agent_design_search.data_lifecycle import (
    AdasDataLifecycleEventSink,
    AdasDataLifecycleService,
    AdasDataStores,
)
from intergrax.runtime.adaptive.agent_design_search.promotion_journal import SQLitePromotionOperationJournal
from intergrax.runtime.adaptive.agent_design_search.search_budget_store import SQLiteAdasSearchBudgetStore
from intergrax.runtime.adaptive.agent_design_search.selection_report import SQLiteSelectionReportStore
from intergrax.runtime.adaptive.agent_design_search.sqlite_archive import SQLiteAgentDesignArchive
from intergrax.runtime.adaptive.agent_design_search.sqlite_experience_usage_journal import (
    SQLiteExperienceUsageJournal,
)
from intergrax.runtime.adaptive.agent_design_search.sqlite_trial_journal import SQLiteAdasTrialJournal
from intergrax.runtime.adaptive.agent_design_search.stage_records import SQLiteAdasStageRecordStore
from intergrax.runtime.adaptive.agent_design_search.w2_store import SQLiteW2Store
from intergrax.runtime.governance.control_plane_mutation_authorization import (
    ControlPlaneMutationAuthorizationBoundary,
)


class AdasDataLifecycleCompositionError(ValueError):
    """The data lifecycle composition was refused; nothing was built."""


def compose_lab_adas_data_lifecycle(
    *,
    stores: AdasDataStores,
    control_plane: ControlPlaneMutationAuthorizationBoundary,
    events: AdasDataLifecycleEventSink,
    retention_policy: AdasRetentionPolicy,
    clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    environment: Callable[[], ExperienceEnvironment] = experience_environment_from_env,
) -> AdasDataLifecycleService:
    """The lifecycle service of a LAB host; every store must be the durable one, none may be absent."""
    if environment() is not ExperienceEnvironment.LAB:
        raise AdasDataLifecycleCompositionError("ADAS data lifecycle is composed in the LAB environment only")
    _require_durable(stores)
    return AdasDataLifecycleService(
        stores=stores,
        control_plane=control_plane,
        events=events,
        retention_policy=retention_policy,
        clock=clock,
    )


def _require_durable(stores: AdasDataStores) -> None:
    durable = (
        ("archive", stores.archive, SQLiteAgentDesignArchive),
        ("stage_records", stores.stage_records, SQLiteAdasStageRecordStore),
        ("budget", stores.budget, SQLiteAdasSearchBudgetStore),
        ("w2", stores.w2, SQLiteW2Store),
        ("trial_journal", stores.trial_journal, SQLiteAdasTrialJournal),
        ("usage_journal", stores.usage_journal, SQLiteExperienceUsageJournal),
        ("selection_reports", stores.selection_reports, SQLiteSelectionReportStore),
        ("promotion_journal", stores.promotion_journal, SQLitePromotionOperationJournal),
    )
    for name, store, expected in durable:
        if not isinstance(store, expected):
            raise AdasDataLifecycleCompositionError(f"{name} must be a durable {expected.__name__}")
    # These can also be opened in memory, which would not survive a restart.
    volatile = (
        ("archive", stores.archive),
        ("stage_records", stores.stage_records),
        ("budget", stores.budget),
        ("w2", stores.w2),
        ("trial_journal", stores.trial_journal),
    )
    for name, store in volatile:
        if not store.is_durable:  # type: ignore[union-attr]
            raise AdasDataLifecycleCompositionError(f"{name} must be an explicit database file")
