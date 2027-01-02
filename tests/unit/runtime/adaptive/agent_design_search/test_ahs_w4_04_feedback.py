# © Artur Czarnecki. All rights reserved.

"""AHS-W4-04: evaluated outcomes demote the experience that supported a regressing proposal."""

from __future__ import annotations

import asyncio
from datetime import timedelta
from pathlib import Path

import pytest
from intergrax.contracts.orchestration_enums import MergeStrategy
from intergrax.memory.contracts.experience_consent import ExperienceEnvironment
from intergrax.memory.contracts.trusted_experience import (
    ExperienceAuthorizationDenied,
    ExperiencePermission,
    ExperienceRetrievalQuery,
)
from intergrax.memory.experience_quality import CallerBoundExperienceQuality
from intergrax.memory.trusted_experience_service import InMemoryTrustedExperienceService
from intergrax.runtime.adaptive.agent_design_search.archive import InMemoryAgentDesignArchive
from intergrax.runtime.adaptive.agent_design_search.experience_feedback import (
    ArchiveSearchOutcomeReader,
    ExperienceFeedback,
    FeedbackAction,
)
from intergrax.runtime.adaptive.agent_design_search.experience_usage import ExperienceUsageRecord
from intergrax.runtime.adaptive.agent_design_search.sqlite_experience_usage_journal import (
    SQLiteExperienceUsageJournal,
)
from tests.unit.memory.test_trusted_experience_port import _A, _OPS, _T0, _grant_ops, _req
from tests.unit.runtime.adaptive.agent_design_search.test_experience import _search

pytestmark = pytest.mark.unit

_NOW = _T0 + timedelta(days=2)


def _service() -> InMemoryTrustedExperienceService:
    service = InMemoryTrustedExperienceService(
        authorized_publishers={_A: frozenset({"pub"})},
        clock=lambda: _NOW,
        environment=lambda: ExperienceEnvironment.LAB,
    )
    service.publish(_req())
    return _grant_ops(service, _A)


def _retrieved(service: InMemoryTrustedExperienceService) -> list[str]:
    query = ExperienceRetrievalQuery(scope=_A, task_class="tc", domain="d", reference_time=_NOW)
    return [r.experience_id for r in service.retrieve(query, caller_id=_OPS)]


async def _finished_search(
    journal: SQLiteExperienceUsageJournal, baseline: MergeStrategy, *, used: bool = True
) -> tuple[InMemoryAgentDesignArchive, str, str, str]:
    archive = InMemoryAgentDesignArchive()
    objective, run, _ = await _search(archive, baseline_merge=baseline)
    (candidate_id,) = run.generated_candidate_ids
    experience_id = _req().experience_id
    ids = (experience_id,)
    journal.record(
        ExperienceUsageRecord(
            objective.tenant_id,
            objective.workspace_id,
            objective.objective_id,
            run.search_run_id,
            candidate_id,
            ids,
            ids if used else (),
            () if used else ids,
            False,
            _T0,
        )
    )
    return archive, objective.tenant_id, objective.workspace_id, run.search_run_id


def _feedback(
    journal: SQLiteExperienceUsageJournal,
    archive: InMemoryAgentDesignArchive,
    service: InMemoryTrustedExperienceService,
) -> ExperienceFeedback:
    return ExperienceFeedback(
        journal=journal,
        outcomes=ArchiveSearchOutcomeReader(archive),
        quality=CallerBoundExperienceQuality(service, caller_id=_OPS),
        clock=lambda: _NOW,
    )


@pytest.mark.asyncio
async def test_regression_demotes_once_and_the_entry_is_no_longer_retrieved(tmp_path: Path) -> None:
    journal = SQLiteExperienceUsageJournal(tmp_path / "usage.db")
    archive, tenant, workspace, run_id = await _finished_search(journal, MergeStrategy.CONCAT)
    assert (tenant, workspace) == (_A.tenant_id, _A.workspace_id)
    service = _service()
    assert _retrieved(service)
    journal.close()
    journal = SQLiteExperienceUsageJournal(tmp_path / "usage.db")  # restart
    feedback = _feedback(journal, archive, service)

    first = feedback.apply(tenant_id=tenant, workspace_id=workspace, search_run_id=run_id)
    second = feedback.apply(tenant_id=tenant, workspace_id=workspace, search_run_id=run_id)

    assert [e.action for e in first.entries] == [FeedbackAction.DEMOTED]
    assert [e.action for e in second.entries] == [FeedbackAction.ALREADY_DEMOTED]
    assert _retrieved(service) == []


@pytest.mark.asyncio
async def test_improvement_and_blocking_experience_change_nothing(tmp_path: Path) -> None:
    for name, baseline, used in (("a", MergeStrategy.LAST_WINS, True), ("b", MergeStrategy.CONCAT, False)):
        journal = SQLiteExperienceUsageJournal(tmp_path / f"{name}.db")
        archive, tenant, workspace, run_id = await _finished_search(journal, baseline, used=used)
        service = _service()
        report = _feedback(journal, archive, service).apply(
            tenant_id=tenant, workspace_id=workspace, search_run_id=run_id
        )
        assert report.demoted_ids == ()
        assert _retrieved(service)


def test_unevaluated_candidate_and_foreign_scope_change_nothing(tmp_path: Path) -> None:
    journal = SQLiteExperienceUsageJournal(tmp_path / "usage.db")
    ids = (_req().experience_id,)
    journal.record(ExperienceUsageRecord("tenant-a", "ws-a", "o", "s", "missing", ids, ids, (), False, _T0))
    service = _service()
    feedback = _feedback(journal, InMemoryAgentDesignArchive(), service)

    report = feedback.apply(tenant_id="tenant-a", workspace_id="ws-a", search_run_id="s")

    assert [e.action for e in report.entries] == [FeedbackAction.NOT_EVALUATED]
    assert feedback.apply(tenant_id="tenant-b", workspace_id="ws-a", search_run_id="s").entries == ()
    assert _retrieved(service)


def test_a_feedback_caller_without_administer_cannot_demote(tmp_path: Path) -> None:
    journal = SQLiteExperienceUsageJournal(tmp_path / "usage.db")
    archive, tenant, workspace, run_id = asyncio.run(_finished_search(journal, MergeStrategy.CONCAT))
    service = _service()
    service.grant(_A, "reader", ExperiencePermission.READ)
    feedback = ExperienceFeedback(
        journal=journal,
        outcomes=ArchiveSearchOutcomeReader(archive),
        quality=CallerBoundExperienceQuality(service, caller_id="reader"),
        clock=lambda: _NOW,
    )

    with pytest.raises(ExperienceAuthorizationDenied):
        feedback.apply(tenant_id=tenant, workspace_id=workspace, search_run_id=run_id)

    assert _retrieved(service)
