# © Artur Czarnecki. All rights reserved.

"""AHS-W4-04 wiring: experience, feedback and economics on the composed W1 and W2 search paths."""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from intergrax.contracts.orchestration_enums import MergeStrategy
from intergrax.memory.contracts.experience_quality import ExperienceWriteFailed
from intergrax.memory.contracts.trusted_experience import ExperienceRetrievalQuery
from intergrax.memory.trusted_experience_service import InMemoryTrustedExperienceService
from intergrax.runtime.adaptive.agent_design_search.archive import InMemoryAgentDesignArchive
from intergrax.runtime.adaptive.agent_design_search.contracts import SearchSelectionOutcome
from intergrax.runtime.adaptive.agent_design_search.experience_completion import ExperiencePublicationStatus
from intergrax.runtime.adaptive.agent_design_search.experience_contracts import ExperiencePublicationFailed
from intergrax.runtime.adaptive.agent_design_search.experience_effect import ExperienceEffectMeter
from intergrax.runtime.adaptive.agent_design_search.experience_feedback import (
    ArchiveSearchOutcomeReader,
    ExperienceFeedback,
)
from intergrax.runtime.adaptive.agent_design_search.experience_port_adapter import (
    ArchiveExperienceProvenanceVerifier,
    PortExperienceMemory,
)
from intergrax.runtime.adaptive.agent_design_search.experience_strategy import ExperienceGuidedVariantStrategy
from intergrax.runtime.adaptive.agent_design_search.experiment_bridge import AdasRootExecutionRequest
from intergrax.runtime.adaptive.agent_design_search.lab_experience_composition import (
    LabExperienceProvenanceRequired,
    build_lab_experience_service,
    compose_lab_experience,
)
from intergrax.runtime.adaptive.agent_design_search.search_controller import AgentDesignSearchController
from intergrax.runtime.adaptive.agent_design_search.sqlite_experience_usage_journal import (
    SQLiteExperienceUsageJournal,
)
from intergrax.runtime.adaptive.agent_design_search.w2_search import W2DesignSearchController

from . import w2_experience_chain as chain
from .test_experience_port_integration import _composed_controller, _lab
from .test_w2_search import _Port

pytestmark = pytest.mark.unit

_SCOPE = {"tenant_id": "tenant-a", "workspace_id": "ws-a"}


def _recalled(world: chain.W2World) -> list[str]:
    query = ExperienceRetrievalQuery(
        scope=chain._SCOPE,
        task_class="merge-lab",
        domain="orchestration.profile",
        reference_time=datetime.now(UTC) + timedelta(seconds=1),
    )
    return [item.experience_id for item in world.port.retrieve(query, caller_id=chain.FEEDBACK_CALLER)]


async def _run_w1(world: chain.W2World) -> tuple[Any, Any, Any]:
    controller, objective, _ = _composed_controller(world.archive, world.experience, MergeStrategy.LAST_WINS)
    return controller, objective, await controller.run(objective)


@pytest.mark.asyncio
async def test_both_controllers_write_to_the_one_durable_journal(tmp_path: Path) -> None:
    world = chain.compose(tmp_path)
    _, _, w1 = await _run_w1(world)
    w2 = await chain.run_w2_async(tmp_path, world, retrieval=True)
    reopened = SQLiteExperienceUsageJournal(tmp_path / "usage.db")
    for search_run_id in (w1.search_run_id, w2.result.search_run_id):
        assert reopened.for_search(search_run_id=search_run_id, **_SCOPE)
        assert reopened.setting_for(search_run_id=search_run_id, **_SCOPE) is not None
    reopened.close()


def test_a_service_without_the_archive_provenance_verifier_is_refused(tmp_path: Path) -> None:
    archive = InMemoryAgentDesignArchive()
    other = ArchiveExperienceProvenanceVerifier(archive=InMemoryAgentDesignArchive())
    for service in (
        InMemoryTrustedExperienceService(authorized_publishers={}, environment=_lab),
        InMemoryTrustedExperienceService(authorized_publishers={}, environment=_lab, provenance_verifier=other),
    ):
        with pytest.raises(LabExperienceProvenanceRequired):
            compose_lab_experience(
                port=service,
                archive=archive,
                identity=chain.IDENTITY,
                feedback_caller_id=chain.FEEDBACK_CALLER,
                journal=SQLiteExperienceUsageJournal(tmp_path / "usage.db"),
            )


@pytest.mark.asyncio
async def test_every_search_records_its_setting_and_applies_feedback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    applied: list[str] = []
    original = ExperienceFeedback.apply

    def spy(self: ExperienceFeedback, **scope: str) -> Any:
        applied.append(scope["search_run_id"])
        return original(self, **scope)

    monkeypatch.setattr(ExperienceFeedback, "apply", spy)
    world = chain.compose(tmp_path)
    controller, _, w1 = await _run_w1(world)
    w2 = await chain.run_w2_async(tmp_path, world, retrieval=False)

    assert applied == [w1.search_run_id, w2.result.search_run_id]
    for searcher, search_run_id, retrieval in (
        (controller, w1.search_run_id, True),
        (w2.controller, w2.result.search_run_id, False),
    ):
        stated = searcher.experience_result(search_run_id)
        assert stated is not None and stated.follow_up is not None
        assert stated.follow_up.setting_recorded and not stated.follow_up.failures
        setting = world.journal.setting_for(search_run_id=search_run_id, **_SCOPE)
        assert setting is not None and setting.retrieval_enabled is retrieval


@pytest.mark.asyncio
async def test_failed_experience_writes_are_stated_and_do_not_change_the_decision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse_apply(self: ExperienceFeedback, **scope: str) -> None:
        raise ExperienceWriteFailed("store down")

    def refuse_publish(self: PortExperienceMemory, identity: object, **request: object) -> None:
        raise ExperiencePublicationFailed("store down")

    monkeypatch.setattr(ExperienceFeedback, "apply", refuse_apply)
    monkeypatch.setattr(PortExperienceMemory, "publish", refuse_publish)
    world = chain.compose(tmp_path, publish=True)
    controller, _, w1 = await _run_w1(world)
    w2 = await chain.run_w2_async(tmp_path, world)

    for searcher, result in ((controller, w1), (w2.controller, w2.result)):
        assert result.status == "completed"
        assert result.selection_outcome is SearchSelectionOutcome.SELECT_CANDIDATE
        stated = searcher.experience_result(result.search_run_id)
        assert stated is not None and stated.follow_up is not None
        assert stated.follow_up.failures == ("feedback_failed:ExperienceWriteFailed",)
        assert stated.publications
        assert {item.status for item in stated.publications} == {ExperiencePublicationStatus.FAILED}


@pytest.mark.asyncio
async def test_w1_publishes_only_after_the_run_is_recorded_completed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    events: list[str] = []
    completed_run = AgentDesignSearchController._completed_run
    publish = PortExperienceMemory.publish

    def record_completed(self: AgentDesignSearchController, *args: Any, **kwargs: Any) -> Any:
        events.append("completed")
        return completed_run(self, *args, **kwargs)

    def record_publish(self: PortExperienceMemory, *args: Any, **kwargs: Any) -> Any:
        events.append("publish")
        return publish(self, *args, **kwargs)

    monkeypatch.setattr(AgentDesignSearchController, "_completed_run", record_completed)
    monkeypatch.setattr(PortExperienceMemory, "publish", record_publish)
    world = chain.compose(tmp_path, publish=True)
    controller, _, run = await _run_w1(world)

    assert events == ["completed", "publish"]
    stated = controller.experience_result(run.search_run_id)
    assert stated is not None
    assert [item.status for item in stated.publications] == [ExperiencePublicationStatus.PUBLISHED]
    assert _recalled(world) == [item.experience_id for item in stated.publications]


@pytest.mark.asyncio
async def test_w2_publishes_through_the_same_port_after_the_result_is_stored(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = chain.InMemoryW2Store()
    stored: list[str | None] = []
    publish = PortExperienceMemory.publish

    def checked(self: PortExperienceMemory, *args: Any, **kwargs: Any) -> Any:
        stored.append(stored_status())
        return publish(self, *args, **kwargs)

    def stored_status() -> str | None:
        found = store.get_search_result(running[0], **_SCOPE)
        return None if found is None else found.status

    running: list[str] = []
    append = store.append_search_result

    def remember(result: Any) -> Any:
        running.append(result.search_run_id)
        return append(result)

    monkeypatch.setattr(store, "append_search_result", remember)
    monkeypatch.setattr(PortExperienceMemory, "publish", checked)
    world = chain.compose(tmp_path, publish=True)
    w2 = await chain.run_w2_async(tmp_path, world, store=store)

    stated = w2.controller.experience_result(w2.result.search_run_id)
    assert stated is not None
    published = [
        item.experience_id for item in stated.publications if item.status is ExperiencePublicationStatus.PUBLISHED
    ]
    assert published and sorted(_recalled(world)) == sorted(published)
    assert set(stored) == {"completed"}


@pytest.mark.asyncio
async def test_composition_without_consent_is_recall_only(tmp_path: Path) -> None:
    world = chain.compose(tmp_path)
    controller, _, w1 = await _run_w1(world)
    w2 = await chain.run_w2_async(tmp_path, world)

    for searcher, search_run_id in ((controller, w1.search_run_id), (w2.controller, w2.result.search_run_id)):
        stated = searcher.experience_result(search_run_id)
        assert stated is not None and stated.publications == ()
    assert _recalled(world) == []


@pytest.mark.asyncio
async def test_used_experience_is_in_the_journal_and_not_in_the_rationale(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    world = chain.compose(tmp_path, publish=True)
    await chain.run_w2_async(tmp_path, world, port=_PricedPort("merge_strategy"), name="publisher")
    # A rationale is never archived, so it is read where it exists: on the proposed drafts.
    rationales: dict[str, list[str]] = {}
    propose_w1 = ExperienceGuidedVariantStrategy.propose_explained
    propose_w2 = W2DesignSearchController._propose

    def spy_w1(strategy: Any, **request: Any) -> Any:
        explained = propose_w1(strategy, **request)
        if explained.draft is not None:
            draft = explained.draft
            rationales.setdefault(draft.search_run_id, []).append(draft.design_rationale)
        return explained

    def spy_w2(controller: Any, search: Any) -> Any:
        drafts = propose_w2(controller, search)
        for draft in drafts:
            rationales.setdefault(draft.search_run_id, []).append(draft.design_rationale)
        return drafts

    monkeypatch.setattr(ExperienceGuidedVariantStrategy, "propose_explained", spy_w1)
    monkeypatch.setattr(W2DesignSearchController, "_propose", spy_w2)
    published = set(_recalled(world))
    assert published
    reader = chain.compose(tmp_path, world=world)
    _, objective, w1 = await _run_w1(reader)
    w2 = await chain.run_w2_async(tmp_path, reader, retrieval=True, name="reader")

    for search_run_id, objective_id in (
        (w1.search_run_id, objective.objective_id),
        (w2.result.search_run_id, w2.objective.objective_id),
    ):
        usage = world.journal.for_search(search_run_id=search_run_id, **_SCOPE)
        used = {found for item in usage for found in item.used_experience_ids}
        assert used and used <= published
        records = world.archive.list_candidates_for_objective(objective_id, **_SCOPE)
        archived = [item.model_dump_json() for item in records if item.search_run_id == search_run_id]
        assert archived and not any("experience=" in text for text in archived)
        proposed = rationales[search_run_id]
        assert proposed and not any("experience=" in text for text in proposed)
    assert set(w2.result.used_experience_ids) <= published and w2.result.used_experience_ids


@pytest.mark.asyncio
async def test_sealed_w2_searches_are_readable_by_feedback_and_the_effect_meter(tmp_path: Path) -> None:
    world = chain.compose(tmp_path)
    without = await chain.run_w2_async(tmp_path, world, retrieval=False, name="off")
    with_recall = await chain.run_w2_async(tmp_path, world, retrieval=True, name="on")
    reader = ArchiveSearchOutcomeReader(world.archive)

    run_ids = (without.result.search_run_id, with_recall.result.search_run_id)
    for search_run_id, run in zip(run_ids, (without, with_recall), strict=True):
        candidate_ids = reader.candidate_ids(
            objective_id=run.objective.objective_id, search_run_id=search_run_id, **_SCOPE
        )
        outcomes = [reader.evaluated(candidate_id=item, **_SCOPE) for item in candidate_ids]
        assert len(outcomes) > 1 and None not in outcomes  # outranked candidates are read too
    measured = ExperienceEffectMeter(journal=world.journal, outcomes=reader).measure(search_run_ids=run_ids, **_SCOPE)
    # One dataset is one task, so there is no interval; every earlier check of both runs passed.
    assert measured.reasons == ("too_few_tasks",)


class _PricedPort(_Port):
    """Both single changes reach the same quality; one of them uses fewer tokens."""

    def __init__(self, cheap: str) -> None:
        super().__init__(regress_composite=True)
        self._cheap = cheap

    async def execute_root(self, request: AdasRootExecutionRequest) -> Any:
        outcome = await super().execute_root(request)
        changed = "max_parallel_nodes" if request.max_parallel_nodes is not None else "merge_strategy"
        return replace(outcome, tokens_consumed=10.0 if changed == self._cheap else 20.0)


@pytest.mark.parametrize("cheap", ["merge_strategy", "max_parallel_nodes"])
@pytest.mark.asyncio
async def test_equal_quality_is_decided_by_cost_and_economics_are_reported(tmp_path: Path, cheap: str) -> None:
    world = chain.compose(tmp_path)
    w2 = await chain.run_w2_async(tmp_path, world, port=_PricedPort(cheap))

    records = world.archive.list_candidates_for_objective(w2.objective.objective_id, **_SCOPE)
    surfaces = {item.candidate_id: item.configuration_delta for item in records}
    assert w2.result.selected_candidate_id is not None
    assert surfaces[w2.result.selected_candidate_id].admitted_field == cheap
    report = w2.settings.report_store.get_run("tenant-a", "ws-a", w2.result.search_run_id)
    assert report is not None and report.economics is not None
    assert report.economics.conclusion and report.economics.quality_conclusion
    assert report.economics.cost_conclusion and report.economics.paired_tasks >= 0
    assert w2.result.report_digest == report.report_digest


@pytest.mark.asyncio
async def test_a_search_without_grants_records_the_refused_recall(tmp_path: Path) -> None:
    archive = InMemoryAgentDesignArchive()
    port = build_lab_experience_service(str(tmp_path / "experience.db"), archive=archive, environment=_lab)
    journal = SQLiteExperienceUsageJournal(tmp_path / "usage.db")
    experience = compose_lab_experience(
        port=port,
        archive=archive,
        identity=chain.IDENTITY,
        feedback_caller_id=chain.FEEDBACK_CALLER,
        journal=journal,
    )
    world = chain.W2World(archive, port, journal, experience)

    _, _, w1 = await _run_w1(world)
    w2 = await chain.run_w2_async(tmp_path, world, retrieval=True)

    for search_run_id in (w1.search_run_id, w2.result.search_run_id):
        usage = journal.for_search(search_run_id=search_run_id, **_SCOPE)
        assert usage
        assert {item.recall_reason_code for item in usage} == {"experience_read_not_authorized"}


def test_a_blank_feedback_identity_is_refused(tmp_path: Path) -> None:
    archive = InMemoryAgentDesignArchive()
    port = build_lab_experience_service(str(tmp_path / "experience.db"), archive=archive, environment=_lab)
    with pytest.raises(ValueError):
        compose_lab_experience(
            port=port,
            archive=archive,
            identity=chain.IDENTITY,
            feedback_caller_id=" ",
            journal=SQLiteExperienceUsageJournal(tmp_path / "usage.db"),
        )
