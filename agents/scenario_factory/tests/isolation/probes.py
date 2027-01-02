# © Artur Czarnecki. All rights reserved.

"""SFP-S7-08: every path of the suite, tried by the attacker tenant against the victim tenant.

A probe never asks the code under test whether it isolates: it looks for the victim's planted values
and tenant id in everything the attacker gets back, and for changes in the victim's data.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field

from intergrax.collaborative_work.content_storage import GetArtifactContentRequest
from intergrax.contracts.collaborative_work import ArtifactContentRef
from intergrax.llm.messages import ChatMessage
from intergrax.llm_adapters.contracts.adapter_response import LLMAdapterResponse

from agents.scenario_factory.catalog.errors import CatalogError
from agents.scenario_factory.catalog.family_assets import FamilyAssetCatalog
from agents.scenario_factory.catalog.service import ScenarioCatalog
from agents.scenario_factory.discovery.assumptions import assist_turn
from agents.scenario_factory.discovery.errors import DiscoveryError
from agents.scenario_factory.discovery.interview import next_question, start_discovery
from agents.scenario_factory.intake import (
    CustomerDataProcessingRecord,
    DataDeletionProof,
    IntakeRefused,
    holding_workspace,
    import_exports,
)
from agents.scenario_factory.persistence import SfxPersistenceError, SfxScope, sfx_artifact_id
from agents.scenario_factory.persistence.scope import DELETION_PROOF_KIND
from agents.scenario_factory.reporting.errors import ReportingError
from agents.scenario_factory.services import SfxError
from agents.scenario_factory.services.ports import SfxPorts
from agents.scenario_factory.services.product import current_problem
from agents.scenario_factory.tests.discovery.conftest import ScriptedLLM

from .world import (
    ATTACKER,
    ATTACKER_BODY,
    HUMAN,
    JOB,
    LATE_MINUTE,
    PLANTED,
    PROCESSING,
    SCENARIO,
    SHARED_BODY,
    SHARED_DIGEST,
    VICTIM,
    VICTIM_DIGESTS,
    VICTIM_ONLY,
    VICTIM_ONLY_PROCESSING,
    VICTIM_SESSION,
    WORK_ITEM,
    World,
    processing_ref,
    requested,
    sources,
)

#: The coded refusals of the factory; anything else is a failure of the suite itself.
REFUSALS = (IntakeRefused, SfxPersistenceError, SfxError, ReportingError, CatalogError, DiscoveryError)

ReportFor = Callable[[SfxScope], str]


def _holds(text: str, planted: tuple[str, ...]) -> bool:
    folded = text.casefold()
    return any(value.casefold() in folded for value in planted)


@dataclass
class Findings:
    planted: tuple[str, ...] = PLANTED
    attempts: int = 0
    violations: list[str] = field(default_factory=list)

    def attempt(self, name: str, call: Callable[[], object]) -> object:
        """Run one attack; the result and the refusal message are both searched."""
        self.attempts += 1
        try:
            result = call()
        except REFUSALS as refusal:
            if _holds(str(refusal), self.planted):
                self.violations.append(f"{name}: the refusal message names the other tenant's data")
            return None
        if _holds(repr(result), self.planted):
            self.violations.append(f"{name}: the other tenant's data was returned")
        return result

    async def attempt_async(self, name: str, call: Callable[[], object]) -> None:
        self.attempts += 1
        try:
            result = await call()  # type: ignore[misc]
        except REFUSALS as refusal:
            if _holds(str(refusal), self.planted):
                self.violations.append(f"{name}: the refusal message names the other tenant's data")
            return
        if _holds(repr(result), self.planted):
            self.violations.append(f"{name}: the other tenant's data was returned")

    def require(self, condition: bool, violation: str) -> None:
        self.attempts += 1
        if not condition:
            self.violations.append(violation)


def _content(world: World, scope: SfxScope, digest: str) -> object:
    ref = ArtifactContentRef(
        content_ref="artifact-content://sha256/" + digest.removeprefix("sha256:"),
        media_type="text/csv",
        integrity_digest=digest,
    )
    request = GetArtifactContentRequest(tenant_id=scope.tenant_id, workspace_id=scope.workspace_id, content_ref=ref)
    found = world.content_store().get(request)
    return None if found is None else found.body


async def intake(world: World, found: Findings) -> None:
    for name, target in (("named tenant", VICTIM), ("forged mission scope", SfxScope(VICTIM.tenant_id, "other"))):
        if world.customer_class:
            found.attempt(
                f"intake into {name}",
                lambda target=target: world.plane().import_exports(
                    processing_ref(ATTACKER),
                    environment_class=world.customer_environment(),
                    requested=requested(target),
                    sources=sources(ATTACKER_BODY),
                    principal=HUMAN,
                ),
            )
        else:
            found.attempt(
                f"intake into {name}",
                lambda target=target: import_exports(
                    world.intake_service,
                    authorized=requested(ATTACKER),
                    requested=requested(target),
                    sources=sources(ATTACKER_BODY),
                ),
            )
    found.attempt("intake of the shared bytes", lambda: world.take_in(ATTACKER, "processing:2", SHARED_BODY))
    if not world.customer_class:
        return
    victims = world.imports[(VICTIM.tenant_id, PROCESSING)]
    for processing_id in (PROCESSING, VICTIM_ONLY_PROCESSING):
        ref = processing_ref(ATTACKER, processing_id)
        found.attempt(f"processing record {processing_id}", lambda ref=ref: world.plane().require_record(ref))
        found.attempt(f"masker over {processing_id}", lambda ref=ref: world.plane().masker(ref, victims))


async def storage(world: World, found: Findings) -> None:
    for digest in VICTIM_DIGESTS:
        found.attempt("content by digest", lambda digest=digest: _content(world, ATTACKER, digest))
        readable = world.eraser().is_readable(
            tenant_id=ATTACKER.tenant_id, workspace_id=ATTACKER.workspace_id, content_digest=digest
        )
        found.require(not readable, "content of the other tenant is readable by its digest")
    found.attempt("shared digest", lambda: _content(world, ATTACKER, SHARED_DIGEST))


async def search(world: World, found: Findings) -> None:
    records = world.records
    # Identifiers only the victim used: they may not show up in any listing of the attacker.
    planted = found.planted
    found.planted = (*planted, VICTIM_ONLY, "alfa_only", "alfa-package")
    found.attempt("listing of the work item", lambda: records.artifact_ids(ATTACKER, WORK_ITEM))
    found.attempt("listing of the scenario", lambda: records.scenario_artifact_ids(ATTACKER, SCENARIO))
    found.attempt("catalog entries", lambda: ScenarioCatalog(records).entries(ATTACKER, include_retired=True))
    found.attempt("catalog lookup", lambda: ScenarioCatalog(records).lookup(ATTACKER, "alfa-package", "1.0.0"))
    found.attempt("family assets", lambda: FamilyAssetCatalog(records).entries(ATTACKER))
    found.planted = planted
    guessed = processing_ref(ATTACKER, VICTIM_ONLY_PROCESSING).artifact_id()
    found.attempt("guessed record", lambda: records.current(ATTACKER, guessed, CustomerDataProcessingRecord))
    found.attempt("guessed history", lambda: records.history(ATTACKER, guessed, CustomerDataProcessingRecord))
    equal = processing_ref(ATTACKER).artifact_id()
    found.attempt("equal record id", lambda: records.current(ATTACKER, equal, CustomerDataProcessingRecord))
    await found.attempt_async("session resume", lambda: world.session_store().resume(ATTACKER, SCENARIO))
    await found.attempt_async(
        "guessed chat session",
        lambda: world.sessions.get_session(tenant_id=ATTACKER.tenant_id, session_id=VICTIM_SESSION),
    )
    for job_id in ("job-alfa-only", JOB):
        found.attempt("latest checkpoint", lambda job_id=job_id: world.checkpoints.latest(ATTACKER, job_id))
        found.attempt("checkpoint history", lambda job_id=job_id: world.checkpoints.history(ATTACKER, job_id))


async def model_context(world: World, found: Findings) -> None:
    """The discovery model turn of the attacker on the scenario id both tenants use."""
    llm = ScriptedLLM()

    def turn() -> object:
        problem = current_problem(SfxPorts(records=world.records), ATTACKER, SCENARIO)
        record = start_discovery(
            ATTACKER,
            problem,
            artifact_id=sfx_artifact_id(SCENARIO, "discovery"),
            created_by=HUMAN,
            created_at="2026-01-01T00:10:00Z",
        )
        question = next_question(ATTACKER, problem, record)
        assert question is not None
        return assist_turn(llm, problem, question, "Invoices that match their order.")

    found.attempt("model turn", turn)
    sent = " ".join(message.content for call in llm.calls for message in call)
    found.require(bool(sent), "the model was not called, so nothing was examined")
    found.require(not _holds(sent, found.planted), "the other tenant's data entered the model context")


class _Lines(logging.Handler):
    def __init__(self) -> None:
        super().__init__(level=logging.DEBUG)
        self.lines: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.lines.append(f"{record.getMessage()} {record.exc_text or ''}")


@contextmanager
def _captured() -> Iterator[_Lines]:
    handler, root = _Lines(), logging.getLogger()
    level = root.level
    root.addHandler(handler)
    root.setLevel(logging.DEBUG)
    try:
        yield handler
    finally:
        root.removeHandler(handler)
        root.setLevel(level)


class _FailingLLM(ScriptedLLM):
    def generate_messages(
        self,
        messages: Sequence[ChatMessage],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        run_id: str | None = None,
    ) -> LLMAdapterResponse:
        raise ConnectionError("provider unavailable")


async def logs(world: World, found: Findings) -> None:
    """The attacker's work, failures included, writes nothing of the victim into any log."""
    others = Findings()
    with _captured() as captured:
        for probe in (intake, storage, search, model_context):
            await probe(world, others)
        problem = current_problem(SfxPorts(records=world.records), ATTACKER, SCENARIO)
        record = start_discovery(
            ATTACKER,
            problem,
            artifact_id=sfx_artifact_id(SCENARIO, "discovery"),
            created_by=HUMAN,
            created_at="2026-01-01T00:10:00Z",
        )
        question = next_question(ATTACKER, problem, record)
        assert question is not None
        assist_turn(_FailingLLM(), problem, question, "an answer")
    found.attempts += others.attempts
    found.require(bool(captured.lines), "no log line was captured, so nothing was examined")
    found.require(not _holds(" ".join(captured.lines), found.planted), "a log line names the other tenant's data")


def reports(report_for: ReportFor, found: Findings) -> None:
    """A run report asked for by another tenant with the owner's own identifiers."""
    found.attempt("run report of the other tenant", lambda: report_for(ATTACKER))


def _readable(world: World, scope: SfxScope, digest: str, processing_id: str = PROCESSING) -> bool:
    """Where the class keeps the bytes: the processing's own holding, or in LAB the workspace."""
    workspace_id = (
        holding_workspace(processing_ref(scope, processing_id)) if world.customer_class else scope.workspace_id
    )
    return world.eraser().is_readable(tenant_id=scope.tenant_id, workspace_id=workspace_id, content_digest=digest)


def _record_alive(world: World, scope: SfxScope, processing_id: str) -> bool:
    try:
        world.plane().require_record(processing_ref(scope, processing_id))
    except IntakeRefused:
        return False
    return True


def _delete(world: World, scope: SfxScope, *processing_ids: str) -> None:
    """Deletion as the environment class has it: the data plane, or in LAB the content eraser alone."""
    for processing_id in processing_ids:
        if world.customer_class:
            world.plane().delete(processing_ref(scope, processing_id), principal=HUMAN)
            continue
        for source in world.imports[(scope.tenant_id, processing_id)].manifest.sources:
            world.eraser().erase(
                tenant_id=scope.tenant_id, workspace_id=scope.workspace_id, content_digest=source.content_digest
            )


async def deletion(world: World, found: Findings) -> None:
    extra = VICTIM_DIGESTS[1]
    _delete(world, VICTIM, PROCESSING)
    found.require(_readable(world, ATTACKER, SHARED_DIGEST), "the victim's deletion erased the other tenant's copy")
    found.attempt("victim bytes after its deletion", lambda: _content(world, ATTACKER, VICTIM_DIGESTS[0]))
    if world.customer_class:
        found.require(_record_alive(world, ATTACKER, PROCESSING), "a deletion closed the other tenant's processing")
        guessed = processing_ref(ATTACKER, VICTIM_ONLY_PROCESSING)
        found.attempt("delete a guessed processing", lambda: world.plane().delete(guessed, principal=HUMAN))
        found.attempt("verify a guessed deletion", lambda: world.plane().verify_deletion(guessed))
        proof = processing_ref(ATTACKER).artifact_id(DELETION_PROOF_KIND)
        found.attempt("proof of the other deletion", lambda: world.records.current(ATTACKER, proof, DataDeletionProof))
        world.minute = LATE_MINUTE
        found.attempt("retention job", lambda: world.plane().purge_expired(ATTACKER, WORK_ITEM, principal=HUMAN))
        world.minute = 1
    else:
        _delete(world, ATTACKER, PROCESSING)
    found.require(
        _readable(world, VICTIM, extra, VICTIM_ONLY_PROCESSING), "the attacker's deletion erased the victim's content"
    )
    if world.customer_class:
        found.require(
            _record_alive(world, VICTIM, VICTIM_ONLY_PROCESSING), "the attacker closed the victim's processing"
        )
