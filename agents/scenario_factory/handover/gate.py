# © Artur Czarnecki. All rights reserved.

"""Whether a link carries the result, and whether a result is still valid (SFP-S16-04)."""

from __future__ import annotations

from intergrax.collaborative_work.content_storage import ArtifactContentStore, GetArtifactContentRequest
from intergrax.contracts.collaborative_work import ArtifactContentRef

from ..deployment.errors import DeploymentRefused
from ..deployment.suspension import SuspensionBoard
from ..intake.dataplane import CustomerDataPlane
from ..intake.errors import IntakeRefused
from ..intake.processing_ref import ProcessingRef
from ..links.contracts import OfferedPort
from ..links.sources import current_declaration, offered_by
from ..persistence import SfxArtifactStore, SfxScope, sfx_artifact_id
from ..persistence.scope import DEPLOYMENT_RECORD_KIND
from ..register.membership import live_scenarios
from .contracts import Outcome, ScenarioResult
from .errors import HandoverRefused
from .store import specification


def require_live(records: SfxArtifactStore, scope: SfxScope, scenario_id: str) -> None:
    if scenario_id not in live_scenarios(records, scope):
        raise HandoverRefused(
            "sfx.handover.not_live", f"{scenario_id} is retired or not in the register; nothing is handed over"
        )


def require_offered(records: SfxArtifactStore, scope: SfxScope, source: str, output_id: str) -> OfferedPort:
    require_live(records, scope, source)
    spec = specification(records, scope, source)
    declaration = current_declaration(records, scope, source)
    if declaration is not None and declaration.specification_ref != spec.artifact_ref():
        raise HandoverRefused(
            "sfx.handover.declaration_outdated", f"confirm the links of {source} for its current specification"
        )
    port = offered_by(records, scope, source, declaration).get(output_id)
    if port is None or port.kind != "RESULT":
        raise HandoverRefused("sfx.handover.not_offered", f"{source} offers no result {output_id}")
    return port


def require_link(records: SfxArtifactStore, scope: SfxScope, receiver: str, source: str, output_id: str) -> None:
    """Only the current declaration, confirmed by a person for the current specification, opens the way."""
    require_live(records, scope, receiver)
    port = require_offered(records, scope, source, output_id)
    declaration = current_declaration(records, scope, receiver)
    spec = specification(records, scope, receiver)
    if declaration is None or declaration.specification_ref != spec.artifact_ref():
        raise HandoverRefused(
            "sfx.handover.no_link", f"{receiver} has no confirmed links for its current specification; confirm them"
        )
    for link in declaration.uses:
        if (link.source_scenario_id, link.output_id, link.kind) == (source, output_id, "RESULT"):
            if link.meaning == port.meaning:
                return
            raise HandoverRefused(
                "sfx.handover.no_link",
                f"{source}.{output_id} changed its meaning; confirm the link of {receiver} again",
            )
    raise HandoverRefused("sfx.handover.no_link", f"{receiver} declares no use of the result {source}.{output_id}")


def require_sources_active(
    records: SfxArtifactStore, board: SuspensionBoard | None, scope: SfxScope, result: ScenarioResult
) -> None:
    """Nothing of a suspended deployment is used while the stop holds, also through a derived result."""
    source = result.scenario_id
    prefix = sfx_artifact_id(source, DEPLOYMENT_RECORD_KIND) + ":"
    for artifact_id in records.workspace_artifact_ids(scope):
        if not artifact_id.startswith(prefix):
            continue
        if board is None:
            raise HandoverRefused(
                "sfx.handover.no_board", f"{source} is deployed; hand in the suspension board to use its results"
            )
        try:
            board.require_active(scope, source, artifact_id.removeprefix(prefix))
        except DeploymentRefused as refused:
            suspended = refused.code == "sfx.suspension.suspended"
            code = "source_suspended" if suspended else "source_state_unknown"
            raise HandoverRefused(f"sfx.handover.{code}", f"the source {source} cannot be used: {refused}") from refused
    for ref in result.upstream:
        made_from = records.get(scope, ref.artifact_id, ref.version, ScenarioResult)
        if made_from is None:
            raise HandoverRefused(
                "sfx.handover.missing", f"the result {ref.artifact_id} it was made from is not stored"
            )
        require_sources_active(records, board, scope, made_from)


def invalid(
    records: SfxArtifactStore,
    content: ArtifactContentStore,
    plane: CustomerDataPlane | None,
    scope: SfxScope,
    result: ScenarioResult,
) -> tuple[Outcome, str] | None:
    """Why this version must not be used now, by itself or by what it was made from; ``None`` if valid."""
    head = records.current(scope, result.artifact_id, ScenarioResult)
    if head is None:
        return "MISSING", f"{result.artifact_id} is no longer stored"
    if result.version in head.withdrawn_versions:
        return "WITHDRAWN", head.withdrawal_reason or "withdrawn"
    problem = _content_problem(content, plane, scope, result)
    if problem is not None:
        return problem
    for ref in result.upstream:
        source = records.get(scope, ref.artifact_id, ref.version, ScenarioResult)
        if source is None or source.canonical_digest != ref.canonical_digest:
            return "MISSING", f"the result {ref.artifact_id} it was made from is not stored"
        found = invalid(records, content, plane, scope, source)
        if found is not None:
            return found[0], f"made from {source.scenario_id}.{source.output_id}: {found[1]}"
    return None


def read_content(
    content: ArtifactContentStore, plane: CustomerDataPlane | None, scope: SfxScope, result: ScenarioResult
) -> bytes | None:
    """The bytes; of a processing only through its data plane, so deletion and retention apply."""
    key = result.processing
    if key is not None:
        if plane is None:
            raise HandoverRefused(
                "sfx.handover.no_data_plane", "this result is held by a processing; hand the customer data plane in"
            )
        return plane.content(
            ProcessingRef(scope, key.work_item_id, key.scenario_id, key.processing_id), result.content_digest
        )
    found = content.get(
        GetArtifactContentRequest(
            tenant_id=scope.tenant_id,
            workspace_id=scope.workspace_id,
            content_ref=ArtifactContentRef(
                content_ref="artifact-content://sha256/" + result.content_digest.removeprefix("sha256:"),
                media_type=result.media_type,
                integrity_digest=result.content_digest,
            ),
        )
    )
    return None if found is None else found.body


def _content_problem(
    content: ArtifactContentStore, plane: CustomerDataPlane | None, scope: SfxScope, result: ScenarioResult
) -> tuple[Outcome, str] | None:
    try:
        body = read_content(content, plane, scope, result)
    except IntakeRefused as refused:
        return "SOURCE_DELETED", str(refused)
    return None if body is not None else ("SOURCE_DELETED", "the content of the result is no longer stored")
