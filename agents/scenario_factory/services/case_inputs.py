# © Artur Czarnecki. All rights reserved.

"""``testplan.CaseInputSource`` over the recorded source intake of one scenario.

``fixture_ref`` is the ``source_id`` of an intake source. It resolves only inside the plan's
tenant, workspace and scenario, and only when every manifest version that declares it states the
same bytes, the current declaration of every mission is released for fixture use, and the stored
content has the declared digest. Nothing else names content: no path, URL or caller bytes.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping

from intergrax.collaborative_work.content_storage import (
    ArtifactContentStorageError,
    ArtifactContentStore,
    GetArtifactContentRequest,
)
from intergrax.contracts.collaborative_work import ArtifactContentRef

from ..intake import (
    IntakeRefusalCode,
    IntakeRefused,
    ScreeningLimits,
    SourceIntakeManifest,
    SourceRecord,
    require_released_source,
    screen_upload,
)
from ..persistence import SfxArtifactStore, SfxScope, sfx_artifact_id
from ..testplan import MAX_CASE_INPUT_BYTES, CaseInput, CaseInputRef
from .product import INTAKE_KIND


class ReleasedFixtures:
    """Released intake sources of a scenario, read at the time of the run."""

    def __init__(self, records: SfxArtifactStore, content_store: ArtifactContentStore) -> None:
        self._records = records
        self._content_store = content_store

    def resolve(
        self, *, tenant_id: str, workspace_id: str, scenario_id: str, fixture_refs: Collection[str]
    ) -> Mapping[str, CaseInput]:
        scope = SfxScope(tenant_id, workspace_id)
        prefix = sfx_artifact_id(scenario_id, INTAKE_KIND) + ":"
        manifests = [
            self._records.history(scope, artifact_id, SourceIntakeManifest)
            for artifact_id in self._records.scenario_artifact_ids(scope, scenario_id)
            if artifact_id.startswith(prefix)
        ]
        return {ref: self._resolve(scope, manifests, ref) for ref in sorted(fixture_refs)}

    def _resolve(
        self, scope: SfxScope, missions: list[tuple[SourceIntakeManifest, ...]], fixture_ref: str
    ) -> CaseInput:
        digests: set[str] = set()
        current: list[tuple[SourceIntakeManifest, SourceRecord]] = []
        for versions in missions:
            declared = [
                (manifest, source)
                for manifest in versions
                for source in manifest.sources
                if source.source_id == fixture_ref
            ]
            digests.update(source.content_digest for _, source in declared)
            current.extend(declared[-1:])
        if not current:
            raise IntakeRefused(IntakeRefusalCode.NOT_RELEASED, "no source of this scenario has the fixture identifier")
        if len(digests) != 1:
            raise IntakeRefused(IntakeRefusalCode.SOURCE_CHANGED, "the source was declared with other content")
        released = [
            require_released_source(
                manifest, tenant_id=scope.tenant_id, workspace_id=scope.workspace_id, source_id=fixture_ref
            )
            for manifest, _ in current
        ]
        if any(source.allowed_use_scope != "FIXTURE_ONLY" for source in released):
            raise IntakeRefused(IntakeRefusalCode.NOT_FIXTURE_USE, "the source is not allowed to be used as a fixture")
        return self._content(scope, released[0])

    def _content(self, scope: SfxScope, source: SourceRecord) -> CaseInput:
        if source.artifact_ref is None:
            raise IntakeRefused(IntakeRefusalCode.NOT_RELEASED, "the source has no released content")
        try:
            stored = self._content_store.get(
                GetArtifactContentRequest(
                    tenant_id=scope.tenant_id,
                    workspace_id=scope.workspace_id,
                    content_ref=ArtifactContentRef(
                        content_ref=source.artifact_ref,
                        # The store addresses by digest; the media type is determined from the bytes below.
                        media_type="application/octet-stream",
                        integrity_digest=source.content_digest,
                    ),
                )
            )
        except ArtifactContentStorageError:
            raise IntakeRefused(IntakeRefusalCode.STORAGE_INTEGRITY, "the released content failed its check") from None
        if stored is None:
            raise IntakeRefused(IntakeRefusalCode.STORAGE_INTEGRITY, "the released content is missing")
        if len(stored.body) > MAX_CASE_INPUT_BYTES:
            raise IntakeRefused(IntakeRefusalCode.SIZE_LIMIT, "the source is larger than one case may receive")
        # The same screening that released it names its media type.
        screened = screen_upload(stored.body, kind=source.source_kind, limits=ScreeningLimits())
        if screened.status != "SCAN_PASS" or screened.media_type is None:
            raise IntakeRefused(IntakeRefusalCode.NOT_RELEASED, "the content no longer passes screening")
        ref = CaseInputRef(fixture_ref=source.source_id, content_digest=source.content_digest)
        return CaseInput(ref=ref, media_type=screened.media_type, content=stored.body)
