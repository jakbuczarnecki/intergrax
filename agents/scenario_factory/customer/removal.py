# © Artur Czarnecki. All rights reserved.

"""What a closing erases: the plan made while everything is readable, its execution and the check."""

from __future__ import annotations

import re
from collections.abc import Sequence

from ..contracts import PrincipalRef
from ..intake.dataplane import CustomerDataPlane
from ..intake.erasure import ContentEraser
from ..intake.errors import IntakeRefused
from ..intake.processing_contracts import CustomerDataProcessingRecord, DataHoldingRecord
from ..intake.processing_ref import ProcessingRef
from ..persistence import SfxArtifactStore
from ..persistence.scope import DATA_HOLDING_KIND
from .contracts import RemovedObject, RemovedRecord
from .errors import CustomerRefused
from .records import Found

_DIGEST = re.compile(rb"sha256:[0-9a-f]{64}")
REFERENCED = "referenced-by-records"


def removed(item: Found) -> RemovedRecord:
    return RemovedRecord(
        workspace_id=item.scope.workspace_id,
        artifact_id=item.version.artifact_id,
        version=item.version.version,
        schema_id=item.version.schema_id,
        digest=item.version.digest,
    )


class Removal:
    def __init__(self, records: SfxArtifactStore, plane: CustomerDataPlane, eraser: ContentEraser) -> None:
        self._records = records
        self._plane = plane
        self._eraser = eraser

    def processings(self, found: Sequence[Found]) -> tuple[ProcessingRef, ...]:
        refs: dict[tuple[str, str], ProcessingRef] = {}
        for item in found:
            if item.version.schema_id != CustomerDataProcessingRecord.SCHEMA_ID:
                continue
            record = self._records.current(item.scope, item.version.artifact_id, CustomerDataProcessingRecord)
            if record is None:
                raise CustomerRefused("sfx.customer.damaged_record", f"{item.version.artifact_id} cannot be read")
            refs[item.key[:2]] = ProcessingRef(
                item.scope, record.work_item_id, record.scenario_id, record.processing_id
            )
        return tuple(refs[key] for key in sorted(refs))

    def objects(self, found: Sequence[Found]) -> tuple[RemovedObject, ...]:
        """Source bytes: what each processing holds and what erasable records name by digest."""
        listed: dict[tuple[str, str], str] = {}
        for ref in self.processings(found):
            holding = self._records.current(ref.scope, ref.artifact_id(DATA_HOLDING_KIND), DataHoldingRecord)
            for digest in () if holding is None else holding.content_digests:
                listed[(ref.scope.workspace_id, digest)] = ref.processing_id
        own = {(item.scope.workspace_id, item.version.digest) for item in found}
        for item in found:
            if not item.erasable or item.version.body is None:
                continue
            for match in sorted(set(_DIGEST.findall(item.version.body))):
                key = (item.scope.workspace_id, match.decode("ascii"))
                if key not in listed and key not in own and self._readable(item.scope.tenant_id, *key):
                    listed[key] = REFERENCED
        return tuple(
            RemovedObject(workspace_id=workspace_id, digest=digest, held_by=held_by)
            for (workspace_id, digest), held_by in sorted(listed.items())
        )

    def erase(
        self,
        tenant_id: str,
        processings: Sequence[ProcessingRef],
        records: Sequence[RemovedRecord],
        objects: Sequence[RemovedObject],
        principal: PrincipalRef,
    ) -> tuple[str, ...]:
        """Erase everything planned; may be repeated. Returns the digests of the deletion proofs."""
        proofs: list[str] = []
        for ref in processings:
            try:
                proof = self._plane.verify_deletion(ref)
            except IntakeRefused:
                self._plane.delete(ref, principal=principal)
                proof = self._plane.verify_deletion(ref)
            proofs.append(proof.canonical_digest)
        targets = [(item.workspace_id, item.digest) for item in objects if item.held_by == REFERENCED]
        targets += [(item.workspace_id, item.digest) for item in records]
        for workspace_id, digest in targets:
            self._eraser.erase(tenant_id=tenant_id, workspace_id=workspace_id, content_digest=digest)
        left = sum(self._readable(tenant_id, *target) for target in targets)
        if left:
            raise CustomerRefused("sfx.customer.not_erased", f"{left} objects are still readable; run the call again")
        return tuple(proofs)

    def _readable(self, tenant_id: str, workspace_id: str, digest: str) -> bool:
        return self._eraser.is_readable(tenant_id=tenant_id, workspace_id=workspace_id, content_digest=digest)
