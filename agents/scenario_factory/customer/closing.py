# © Artur Czarnecki. All rights reserved.

"""Closing a customer as one resumable operation: stop, export, delete, prove (SFP-S13-08).

Each call goes on from the stored stage. Closing is irreversible, so nothing happens before another
person approved the request. The export needs its own approval (SFP-S11-08): the first call stops the
deployments and returns the manifest to approve.
"""

from __future__ import annotations

import shutil
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Literal

from intergrax.contracts.validation import compute_sha256_content_digest

from ..audit_export.collect import stamp
from ..audit_export.records import AuditExportApprovalRef, CustomerAuditManifest
from ..audit_export.service import AuditExportService, CustomerAuditExport
from ..contracts import PrincipalRef
from ..deployment.contracts import DeploymentRecord
from ..deployment.incident import IncidentService
from ..intake.dataplane import CustomerDataPlane
from ..intake.erasure import ContentEraser
from ..intake.stores import DATA_STORES
from ..metering.contracts import MeteredPeriod
from ..persistence import SfxArtifactStore, SfxScope, sfx_artifact_id
from ..persistence.scope import (
    CUSTOMER_CLOSURE_PROGRESS_KIND,
    CUSTOMER_CLOSURE_PROOF_KIND,
    CUSTOMER_CLOSURE_REQUEST_KIND,
    CUSTOMER_PROFILE_KIND,
)
from .access import CustomerAccess
from .approval import CustomerClosureApprovalService
from .classification import KEPT_RECORD_SCHEMAS, NOT_PROVEN_PLATFORM, STORE_TREATMENT
from .contracts import (
    CustomerClosureApprovalRef,
    CustomerClosureProgress,
    CustomerClosureProof,
    CustomerClosureRequest,
    CustomerProfile,
    KeptClass,
    KeptField,
    NotProvenItem,
    StoppedDeployment,
    StoreEntry,
)
from .errors import CustomerRefused
from .files import CustomerFiles
from .kept import kept_fields
from .records import CUSTOMER_SCENARIO, CustomerRecords, Found, after, require_host, scan
from .removal import Removal, removed

#: Older than any record of the factory: the closing export covers everything.
_EXPORT_START = "2000-01-01T00:00:00.000000Z"
_STOP_CAUSE = "customer-closing"
_NEUTRAL_TITLE = "closed customer"


@dataclass(frozen=True, slots=True)
class ClosingResult:
    status: Literal["AWAITING_EXPORT_APPROVAL", "CLOSED"]
    manifest: CustomerAuditManifest | None = None
    proof: CustomerClosureProof | None = None


class CustomerClosing:
    def __init__(
        self,
        *,
        host_tenant_id: str,
        records: SfxArtifactStore,
        access: CustomerAccess,
        approvals: CustomerClosureApprovalService,
        incidents: IncidentService,
        audit: AuditExportService,
        plane: CustomerDataPlane,
        eraser: ContentEraser,
        files: CustomerFiles,
        clock: Callable[[], datetime],
    ) -> None:
        self._tenant = host_tenant_id
        self._records = CustomerRecords(records, clock)
        self._access = access
        self._approvals = approvals
        self._incidents = incidents
        self._audit = audit
        self._files = files
        self._removal = Removal(records, plane, eraser)

    def request(self, home: SfxScope, *, reason_code: str, requested_by: PrincipalRef) -> CustomerClosureRequest:
        """An admin of the customer asks; the same request is returned to a repeated call."""
        require_host(self._tenant, home.tenant_id)
        if requested_by.actor_kind != "HUMAN" or not self._access.is_admin(home, requested_by.principal_id):
            raise CustomerRefused("sfx.customer.not_an_admin", "only an admin person of the customer asks to close it")
        profile = self._records.current(home, CustomerProfile, CUSTOMER_PROFILE_KIND)
        if profile is None:
            raise CustomerRefused("sfx.customer.not_open", "no open customer is recorded in this workspace")
        found = self._records.current(home, CustomerClosureRequest, CUSTOMER_CLOSURE_REQUEST_KIND)
        if found is not None and (found.reason_code, found.created_by) == (reason_code, requested_by):
            return found
        if self._records.current(home, CustomerClosureProgress, CUSTOMER_CLOSURE_PROGRESS_KIND) is not None:
            raise CustomerRefused("sfx.customer.closing", "the closing already runs under its approved request")
        return self._records.append(
            home,
            CustomerClosureRequest,
            CUSTOMER_CLOSURE_REQUEST_KIND,
            requested_by,
            reason_code=reason_code,
            profile_digest=profile.canonical_digest,
            workspace_ids=profile.order.workspace_ids,
            member_ids=tuple(member.principal_id for member in profile.order.members),
        )

    def close(
        self,
        home: SfxScope,
        *,
        approval: CustomerClosureApprovalRef | None,
        destination: Path,
        export_approval: AuditExportApprovalRef | None = None,
    ) -> ClosingResult:
        """``destination`` receives the export; it is written once, before anything is deleted."""
        require_host(self._tenant, home.tenant_id)
        proof = self._records.current(home, CustomerClosureProof, CUSTOMER_CLOSURE_PROOF_KIND)
        if proof is not None:
            return ClosingResult("CLOSED", proof=proof)
        request = self._records.current(home, CustomerClosureRequest, CUSTOMER_CLOSURE_REQUEST_KIND)
        if request is None:
            raise CustomerRefused("sfx.customer.no_request", "ask to close the customer first")
        self._approvals.require_closure_approval(approval, request)
        assert approval is not None
        scopes = tuple(SfxScope(home.tenant_id, workspace_id) for workspace_id in request.workspace_ids)
        progress = self._records.current(home, CustomerClosureProgress, CUSTOMER_CLOSURE_PROGRESS_KIND)
        if progress is None:
            progress = self._stop(home, scopes, request)
        if progress.request_digest != request.canonical_digest:
            raise CustomerRefused("sfx.customer.differs", "the closing runs under another request")
        if progress.stage == "STOPPED":
            progress, manifest = self._export(home, scopes, request, progress, export_approval, destination)
            if manifest is not None:
                return ClosingResult("AWAITING_EXPORT_APPROVAL", manifest=manifest)
        return ClosingResult("CLOSED", proof=self._delete(home, scopes, request, approval, progress))

    def _stop(
        self, home: SfxScope, scopes: Sequence[SfxScope], request: CustomerClosureRequest
    ) -> CustomerClosureProgress:
        """Suspend every deployment, which stops its schedules and events; may be repeated."""
        deployments: dict[tuple[str, str, str], SfxScope] = {}
        for item in scan(self._records.store, scopes):
            document = item.document()
            if item.version.schema_id == DeploymentRecord.SCHEMA_ID and document is not None:
                key = (item.scope.workspace_id, str(document["scenario_id"]), str(document["deployment_id"]))
                deployments[key] = item.scope
        stopped: list[StoppedDeployment] = []
        for (workspace_id, scenario_id, deployment_id), scope in sorted(deployments.items()):
            incident = self._incidents.suspend(
                scope, scenario_id, deployment_id, cause_code=_STOP_CAUSE, suspended_by=request.created_by
            )
            stopped.append(
                StoppedDeployment(
                    workspace_id=workspace_id,
                    scenario_id=scenario_id,
                    deployment_id=deployment_id,
                    incident_id=incident.incident_id,
                )
            )
        return self._save(
            home,
            request,
            stage="STOPPED",
            export_period_end=self._end_after(scan(self._records.store, scopes)),
            stopped=tuple(stopped),
        )

    def _export(
        self,
        home: SfxScope,
        scopes: Sequence[SfxScope],
        request: CustomerClosureRequest,
        progress: CustomerClosureProgress,
        approval: AuditExportApprovalRef | None,
        destination: Path,
    ) -> tuple[CustomerClosureProgress, CustomerAuditManifest | None]:
        """The manifest to approve, or the progress with the written export and the deletion plan."""
        found = scan(self._records.store, scopes)
        end = progress.export_period_end
        if any(item.erasable and not item.created_before(end) for item in found):
            end = self._end_after(found)
            progress = self._save(home, request, stage="STOPPED", export_period_end=end, stopped=progress.stopped)
        manifest = self._audit.prepare(
            home,
            period=MeteredPeriod(start=_EXPORT_START, end=end),
            prepared_by=request.created_by,
            workspace_ids=request.workspace_ids,
        )
        if approval is None or approval.approved_artifact_digest != manifest.canonical_digest:
            return progress, manifest
        export = self._audit.export(home, manifest=manifest, approval=approval)
        _deliver(export, destination)
        erasable = tuple(item for item in found if item.erasable)
        progress = self._save(
            home,
            request,
            stage="EXPORTED",
            export_period_end=end,
            stopped=progress.stopped,
            export_manifest_digest=manifest.canonical_digest,
            records=tuple(removed(item) for item in erasable),
            objects=self._removal.objects(found),
            directories=self._files.plan(found),
        )
        return progress, None

    def _delete(
        self,
        home: SfxScope,
        scopes: Sequence[SfxScope],
        request: CustomerClosureRequest,
        approval: CustomerClosureApprovalRef,
        progress: CustomerClosureProgress,
    ) -> CustomerClosureProof:
        for scope in scopes:
            self._access.revoke(scope, request.member_ids)
        found = scan(self._records.store, scopes)
        planned = (*progress.records, *progress.unexported)
        known = {(item.workspace_id, item.artifact_id, item.version) for item in planned}
        late = tuple(removed(item) for item in found if item.erasable and item.key not in known)
        planned_directories = set(progress.directories)
        late_directories = tuple(item for item in self._files.plan(found) if item not in planned_directories)
        if late or late_directories:
            progress = self._save(
                home,
                request,
                stage="EXPORTED",
                export_period_end=progress.export_period_end,
                stopped=progress.stopped,
                export_manifest_digest=progress.export_manifest_digest,
                records=progress.records,
                objects=progress.objects,
                directories=(*progress.directories, *late_directories),
                unexported=(*progress.unexported, *late),
            )
        processings = self._removal.processings(found)
        deletion_proofs = self._removal.erase(
            home.tenant_id,
            processings,
            (*progress.records, *progress.unexported),
            progress.objects,
            request.created_by,
        )
        self._files.erase(progress.directories)
        titled = sum(
            self._records.store.neutralize_work_items(scope, title=_NEUTRAL_TITLE, at=self._records.clock())
            for scope in scopes
        )
        after_erasure = scan(self._records.store, scopes)
        if any(item.erasable and item.version.body is not None for item in after_erasure):
            raise CustomerRefused("sfx.customer.not_erased", "a record of the customer is still readable; run again")
        memberships, grants = self._access.revoked_counts(scopes, request.member_ids)
        assert progress.export_manifest_digest is not None
        # The proof will be one of the kept records that name a member.
        own = sfx_artifact_id(CUSTOMER_SCENARIO, CUSTOMER_CLOSURE_PROOF_KIND, "own")
        of_proof = tuple(
            KeptField(
                workspace_id=home.workspace_id,
                artifact_id=own,
                version=1,
                field=field,
                contains="member_identifier",
            )
            for field in ("approver.principal_id", "created_by.principal_id")
        )
        return self._records.append(
            home,
            CustomerClosureProof,
            CUSTOMER_CLOSURE_PROOF_KIND,
            request.created_by,
            request_digest=request.canonical_digest,
            approver=approval.approver,
            export_manifest_digest=progress.export_manifest_digest,
            source_content_exported=False,
            stopped=progress.stopped,
            removed_records=progress.records,
            removed_objects=progress.objects,
            removed_without_export=progress.unexported,
            deletion_proofs=deletion_proofs,
            removed_directories=progress.directories,
            neutral_work_items=titled,
            kept_fields=(*kept_fields(after_erasure, request.member_ids), *of_proof),
            memberships_revoked=memberships,
            authority_grants_revoked=grants,
            stores=tuple(
                StoreEntry(
                    store_id=store.store_id,
                    treatment=STORE_TREATMENT[store.store_id][0],
                    reason=STORE_TREATMENT[store.store_id][1],
                )
                for store in DATA_STORES
            ),
            kept=tuple(
                KeptClass(
                    name=schema_id,
                    reason=reason,
                    # The proof is counted with the kept versions it will be one of.
                    count=sum(item.version.schema_id == schema_id for item in after_erasure)
                    + (schema_id == CustomerClosureProof.SCHEMA_ID),
                )
                for schema_id, reason in KEPT_RECORD_SCHEMAS.items()
            ),
            not_proven=tuple(NotProvenItem(name=name, reason=reason) for name, reason in NOT_PROVEN_PLATFORM.items()),
        )

    def _save(self, home: SfxScope, request: CustomerClosureRequest, **fields: object) -> CustomerClosureProgress:
        return self._records.append(
            home,
            CustomerClosureProgress,
            CUSTOMER_CLOSURE_PROGRESS_KIND,
            request.created_by,
            request_digest=request.canonical_digest,
            **fields,
        )

    def _end_after(self, found: Sequence[Found]) -> str:
        """An instant not before now that every erasable record is older than."""
        latest = max((item.at() for item in found if item.erasable), default=_EXPORT_START)
        return max(stamp(self._records.clock()), after(latest))


def _deliver(export: CustomerAuditExport, destination: Path) -> None:
    """Write the package in one step; an earlier identical delivery is accepted, anything else refused."""
    if destination.exists():
        for name, content in export.files:
            target = destination / name
            if not target.is_file() or compute_sha256_content_digest(target.read_bytes()) != (
                compute_sha256_content_digest(content)
            ):
                raise CustomerRefused(
                    "sfx.customer.destination", "the destination holds something else; name an empty one"
                )
        return
    partial = destination.with_name(destination.name + ".partial")
    if partial.exists():
        shutil.rmtree(partial)
    export.write(partial)
    partial.rename(destination)
