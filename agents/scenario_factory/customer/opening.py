# © Artur Czarnecki. All rights reserved.

"""Opening a customer as one resumable operation, and intake registration inside its limits."""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime, timedelta

from ..contracts import PrincipalRef
from ..intake.dataplane import CustomerDataPlane
from ..intake.processing_contracts import CustomerDataProcessingRecord
from ..intake.processing_ref import ProcessingRef
from ..persistence import SfxArtifactStore, SfxScope
from ..persistence.scope import (
    CUSTOMER_CLOSURE_PROGRESS_KIND,
    CUSTOMER_CLOSURE_PROOF_KIND,
    CUSTOMER_PROFILE_KIND,
)
from .access import CustomerAccess
from .contracts import CustomerClosureProgress, CustomerClosureProof, CustomerOrder, CustomerProfile
from .errors import CustomerRefused
from .records import CustomerRecords, require_host, scan


class CustomerOpening:
    def __init__(
        self,
        *,
        host_tenant_id: str,
        records: SfxArtifactStore,
        access: CustomerAccess,
        plane: CustomerDataPlane,
        clock: Callable[[], datetime],
    ) -> None:
        self._tenant = host_tenant_id
        self._records = CustomerRecords(records, clock)
        self._access = access
        self._plane = plane

    def open(self, tenant_id: str, order: CustomerOrder, *, opened_by: PrincipalRef) -> CustomerProfile:
        """Profile first, then access: a repeated call finishes what an interrupted one left."""
        require_host(self._tenant, tenant_id)
        if opened_by.actor_kind != "HUMAN":
            raise CustomerRefused("sfx.customer.not_a_person", "only a person opens a customer")
        scopes = tuple(SfxScope(tenant_id, workspace_id) for workspace_id in order.workspace_ids)
        for scope in scopes:
            self._require_not_closing(scope)
        home = scopes[0]
        profile = self._records.current(home, CustomerProfile, CUSTOMER_PROFILE_KIND)
        if profile is None:
            profile = self._records.append(home, CustomerProfile, CUSTOMER_PROFILE_KIND, opened_by, order=order)
        elif profile.order != order:
            raise CustomerRefused("sfx.customer.differs", "the customer is already open with another order")
        for scope in scopes:
            self._access.ensure(scope, order.members)
        return profile

    def register_processing(self, home: SfxScope, ref: ProcessingRef, record: CustomerDataProcessingRecord) -> None:
        """``CustomerDataPlane.register`` within the retention and count limits of the customer."""
        require_host(self._tenant, home.tenant_id)
        self._require_not_closing(home)
        profile = self._records.current(home, CustomerProfile, CUSTOMER_PROFILE_KIND)
        if profile is None:
            raise CustomerRefused("sfx.customer.not_open", "open the customer first")
        order = profile.order
        if ref.scope.tenant_id != home.tenant_id or ref.scope.workspace_id not in order.workspace_ids:
            raise CustomerRefused("sfx.customer.outside", "the processing is not in a workspace of this customer")
        longest = datetime.fromisoformat(record.created_at) + timedelta(days=order.limits.retention_days)
        if datetime.fromisoformat(record.retention_until) > longest:
            raise CustomerRefused(
                "sfx.customer.retention", f"retention exceeds {order.limits.retention_days} days; shorten it"
            )
        scopes = tuple(SfxScope(home.tenant_id, workspace_id) for workspace_id in order.workspace_ids)
        known = {
            (item.scope.workspace_id, item.version.artifact_id)
            for item in scan(self._records.store, scopes)
            if item.version.schema_id == CustomerDataProcessingRecord.SCHEMA_ID
        }
        known.add((ref.scope.workspace_id, ref.artifact_id()))
        if len(known) > order.limits.max_processings:
            raise CustomerRefused(
                "sfx.customer.limit", f"the customer is limited to {order.limits.max_processings} processings"
            )
        self._plane.register(ref, record)

    def _require_not_closing(self, scope: SfxScope) -> None:
        if self._records.current(scope, CustomerClosureProof, CUSTOMER_CLOSURE_PROOF_KIND) is not None:
            raise CustomerRefused("sfx.customer.closed", "the customer of this workspace was closed")
        if self._records.current(scope, CustomerClosureProgress, CUSTOMER_CLOSURE_PROGRESS_KIND) is not None:
            raise CustomerRefused("sfx.customer.closing", "the customer is being closed")
