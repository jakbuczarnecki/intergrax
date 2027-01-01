# © Artur Czarnecki. All rights reserved.

"""SFP-S12-01: register family assets, record rights to reuse them, and offer them to a customer.

The entries live in the catalog sidecar of one tenant and workspace (ADR-SFX-005), in a work item
of their own. A customer is named by ``customer_ref``; an asset of one customer is offered to
another only through a recorded right for exactly that content.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Final

from intergrax.contracts.validation import compute_sha256_content_digest
from pydantic import ValidationError

from ..canonical import CanonicalizationError, canonical_digest
from ..contracts import PrincipalRef
from ..intake.dataset import DataSet
from ..persistence import SfxArtifactStore, SfxConflict, SfxScope, sfx_artifact_id
from ..persistence.scope import FAMILY_ASSET_KIND, FAMILY_ASSET_WORK_ITEM
from ..specification.semantic_mapping import SemanticMapping
from .errors import CatalogError
from .family_records import AssetKind, AssetProvenance, FamilyAssetEntry, ReuseRight
from .family_screen import screen_asset

#: Members of an entry that a new version may change without changing the asset.
_ENVELOPE: Final = frozenset({"canonical_digest", "version", "created_at", "created_by", "reuse_rights"})


@dataclass(frozen=True, slots=True)
class AssetSubmission:
    family_id: str
    asset_id: str
    asset_kind: AssetKind
    title: str
    summary: str
    #: The asset itself as JSON; it is screened and digested, not stored here.
    content: bytes
    content_ref: str
    provenance: AssetProvenance | None
    attested_by: PrincipalRef
    #: The customer data the asset was made from, when it is still there to compare with.
    source_data: DataSet | None = None


class FamilyAssetCatalog:
    def __init__(self, records: SfxArtifactStore) -> None:
        self._records = records

    def register(
        self, scope: SfxScope, submission: AssetSubmission, *, actor: PrincipalRef, at: datetime
    ) -> FamilyAssetEntry:
        """A new asset or a new content of it; rights given for an earlier content do not carry over."""
        provenance = submission.provenance
        if provenance is None:
            raise CatalogError(
                f"{submission.asset_id}: state where the asset comes from (customer, scenario, sources)",
                code="sfx.catalog.asset_no_provenance",
            )
        texts = (submission.title, submission.summary, submission.content_ref, *provenance.source_refs)
        parsed = screen_asset(submission.content, texts, submission.source_data)
        if submission.asset_kind == "SEMANTIC_MAPPING":
            _require_mapping(scope, parsed, provenance.source_scenario_id)
        digest = compute_sha256_content_digest(submission.content)
        existing = self.entries(scope)
        identity = (submission.family_id, submission.asset_kind, submission.asset_id)
        head = next((item for item in existing if _identity(item) == identity), None)
        owner = provenance.customer_ref
        # The same content under another owner would offer it without that owner's right.
        if any(item.content_digest == digest and item.provenance.customer_ref != owner for item in existing):
            raise CatalogError(
                "this content is registered for another owner; ask that owner for a right to reuse it",
                code="sfx.catalog.asset_other_owner",
            )
        if head is not None and (head.provenance.customer_ref, head.scenario_id) != (
            owner,
            provenance.source_scenario_id,
        ):
            raise CatalogError(
                f"{submission.asset_id}: the asset id belongs to another owner or scenario; use another id",
                code="sfx.catalog.asset_other_owner",
            )
        key = canonical_digest(list(identity)).removeprefix("sha256:")
        try:
            entry = FamilyAssetEntry.sealed(
                tenant_id=scope.tenant_id,
                workspace_id=scope.workspace_id,
                work_item_id=FAMILY_ASSET_WORK_ITEM,
                scenario_id=provenance.source_scenario_id,
                artifact_id=sfx_artifact_id(provenance.source_scenario_id, FAMILY_ASSET_KIND, key),
                version=1 if head is None else head.version + 1,
                created_at=at,
                created_by=actor,
                family_id=submission.family_id,
                asset_id=submission.asset_id,
                asset_kind=submission.asset_kind,
                title=submission.title,
                summary=submission.summary,
                content_digest=digest,
                content_ref=submission.content_ref,
                provenance=provenance,
                attested_by=submission.attested_by,
                source_values_check="NOT_MEASURED" if submission.source_data is None else "COMPARED",
                reuse_rights=head.reuse_rights if head is not None and head.content_digest == digest else (),
            )
        except ValidationError as exc:
            reasons = "; ".join(f"{error['loc']}: {error['msg']}" for error in exc.errors())
            raise CatalogError(f"correct {reasons}", code="sfx.catalog.asset_invalid") from exc
        if head is not None and _asset_of(head) == _asset_of(entry):
            return head
        self._open_container(scope, actor, at)
        self._records.append_envelope(scope, entry)
        return entry

    def grant_reuse(
        self,
        scope: SfxScope,
        *,
        family_id: str,
        asset_kind: AssetKind,
        asset_id: str,
        content_digest: str,
        right: ReuseRight,
    ) -> FamilyAssetEntry:
        """Record the right of one other customer to the content named by ``content_digest``."""
        head = self._head(scope, family_id, asset_kind, asset_id)
        if head.content_digest != content_digest:
            raise CatalogError(
                f"{asset_id}: the right names another content; read the entry and grant again",
                code="sfx.catalog.asset_changed",
            )
        if right in head.reuse_rights:
            return head
        others = tuple(item for item in head.reuse_rights if item.customer_ref != right.customer_ref)
        fields = dict(head)
        del fields["canonical_digest"]
        fields.update(
            version=head.version + 1,
            created_at=right.granted_at,
            created_by=right.granted_by,
            reuse_rights=(*others, right),
        )
        try:
            entry = FamilyAssetEntry.sealed(**fields)
        except ValidationError as exc:
            reasons = "; ".join(error["msg"] for error in exc.errors())
            raise CatalogError(f"{asset_id}: {reasons}", code="sfx.catalog.asset_right") from exc
        self._records.append_envelope(scope, entry)
        return entry

    def offered(
        self, scope: SfxScope, customer_ref: str, *, family_id: str | None = None
    ) -> tuple[FamilyAssetEntry, ...]:
        """The current assets that may be offered to ``customer_ref``."""
        _require_customer(customer_ref)
        return tuple(
            item
            for item in self.entries(scope)
            if item.offered_to(customer_ref) and (family_id is None or item.family_id == family_id)
        )

    def require_offer(
        self,
        scope: SfxScope,
        customer_ref: str,
        *,
        family_id: str,
        asset_kind: AssetKind,
        asset_id: str,
    ) -> FamilyAssetEntry:
        _require_customer(customer_ref)
        head = self._head(scope, family_id, asset_kind, asset_id)
        if not head.offered_to(customer_ref):
            raise CatalogError(
                f"{asset_id}: no recorded right to offer it to this customer; record the owner's right first",
                code="sfx.catalog.asset_no_right",
            )
        return head

    def entries(self, scope: SfxScope) -> tuple[FamilyAssetEntry, ...]:
        """Current entries of the caller's tenant and workspace; not an offer to a customer."""
        found = (
            self._records.current(scope, artifact_id, FamilyAssetEntry)
            for artifact_id in self._records.artifact_ids(scope, FAMILY_ASSET_WORK_ITEM)
        )
        return tuple(sorted((item for item in found if item is not None), key=_identity))

    def _head(self, scope: SfxScope, family_id: str, asset_kind: AssetKind, asset_id: str) -> FamilyAssetEntry:
        wanted = (family_id, asset_kind, asset_id)
        head = next((item for item in self.entries(scope) if _identity(item) == wanted), None)
        if head is None:
            raise CatalogError(f"{asset_id}: no such family asset", code="sfx.catalog.not_found")
        return head

    def _open_container(self, scope: SfxScope, actor: PrincipalRef, at: datetime) -> None:
        try:
            self._records.open_scenario(
                scope, work_item_id=FAMILY_ASSET_WORK_ITEM, principal_id=actor.principal_id, at=at
            )
        except SfxConflict:
            self._records.require_work_item(scope, FAMILY_ASSET_WORK_ITEM)


def _asset_of(entry: FamilyAssetEntry) -> dict[str, object]:
    return {name: value for name, value in dict(entry).items() if name not in _ENVELOPE}


def _identity(entry: FamilyAssetEntry) -> tuple[str, str, str]:
    return entry.family_id, entry.asset_kind, entry.asset_id


def _require_customer(customer_ref: str) -> None:
    if not customer_ref.strip():
        raise CatalogError("name the customer the assets are offered to", code="sfx.catalog.asset_no_customer")


def _require_mapping(scope: SfxScope, parsed: object, scenario_id: str) -> None:
    try:
        mapping = SemanticMapping.model_validate(parsed).verify_digest()
    except (ValidationError, CanonicalizationError) as exc:
        raise CatalogError(
            "the content is not an unchanged sfx.semantic_mapping.v1 record", code="sfx.catalog.asset_format"
        ) from exc
    if (mapping.tenant_id, mapping.workspace_id, mapping.scenario_id) != (
        scope.tenant_id,
        scope.workspace_id,
        scenario_id,
    ):
        raise CatalogError(
            "the mapping belongs to another scope or scenario than its provenance states",
            code="sfx.catalog.asset_provenance_mismatch",
        )
