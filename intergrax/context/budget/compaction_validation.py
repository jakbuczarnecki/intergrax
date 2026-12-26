# © Artur Czarnecki. All rights reserved.

"""Validation boundary for compaction results (CE-02-R1, IIS-W5-05)."""

from __future__ import annotations

import re

from intergrax.context.budget.compaction import ContextCompactionResult
from intergrax.context.contracts import (
    ContextAuthorityClass,
    ContextFragment,
    content_hash_for_text,
)
from intergrax.context.errors import ContextProviderLifecycleError
from intergrax.contracts.data_classification import DataClassification

_SENSITIVITY_RANK: dict[DataClassification, int] = {
    DataClassification.PUBLIC: 0,
    DataClassification.INTERNAL: 1,
    DataClassification.CONFIDENTIAL: 2,
    DataClassification.RESTRICTED: 3,
}

_AUTHORITATIVE_CLASSES = frozenset(
    {ContextAuthorityClass.CANONICAL_MEMORY, ContextAuthorityClass.SYSTEM_CONTEXT},
)

_ARTIFACT_SCHEME = "artifact://"
_ARTIFACT_REFERENCE_RE = re.compile(r"artifact://[^\s\[\]()<>\"',;]+")


class _CompactionRejectedError(ContextProviderLifecycleError, ValueError):
    """Typed rejection; ``keep_original`` separates information loss from strategy violations."""

    def __init__(self, reason_code: str, *, keep_original: bool = False) -> None:
        self.reason_code = reason_code
        self.keep_original = keep_original
        super().__init__(reason_code)


def _artifact_references(text: str) -> frozenset[str]:
    return frozenset(_ARTIFACT_REFERENCE_RE.findall(text))


def _reference_tenant(reference: str) -> str:
    return reference.removeprefix(_ARTIFACT_SCHEME).split("/", 1)[0]


def validate_compaction_result(
    original: ContextFragment,
    result: ContextCompactionResult,
) -> None:
    """Fail closed when compaction breaks governance invariants or loses information."""
    _validate_identity(original, result)
    _validate_preservation(original, result.fragment)


def _validate_identity(original: ContextFragment, result: ContextCompactionResult) -> None:
    compacted = result.fragment
    if compacted.fragment_id != original.fragment_id:
        raise _CompactionRejectedError("compaction.fragment_id_changed")
    if compacted.source != original.source:
        raise _CompactionRejectedError("compaction.source_changed")
    if compacted.source_id != original.source_id:
        raise _CompactionRejectedError("compaction.source_id_changed")
    if compacted.scope_ref != original.scope_ref:
        raise _CompactionRejectedError("compaction.scope_ref_changed")
    if compacted.authority_class != original.authority_class:
        raise _CompactionRejectedError("compaction.authority_changed")
    if _SENSITIVITY_RANK[compacted.sensitivity] < _SENSITIVITY_RANK[original.sensitivity]:
        raise _CompactionRejectedError("compaction.sensitivity_relaxed")
    if compacted.provider_provenance != original.provider_provenance:
        raise _CompactionRejectedError("compaction.provider_provenance_changed")
    if compacted.mandatory != original.mandatory:
        raise _CompactionRejectedError("compaction.mandatory_changed")

    expected_input_hash = original.content_hash or content_hash_for_text(original.content)
    if result.provenance.input_content_hash != expected_input_hash:
        raise _CompactionRejectedError("compaction.input_hash_mismatch")
    output_hash = content_hash_for_text(compacted.content)
    if compacted.content_hash != output_hash or result.provenance.output_content_hash != output_hash:
        raise _CompactionRejectedError("compaction.output_hash_mismatch")
    if original.fragment_id not in result.provenance.source_fragment_ids:
        raise _CompactionRejectedError("compaction.provenance_fragment_mismatch")

    tenant_id = original.scope_ref.tenant_id if original.scope_ref is not None else None
    for reference in _artifact_references(compacted.content):
        if reference in original.content:
            continue
        if tenant_id is not None and _reference_tenant(reference) != tenant_id:
            raise _CompactionRejectedError("compaction.cross_tenant_reference")
        raise _CompactionRejectedError("compaction.reference_introduced")


def _validate_preservation(original: ContextFragment, compacted: ContextFragment) -> None:
    references = _artifact_references(original.content)
    if original.scope_ref is not None and any(
        _reference_tenant(reference) != original.scope_ref.tenant_id for reference in references
    ):
        raise _CompactionRejectedError("compaction.cross_tenant_reference", keep_original=True)
    if not references <= _artifact_references(compacted.content):
        raise _CompactionRejectedError("compaction.required_reference_lost", keep_original=True)
    if any(
        key not in compacted.metadata or compacted.metadata[key] != value for key, value in original.metadata.items()
    ):
        raise _CompactionRejectedError("compaction.metadata_lost", keep_original=True)
    if (
        compacted.confidence_score != original.confidence_score
        or compacted.trust_score != original.trust_score
        or compacted.conflict_key != original.conflict_key
    ):
        raise _CompactionRejectedError("compaction.uncertainty_changed", keep_original=True)

    if content_hash_for_text(compacted.content) == content_hash_for_text(original.content):
        return
    if original.conflict_key:
        raise _CompactionRejectedError("compaction.contradiction_reduced", keep_original=True)
    if original.authority_class in _AUTHORITATIVE_CLASSES:
        raise _CompactionRejectedError("compaction.authoritative_content_replaced", keep_original=True)
