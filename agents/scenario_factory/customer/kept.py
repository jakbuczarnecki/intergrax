# © Artur Czarnecki. All rights reserved.

"""Which fields of the kept records hold free text or a member identifier, for a person to decide on."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from typing import Any

from ..intake.processing_contracts import CustomerDataProcessingRecord
from .classification import KEPT_RECORD_SCHEMAS
from .contracts import KeptField
from .records import Found

#: The fields of kept records whose text a person typed. ``[]`` stands for every element of a list.
FREE_TEXT_FIELDS = {
    CustomerDataProcessingRecord.SCHEMA_ID: frozenset(
        {
            "legal_basis",
            "purpose",
            "source_origins[]",
            "sub_processors[].name",
            "sub_processors[].purpose",
            "sub_processors[].location",
            "unmasked_fields[].table",
            "unmasked_fields[].column",
        }
    )
}


def kept_fields(found: Sequence[Found], member_ids: Sequence[str]) -> tuple[KeptField, ...]:
    members = set(member_ids)
    listed: set[tuple[str, str, int, str, str]] = set()
    for item in found:
        document = item.document()
        if item.version.schema_id not in KEPT_RECORD_SCHEMAS or document is None:
            continue
        free = FREE_TEXT_FIELDS.get(item.version.schema_id, frozenset())
        for field, value in _leaves(document, ""):
            if field in free:
                listed.add((*item.key, field, "free_text"))
            if value in members:
                listed.add((*item.key, field, "member_identifier"))
    return tuple(
        KeptField.model_validate(
            {
                "workspace_id": workspace_id,
                "artifact_id": artifact_id,
                "version": version,
                "field": field,
                "contains": contains,
            }
        )
        for workspace_id, artifact_id, version, field, contains in sorted(listed)
    )


def _leaves(value: Any, path: str) -> Iterator[tuple[str, str]]:
    if isinstance(value, dict):
        for name, child in value.items():
            yield from _leaves(child, f"{path}.{name}" if path else str(name))
    elif isinstance(value, list):
        for child in value:
            yield from _leaves(child, f"{path}[]")
    elif isinstance(value, str):
        yield path, value
