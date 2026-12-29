# © Artur Czarnecki. All rights reserved.

"""Envelope members a client may leave out because the service derives them.

``tenant_id`` comes from the authenticated caller and ``canonical_digest`` from the record itself.
A stated value is never replaced, so a wrong one is refused as before.
"""

from __future__ import annotations

import json

from pydantic import ValidationError

from ..canonical import DIGEST_FIELD, CanonicalizationError, canonical_digest, parse_json_strict
from ..contracts.base import SfxRecord
from .policy import SfxRequestContext

DERIVED_MEMBERS = ("tenant_id", DIGEST_FIELD)


def complete_record(
    path: tuple[str, ...], record_type: type[SfxRecord], content: bytes, context: SfxRequestContext
) -> bytes:
    """``content`` with the omitted members of the record at ``path``; otherwise unchanged.

    Input the loader would refuse is returned as it came, so it is refused there.
    """
    try:
        document = parse_json_strict(content)
    except (CanonicalizationError, RecursionError, ValueError):
        return content
    record = document
    for name in path:
        record = record.get(name) if isinstance(record, dict) else None
    if not isinstance(record, dict):
        return content
    changed = False
    if "tenant_id" not in record and context.tenant_id is not None:
        record["tenant_id"] = context.tenant_id
        changed = True
    if DIGEST_FIELD not in record:
        record[DIGEST_FIELD] = "sha256:" + "0" * 64
        try:
            draft = record_type.model_validate_json(json.dumps(record))
            record[DIGEST_FIELD] = canonical_digest(draft)
        except (ValidationError, CanonicalizationError, RecursionError, TypeError, ValueError):
            pass  # The loader names what is wrong with the record.
        changed = True
    return json.dumps(document).encode("ascii") if changed else content
