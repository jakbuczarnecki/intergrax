# © Artur Czarnecki. All rights reserved.

"""Parse, validate, show and canonicalize one SFX artifact from its bytes.

Parsing, schema selection and every refusal live here, so identical invalid input gives an
identical ``sfx.error`` through every door (PC-2). Errors never echo input values.
"""

from __future__ import annotations

import json
from typing import Any, Final

from pydantic import ValidationError

from ..canonical import DIGEST_FIELD, CanonicalizationError, canonical_digest, canonical_json_bytes, parse_json_strict
from ..contracts import CONTRACTS_BY_SCHEMA_ID, SfxRecord
from ..error_location import schema_message, schema_pointer
from .errors import SfxError

MAX_INPUT_BYTES: Final = 5 * 1024 * 1024
_PLACEHOLDER_DIGEST: Final = "sha256:" + "0" * 64


def _from_canonicalization(error: CanonicalizationError) -> SfxError:
    return SfxError(error.code, str(error).removeprefix(f"{error.code}: "))


def _parse_object(content: bytes) -> dict[str, Any]:
    if len(content) > MAX_INPUT_BYTES:
        raise SfxError("sfx.input.too_large", f"input exceeds {MAX_INPUT_BYTES} bytes")
    try:
        data = parse_json_strict(content)
    except CanonicalizationError as error:
        raise _from_canonicalization(error) from error
    except (RecursionError, ValueError) as error:
        raise SfxError("sfx.canonical.invalid_json", "input is not parseable JSON") from error
    if not isinstance(data, dict):
        raise SfxError("sfx.validation.not_object", "an artifact is a JSON object")
    return data


def _contract_of(data: dict[str, Any]) -> type[SfxRecord]:
    schema_id = data.get("schema_version")
    if not isinstance(schema_id, str):
        raise SfxError("sfx.validation.schema_missing", "schema_version is missing", pointer="/schema_version")
    contract = CONTRACTS_BY_SCHEMA_ID.get(schema_id)
    if contract is None:
        raise SfxError("sfx.validation.schema_unknown", "unknown schema_version", pointer="/schema_version")
    return contract


def _validated(data: dict[str, Any]) -> SfxRecord:
    contract = _contract_of(data)
    try:
        record = contract.model_validate_json(json.dumps(data, ensure_ascii=True))
        # The canonical form must exist (I-JSON integers, no lone surrogates).
        canonical_json_bytes(record)
    except ValidationError as error:
        found = [
            (schema_pointer(contract, item["loc"]), item["type"], schema_message(item))
            for item in error.errors(include_url=False)
        ]
        pointer, _, message = min(found)
        # ``from None``: the validation error holds the input.
        raise SfxError("sfx.validation.failed", message, pointer=pointer) from None
    except CanonicalizationError as error:
        raise _from_canonicalization(error) from error
    except (RecursionError, ValueError) as error:
        raise SfxError("sfx.canonical.invalid_value", "input has no canonical form") from error
    return record


def load_artifact(content: bytes) -> SfxRecord:
    """Strictly parsed, schema-valid artifact whose stored digest matches its content (CF-9)."""
    record = _validated(_parse_object(content))
    try:
        return record.verify_digest()
    except CanonicalizationError as error:
        raise _from_canonicalization(error) from error


def load_draft(content: bytes) -> SfxRecord:
    """Schema-valid artifact with any or no stored digest; its digest is recomputed (TV-08)."""
    data = _parse_object(content)
    data[DIGEST_FIELD] = _PLACEHOLDER_DIGEST
    record = _validated(data)
    return record.model_copy(update={DIGEST_FIELD: canonical_digest(record)})
