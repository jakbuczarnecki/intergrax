# © Artur Czarnecki. All rights reserved.

"""SFX canonical form and digest (RFC 8785 JCS; SFX_CANONICALIZATION.md CF-1..CF-11).

The platform has no RFC 8785 helper: ``intergrax.contracts.canonical_payload_hash`` uses
``json.dumps(sort_keys=True, default=str)``, which differs from JCS in escaping, number
formatting and key order. The digest text format is the platform one and is reused.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from decimal import Decimal
from typing import Any

from intergrax.contracts.validation import compute_sha256_content_digest
from pydantic import BaseModel

DIGEST_FIELD = "canonical_digest"
MAX_SAFE_INTEGER = 2**53 - 1

_ESCAPES = {
    0x08: "\\b",
    0x09: "\\t",
    0x0A: "\\n",
    0x0C: "\\f",
    0x0D: "\\r",
    0x22: '\\"',
    0x5C: "\\\\",
}
_ESCAPE_TABLE = {
    **{code: f"\\u{code:04x}" for code in range(0x20)},
    **_ESCAPES,
}


class CanonicalizationError(ValueError):
    """A value has no canonical form, or a stored digest does not match it."""

    def __init__(self, message: str, *, code: str = "sfx.canonical.invalid_value") -> None:
        super().__init__(f"{code}: {message}")
        self.code = code


def _string(value: str) -> str:
    try:
        value.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise CanonicalizationError("lone surrogate in string") from exc
    return f'"{value.translate(_ESCAPE_TABLE)}"'


def _number(value: float) -> str:
    """Format a finite double as ECMAScript ``Number.prototype.toString`` does."""
    if not math.isfinite(value):
        raise CanonicalizationError("NaN and Infinity are not JSON numbers")
    if value == 0:
        return "0"
    sign = "-" if value < 0 else ""
    parts = Decimal(float.__repr__(abs(value))).as_tuple()
    raw = "".join(str(digit) for digit in parts.digits)
    digits = raw.rstrip("0")
    exponent = int(parts.exponent) + len(raw) - len(digits)
    count = len(digits)
    point = exponent + count
    if count <= point <= 21:
        return f"{sign}{digits}{'0' * (point - count)}"
    if 0 < point <= 21:
        return f"{sign}{digits[:point]}.{digits[point:]}"
    if -6 < point <= 0:
        return f"{sign}0.{'0' * -point}{digits}"
    mantissa = digits if count == 1 else f"{digits[0]}.{digits[1:]}"
    power = point - 1
    return f"{sign}{mantissa}e{'+' if power >= 0 else '-'}{abs(power)}"


def _serialize(value: Any, out: list[str]) -> None:
    if value is None:
        out.append("null")
    elif value is True:
        out.append("true")
    elif value is False:
        out.append("false")
    elif isinstance(value, str):
        out.append(_string(value))
    elif isinstance(value, int):
        if abs(value) > MAX_SAFE_INTEGER:
            raise CanonicalizationError("integer outside the I-JSON safe range")
        out.append(int.__repr__(value))
    elif isinstance(value, float):
        out.append(_number(value))
    elif isinstance(value, Mapping):
        if not all(isinstance(key, str) for key in value):
            raise CanonicalizationError("object member names must be strings")
        out.append("{")
        # RFC 8785 3.2.3: order by UTF-16 code units, not by code points.
        ordered = sorted(value, key=lambda key: key.encode("utf-16-be", "surrogatepass"))
        for index, key in enumerate(ordered):
            if index:
                out.append(",")
            out.append(_string(key))
            out.append(":")
            _serialize(value[key], out)
        out.append("}")
    elif isinstance(value, (list, tuple)):
        out.append("[")
        for index, item in enumerate(value):
            if index:
                out.append(",")
            _serialize(item, out)
        out.append("]")
    else:
        raise CanonicalizationError(f"type {type(value).__name__} is not JSON data")


def canonical_json_bytes(value: Any) -> bytes:
    """Return the canonical bytes of a contract instance or of JSON-compatible data.

    The top-level ``canonical_digest`` member is excluded (CF-2); nested ones are kept.
    """
    if isinstance(value, BaseModel):
        value = value.model_dump(mode="json", by_alias=True)
    if isinstance(value, Mapping):
        value = {key: item for key, item in value.items() if key != DIGEST_FIELD}
    out: list[str] = []
    _serialize(value, out)
    return "".join(out).encode("utf-8")


def canonical_digest(value: Any) -> str:
    """Return ``sha256:<64 lowercase hex>`` of :func:`canonical_json_bytes` (CF-8)."""
    return compute_sha256_content_digest(canonical_json_bytes(value))


def _reject_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, item in pairs:
        if key in result:
            raise CanonicalizationError("duplicate object member", code="sfx.canonical.duplicate_key")
        result[key] = item
    return result


def _reject_constant(_: str) -> Any:
    raise CanonicalizationError("NaN, Infinity and a number beyond the range of a double are not accepted")


def _finite(token: str) -> float:
    """``1e400`` would become Infinity here and in every transport that parses before this function."""
    value = float(token)
    return value if math.isfinite(value) else _reject_constant(token)


def parse_json_strict(text: str | bytes) -> Any:
    """Parse JSON text, rejecting duplicate member names, NaN, Infinity and numbers that become Infinity."""
    try:
        return json.loads(
            text, object_pairs_hook=_reject_duplicates, parse_constant=_reject_constant, parse_float=_finite
        )
    except json.JSONDecodeError as exc:
        # The decoder's message and position quote nothing of the input.
        raise CanonicalizationError(str(exc), code="sfx.canonical.invalid_json") from exc
    except UnicodeDecodeError as exc:
        raise CanonicalizationError("input is not valid Unicode text", code="sfx.canonical.invalid_json") from exc
    except RecursionError as exc:
        raise CanonicalizationError("input is nested too deeply", code="sfx.canonical.invalid_json") from exc
    except CanonicalizationError:
        raise
    except ValueError as exc:
        # The interpreter refuses to read a whole number with thousands of digits.
        raise CanonicalizationError("a number has too many digits", code="sfx.canonical.invalid_json") from exc


def answer_value(text: str) -> Any:
    """The value of an answer text: a JSON object or array stays structured, all else is the text.

    JSON that has no canonical form is text as well.

    The runner reads an answer and the evaluation reads the expected outcome with this rule;
    ``reporting/verify_bundle.py`` repeats it, because it runs without this package.
    """
    if text.lstrip().startswith(("{", "[")):
        try:
            value = parse_json_strict(text)
            canonical_json_bytes(value)
        except (ValueError, RecursionError):
            return text
        return value
    return text
