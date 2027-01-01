# © Artur Czarnecki. All rights reserved.

"""Refuse an asset that shows customer data or secrets.

A bounded help, not a proof: it finds e-mail addresses, account numbers (IBAN), runs of nine or
more digits, secrets known to source intake and, when the source data is given, its cell values.
Names, addresses and short identifiers pass unless the source data is compared, so a person still
attests the asset.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from typing import Final

from ..canonical import CanonicalizationError, parse_json_strict
from ..intake.dataset import DataSet
from ..intake.screening import ScreeningLimits, screen_upload
from .errors import CatalogError

MAX_ASSET_BYTES: Final = 1024 * 1024
#: Shorter cell values (currency codes, flags, small numbers) say nothing about a customer.
_MIN_VALUE_CHARS: Final = 5

# Every quantifier is bounded or consumes a digit, so no input makes the search quadratic.
_DIGESTS: Final = re.compile(r"sha256:[0-9a-f]{64}")
_DATES: Final = re.compile(
    r"[0-9]{4}-[0-9]{2}-[0-9]{2}(?:[T ][0-9]{2}:[0-9]{2}(?::[0-9]{2}(?:\.[0-9]{1,9})?)?(?:Z|[+-][0-9]{2}:[0-9]{2})?)?"
)
_PATTERNS: Final = (
    ("an e-mail address", re.compile(r"[A-Za-z0-9._%+-]{1,64}@[A-Za-z0-9-]{1,63}\.[A-Za-z]")),
    ("an account number (IBAN)", re.compile(r"\b[A-Z]{2}[0-9]{2}[A-Z0-9]{11,30}\b")),
    ("a run of nine or more digits", re.compile(r"(?<![0-9])[0-9](?:[ -]?[0-9]){8,}")),
)


def screen_asset(content: bytes, texts: tuple[str, ...], source_data: DataSet | None) -> object:
    """The parsed JSON of a clean asset; ``texts`` are the words of its catalog entry."""
    if len(content) > MAX_ASSET_BYTES:
        raise CatalogError("split the asset; the limit is 1 MiB", code="sfx.catalog.asset_too_large")
    screened = screen_upload(content, kind="TEXT", limits=ScreeningLimits())
    if screened.status != "SCAN_PASS":
        reasons = ", ".join(reason.value for reason in screened.reasons)
        raise CatalogError(f"the asset did not pass screening ({reasons})", code="sfx.catalog.asset_screening")
    try:
        parsed = parse_json_strict(content)
    except CanonicalizationError as exc:
        raise CatalogError("hand in the asset as strict JSON", code="sfx.catalog.asset_format") from exc
    strings = (*_strings(parsed), *texts)
    for text in strings:
        plain = _DATES.sub(" ", _DIGESTS.sub(" ", text))
        for what, pattern in _PATTERNS:
            if pattern.search(plain):
                raise CatalogError(
                    f"the asset holds {what}; remove it or replace it with a synthetic placeholder",
                    code="sfx.catalog.asset_customer_data",
                )
    if source_data is not None:
        _compare(strings, source_data)
    return parsed


def _compare(strings: tuple[str, ...], data: DataSet) -> None:
    haystack = "\n".join(strings).casefold()
    names = {column.name.casefold() for table in data.tables for column in table.columns}
    values = {
        value.text.strip().casefold() for table in data.tables for record in table.records for value in record.values
    }
    for value in values - names:
        if len(value) >= _MIN_VALUE_CHARS and value in haystack:
            raise CatalogError(
                "the asset repeats a value of the customer data; remove it (the value is not shown here)",
                code="sfx.catalog.asset_customer_data",
            )


def _strings(node: object) -> Iterator[str]:
    """Every member name, string and whole number, so that escapes hide nothing."""
    stack = [node]
    while stack:
        item = stack.pop()
        if isinstance(item, dict):
            for key, value in item.items():
                yield str(key)
                stack.append(value)
        elif isinstance(item, list):
            stack.extend(item)
        elif isinstance(item, str):
            yield item
        elif isinstance(item, (int, float)) and not isinstance(item, bool):
            yield str(item)
