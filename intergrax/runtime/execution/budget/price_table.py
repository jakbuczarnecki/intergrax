# © Artur Czarnecki. All rights reserved.

"""Versioned, file-backed price source owned by Execution (AHS-XP-02).

A price table is one JSON file: a ``price_ref`` version id, per-model rates per 1000 tokens and a
sha256 digest over the canonical content. The owner loads and verifies it; a table whose digest
does not match, whose schema is invalid or whose digest differs from an optional pin is refused.
A model that is not in the table is unpriced: its cost stays not measurable and admission blocks.

Schema 1 holds numeric rates only. Schema 2 (the product table) records per model its providers,
the source URL and the retrieval date of its rates; a model whose rates are ``null`` is unpriced and
carries no source and no date. This module ships no vendor prices; a rate enters the product table
only with the vendor's official source URL and the date it was retrieved.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from intergrax.runtime.execution.budget.aggregate_accounting import ModelPrice

PRICE_TABLE_SCHEMA_VERSION = 1
PRICE_TABLE_SCHEMA_VERSION_SOURCED = 2
PRICE_TABLE_SCHEMA_VERSION_NOTED = 3
_SOURCED_KEYS = {"providers", "source_url", "retrieved_on", "input_per_1k", "output_per_1k"}


class PriceTableError(ValueError):
    """The price table is missing, malformed, tampered or does not match its pin."""


def price_table_digest(
    price_ref: str,
    models: Mapping[str, Mapping[str, object]],
    schema_version: int = PRICE_TABLE_SCHEMA_VERSION,
) -> str:
    """sha256 over the canonical content (schema version, ``price_ref`` and model entries)."""
    canonical = json.dumps(
        {"schema_version": schema_version, "price_ref": price_ref, "models": models},
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _rate(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value) or value < 0:
        raise PriceTableError("rates must be finite non-negative numbers")
    return float(value)


@dataclass(frozen=True, slots=True)
class FilePriceSource:
    """``PriceSource`` over a verified price table; immutable after loading."""

    price_ref: str
    digest: str
    prices: Mapping[str, ModelPrice]

    def price_for(self, model_id: str) -> ModelPrice | None:
        return self.prices.get(model_id)


def _sourced_entry(model_id: str, entry: object, version: int) -> tuple[dict[str, object], tuple[float, float] | None]:
    """Validate one schema-2 entry; returns the canonical entry and its rates (None when unpriced)."""
    if (
        not model_id.strip()
        or not isinstance(entry, dict)
        or set(entry) != (_SOURCED_KEYS | ({"note"} if version >= PRICE_TABLE_SCHEMA_VERSION_NOTED else set()))
    ):
        raise PriceTableError("every model needs providers, source_url, retrieved_on and both rates")
    providers = entry["providers"]
    if not isinstance(providers, list) or not providers or not all(isinstance(p, str) and p.strip() for p in providers):
        raise PriceTableError("providers must be a non-empty list of names")
    source, retrieved = entry["source_url"], entry["retrieved_on"]
    inp, out = entry["input_per_1k"], entry["output_per_1k"]
    canonical: dict[str, object] = dict(entry)
    if version >= PRICE_TABLE_SCHEMA_VERSION_NOTED:
        note = entry["note"]
        unpriced = entry["input_per_1k"] is None and entry["output_per_1k"] is None
        if (note is not None and not isinstance(note, str)) or (
            unpriced and not (isinstance(note, str) and note.strip())
        ):
            raise PriceTableError("an unpriced model needs a note stating why; a note is text")
    if inp is None and out is None:
        if source is not None or retrieved is not None:
            raise PriceTableError("an unpriced model carries no source and no retrieval date")
        return canonical, None
    if inp is None or out is None:
        raise PriceTableError("both rates must be given or both null")
    if not isinstance(source, str) or not source.startswith("https://") or len(source) <= len("https://"):
        raise PriceTableError("a priced model needs an https source_url")
    try:
        if not isinstance(retrieved, str):
            raise ValueError
        date.fromisoformat(retrieved)
    except ValueError as exc:
        raise PriceTableError("a priced model needs an ISO retrieved_on date") from exc
    canonical["input_per_1k"], canonical["output_per_1k"] = _rate(inp), _rate(out)
    return canonical, (float(canonical["input_per_1k"]), float(canonical["output_per_1k"]))  # type: ignore[arg-type]


def load_price_table(path: Path, *, expected_digest: str | None = None) -> FilePriceSource:
    """Load and verify a price table; raises ``PriceTableError`` on any defect."""
    try:
        document = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise PriceTableError("price table is unreadable") from exc
    if not isinstance(document, dict) or set(document) != {"schema_version", "price_ref", "models", "digest"}:
        raise PriceTableError("price table must hold exactly schema_version, price_ref, models and digest")
    version = document["schema_version"]
    if version not in (
        PRICE_TABLE_SCHEMA_VERSION,
        PRICE_TABLE_SCHEMA_VERSION_SOURCED,
        PRICE_TABLE_SCHEMA_VERSION_NOTED,
    ) or isinstance(version, bool):
        raise PriceTableError("unsupported price table schema_version")
    price_ref = document["price_ref"]
    models = document["models"]
    if not isinstance(price_ref, str) or not price_ref.strip():
        raise PriceTableError("price_ref is required")
    if not isinstance(models, dict):
        raise PriceTableError("models must be an object")
    content: dict[str, dict[str, object]] = {}
    rates: dict[str, tuple[float, float]] = {}
    for model_id, entry in models.items():
        if version >= PRICE_TABLE_SCHEMA_VERSION_SOURCED:
            canonical, priced = _sourced_entry(model_id, entry, version)
        else:
            if not model_id.strip() or not isinstance(entry, dict) or set(entry) != {"input_per_1k", "output_per_1k"}:
                raise PriceTableError("every model needs input_per_1k and output_per_1k")
            canonical = {"input_per_1k": _rate(entry["input_per_1k"]), "output_per_1k": _rate(entry["output_per_1k"])}
            priced = (float(canonical["input_per_1k"]), float(canonical["output_per_1k"]))  # type: ignore[arg-type]
        content[model_id] = canonical
        if priced is not None:
            rates[model_id] = priced
    digest = price_table_digest(price_ref, content, version)
    if document["digest"] != digest:
        raise PriceTableError("price table digest does not match its content")
    if expected_digest is not None and expected_digest != digest:
        raise PriceTableError("price table digest does not match the pinned digest")
    return FilePriceSource(
        price_ref=price_ref,
        digest=digest,
        prices={m: ModelPrice(price_ref, i, o) for m, (i, o) in rates.items()},
    )
