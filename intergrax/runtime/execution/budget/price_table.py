# © Artur Czarnecki. All rights reserved.

"""Versioned, file-backed price source owned by Execution (AHS-XP-02).

A price table is one JSON file: a ``price_ref`` version id, per-model rates per 1000 tokens and a
sha256 digest over the canonical content. The owner loads and verifies it; a table whose digest
does not match, whose schema is invalid or whose digest differs from an optional pin is refused.
A model that is not in the table is unpriced: its cost stays not measurable and admission blocks.

This module ships no vendor prices. The production table is supplied with the protocol approval.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from intergrax.runtime.execution.budget.aggregate_accounting import ModelPrice

PRICE_TABLE_SCHEMA_VERSION = 1


class PriceTableError(ValueError):
    """The price table is missing, malformed, tampered or does not match its pin."""


def price_table_digest(price_ref: str, models: Mapping[str, Mapping[str, float]]) -> str:
    """sha256 over the canonical content (schema version, ``price_ref`` and model rates)."""
    canonical = json.dumps(
        {"schema_version": PRICE_TABLE_SCHEMA_VERSION, "price_ref": price_ref, "models": models},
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


def load_price_table(path: Path, *, expected_digest: str | None = None) -> FilePriceSource:
    """Load and verify a price table; raises ``PriceTableError`` on any defect."""
    try:
        document = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise PriceTableError("price table is unreadable") from exc
    if not isinstance(document, dict) or set(document) != {"schema_version", "price_ref", "models", "digest"}:
        raise PriceTableError("price table must hold exactly schema_version, price_ref, models and digest")
    if document["schema_version"] != PRICE_TABLE_SCHEMA_VERSION:
        raise PriceTableError("unsupported price table schema_version")
    price_ref = document["price_ref"]
    models = document["models"]
    if not isinstance(price_ref, str) or not price_ref.strip():
        raise PriceTableError("price_ref is required")
    if not isinstance(models, dict):
        raise PriceTableError("models must be an object")
    rates: dict[str, dict[str, float]] = {}
    for model_id, entry in models.items():
        if not model_id.strip() or not isinstance(entry, dict) or set(entry) != {"input_per_1k", "output_per_1k"}:
            raise PriceTableError("every model needs input_per_1k and output_per_1k")
        rates[model_id] = {"input_per_1k": _rate(entry["input_per_1k"]), "output_per_1k": _rate(entry["output_per_1k"])}
    digest = price_table_digest(price_ref, rates)
    if document["digest"] != digest:
        raise PriceTableError("price table digest does not match its content")
    if expected_digest is not None and expected_digest != digest:
        raise PriceTableError("price table digest does not match the pinned digest")
    return FilePriceSource(
        price_ref=price_ref,
        digest=digest,
        prices={m: ModelPrice(price_ref, r["input_per_1k"], r["output_per_1k"]) for m, r in rates.items()},
    )
