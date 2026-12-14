# © Artur Czarnecki. All rights reserved.

"""Versioned, file-backed price source owned by Execution (AHS-XP-02).

A price table is one JSON file: a ``price_ref`` version id, per-model rates per 1000 tokens and a
sha256 digest over the canonical content. The owner loads and verifies it; a table whose digest
does not match, whose schema is invalid or whose digest differs from an optional pin is refused.
A model that is not in the table is unpriced: its cost stays not measurable and admission blocks.

Schemas:

- 1: numeric rates per model id only (the test-fixture format); a price applies to the model id on any
  provider.
- 2 and 3: per model id its ``providers`` list, ``source_url``, ``retrieved_on`` and rates; schema 3
  adds ``note`` (required for an unpriced entry, stating why). Each listed provider is a priced route.
- 4 (the product format): one entry per route, keyed ``<provider>:<model_id>``, with ``provider``,
  ``model_id``, ``source_url``, ``retrieved_on``, ``input_per_1k``, ``output_per_1k`` and ``note``.

In schemas 2 to 4 a price is looked up by (provider, model id): a route never inherits the price of
another provider's route, and a usage whose provider is unknown is unpriced. A model whose rates are
``null`` is unpriced and carries no source and no date. This module ships no vendor prices; a rate
enters the product table only with the vendor's official source URL and the date it was retrieved.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

from intergrax.runtime.execution.budget.aggregate_accounting import ModelPrice

PRICE_TABLE_SCHEMA_VERSION = 1
PRICE_TABLE_SCHEMA_VERSION_SOURCED = 2
PRICE_TABLE_SCHEMA_VERSION_NOTED = 3
PRICE_TABLE_SCHEMA_VERSION_ROUTED = 4
_SOURCED_KEYS = {"providers", "source_url", "retrieved_on", "input_per_1k", "output_per_1k"}
_ROUTED_KEYS = {"provider", "model_id", "source_url", "retrieved_on", "input_per_1k", "output_per_1k", "note"}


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
    """``PriceSource`` over a verified price table; immutable after loading.

    ``prices`` is keyed by model id (schema 1). ``routes`` is keyed by (provider, model id)
    (schemas 2 to 4); when present it alone decides, so a route cannot inherit another provider's price.
    """

    price_ref: str
    digest: str
    prices: Mapping[str, ModelPrice]
    routes: Mapping[tuple[str, str], ModelPrice] | None = field(default=None)

    def price_for(self, model_id: str, provider: str = "") -> ModelPrice | None:
        if self.routes is not None:
            return self.routes.get((provider, model_id)) if provider else None
        return self.prices.get(model_id)


def _check_note(entry: Mapping[str, object], unpriced: bool) -> None:
    note = entry["note"]
    if (note is not None and not isinstance(note, str)) or (unpriced and not (isinstance(note, str) and note.strip())):
        raise PriceTableError("an unpriced model needs a note stating why; a note is text")


def _sourced_entry(key: str, entry: object, version: int) -> tuple[dict[str, object], tuple[float, float] | None]:
    """Validate one sourced entry; returns the canonical entry and its rates (None when unpriced)."""
    routed = version >= PRICE_TABLE_SCHEMA_VERSION_ROUTED
    expected = (
        _ROUTED_KEYS if routed else _SOURCED_KEYS | ({"note"} if version >= PRICE_TABLE_SCHEMA_VERSION_NOTED else set())
    )
    if not key.strip() or not isinstance(entry, dict) or set(entry) != expected:
        raise PriceTableError("every model needs its provider routes, source, date, rates and note")
    if routed:
        provider, model_id = entry["provider"], entry["model_id"]
        if (
            not isinstance(provider, str)
            or not provider.strip()
            or ":" in provider
            or not isinstance(model_id, str)
            or not model_id.strip()
            or key != f"{provider}:{model_id}"
        ):
            raise PriceTableError("the entry key must be <provider>:<model_id> of its own provider and model_id")
    else:
        providers = entry["providers"]
        if (
            not isinstance(providers, list)
            or not providers
            or not all(isinstance(p, str) and p.strip() for p in providers)
        ):
            raise PriceTableError("providers must be a non-empty list of names")
    source, retrieved = entry["source_url"], entry["retrieved_on"]
    inp, out = entry["input_per_1k"], entry["output_per_1k"]
    unpriced = inp is None and out is None
    if "note" in entry:
        _check_note(entry, unpriced)
    canonical: dict[str, object] = dict(entry)
    if unpriced:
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
    input_rate, output_rate = _rate(inp), _rate(out)
    canonical["input_per_1k"], canonical["output_per_1k"] = input_rate, output_rate
    return canonical, (input_rate, output_rate)


def load_price_table(path: Path, *, expected_digest: str | None = None) -> FilePriceSource:
    """Load and verify a price table; raises ``PriceTableError`` on any defect."""
    try:
        document = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise PriceTableError("price table is unreadable") from exc
    if not isinstance(document, dict) or set(document) != {"schema_version", "price_ref", "models", "digest"}:
        raise PriceTableError("price table must hold exactly schema_version, price_ref, models and digest")
    version = document["schema_version"]
    if isinstance(version, bool) or version not in (
        PRICE_TABLE_SCHEMA_VERSION,
        PRICE_TABLE_SCHEMA_VERSION_SOURCED,
        PRICE_TABLE_SCHEMA_VERSION_NOTED,
        PRICE_TABLE_SCHEMA_VERSION_ROUTED,
    ):
        raise PriceTableError("unsupported price table schema_version")
    price_ref = document["price_ref"]
    models = document["models"]
    if not isinstance(price_ref, str) or not price_ref.strip():
        raise PriceTableError("price_ref is required")
    if not isinstance(models, dict):
        raise PriceTableError("models must be an object")
    content: dict[str, dict[str, object]] = {}
    rates: dict[str, tuple[float, float]] = {}
    routes: dict[tuple[str, str], tuple[float, float]] = {}
    for model_id, entry in models.items():
        if version >= PRICE_TABLE_SCHEMA_VERSION_SOURCED:
            canonical, priced = _sourced_entry(model_id, entry, version)
            if priced is not None:
                if version >= PRICE_TABLE_SCHEMA_VERSION_ROUTED:
                    routes[(str(canonical["provider"]), str(canonical["model_id"]))] = priced
                else:
                    providers = canonical["providers"]
                    if not isinstance(providers, list):
                        raise PriceTableError("providers must be a non-empty list of names")
                    for provider in providers:
                        routes[(str(provider), model_id)] = priced
        else:
            if not model_id.strip() or not isinstance(entry, dict) or set(entry) != {"input_per_1k", "output_per_1k"}:
                raise PriceTableError("every model needs input_per_1k and output_per_1k")
            input_rate, output_rate = _rate(entry["input_per_1k"]), _rate(entry["output_per_1k"])
            canonical = {"input_per_1k": input_rate, "output_per_1k": output_rate}
            rates[model_id] = (input_rate, output_rate)
        content[model_id] = canonical
    digest = price_table_digest(price_ref, content, version)
    if document["digest"] != digest:
        raise PriceTableError("price table digest does not match its content")
    if expected_digest is not None and expected_digest != digest:
        raise PriceTableError("price table digest does not match the pinned digest")
    return FilePriceSource(
        price_ref=price_ref,
        digest=digest,
        prices={m: ModelPrice(price_ref, i, o) for m, (i, o) in rates.items()},
        routes=(
            None
            if version < PRICE_TABLE_SCHEMA_VERSION_SOURCED
            else {r: ModelPrice(price_ref, i, o) for r, (i, o) in routes.items()}
        ),
    )
