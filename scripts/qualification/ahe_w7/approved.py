# © Artur Czarnecki. All rights reserved.

"""The approved values of the AHE-W7-01 protocol document, in one machine-readable file.

The document states them for a reader; ``approved_values.json`` states them for the preflight of a
measured run, which refuses a protocol file that differs.
"""

from __future__ import annotations

import json
from pathlib import Path

from scripts.qualification.ahe_w7.protocol import Protocol

APPROVED_VALUES_PATH = Path(__file__).with_name("approved_values.json")


def approved_value_problems(protocol: Protocol, *, order_seed: int) -> tuple[str, ...]:
    """Every value of the protocol (and the run order seed) that differs from the approved one."""
    approved = json.loads(APPROVED_VALUES_PATH.read_text(encoding="utf-8"))
    stated = protocol.model_dump(mode="json")
    differing: list[str] = []
    for section in ("sample", "thresholds", "caps", "model"):
        values = stated[section] or {}
        differing += [f"{section}.{name}" for name, value in approved[section].items() if values.get(name) != value]
    if order_seed != approved["order_seed"]:
        differing.append("order_seed")
    pins = {pin.partition.value: pin.content_digest for pin in protocol.datasets}
    differing += [f"datasets.{name}" for name, digest in approved["datasets"].items() if pins.get(name) != digest]
    return tuple(f"differs from the approved values: {name}" for name in differing)
