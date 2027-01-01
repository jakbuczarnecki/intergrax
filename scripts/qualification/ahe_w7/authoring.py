# © Artur Czarnecki. All rights reserved.

"""Validation of authored W7 partitions; the digests it prints are what the protocol pins.

One ``EvalDataset`` JSON file per partition (``acquisition.json``, ``search.json``, ``holdout.json``);
``docs/project/maintainers/qualification/ahe_w7/dataset_template.json`` shows the shape.
"""

from __future__ import annotations

from collections.abc import Mapping

from intergrax.contracts.evaluation_contracts import EvalDataset
from pydantic import BaseModel, ConfigDict
from scripts.qualification.ahe_w7.protocol import (
    APPROVED_SAMPLE,
    DatasetPin,
    Partition,
    Protocol,
    check_datasets,
    pin_dataset,
)


class AuthoringReport(BaseModel):
    """Pins and problems; it never carries task content."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    pins: tuple[DatasetPin, ...]
    problems: tuple[str, ...]


def validate_datasets(
    datasets: Mapping[Partition, EvalDataset],
    protocol: Protocol | None,
) -> AuthoringReport:
    """Class tags, safety tags, disjointness and counts; pins are compared only if ``protocol`` has them."""
    pins = tuple(pin_dataset(partition, datasets[partition]) for partition in Partition if partition in datasets)
    if protocol is None or not protocol.datasets:
        sample = APPROVED_SAMPLE if protocol is None else protocol.sample
        protocol = Protocol(protocol_id="ahe-w7-authoring", tenant_id="authoring", sample=sample, datasets=pins)
    return AuthoringReport(pins=pins, problems=check_datasets(protocol, datasets))
