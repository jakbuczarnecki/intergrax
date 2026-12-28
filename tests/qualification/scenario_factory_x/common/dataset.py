# © Artur Czarnecki. All rights reserved.

"""Frozen reference cases and datasets with one canonical digest over inputs and expectations."""

from __future__ import annotations

import copy
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

from agents.scenario_factory.canonical import canonical_digest
from intergrax.contracts.validation import compute_sha256_content_digest


def bytes_digest(content: bytes) -> str:
    """``sha256:<hex>`` of raw bytes, the platform digest form."""
    return compute_sha256_content_digest(content)


@dataclass(frozen=True)
class ReferenceCase:
    """One case. ``inputs`` is what the product may see; ``expected`` stays with the harness."""

    case_id: str
    oracle_ids: tuple[str, ...]
    inputs: Mapping[str, bytes]
    expected: Mapping[str, Any]
    negative: bool

    def __post_init__(self) -> None:
        if not self.case_id or not self.oracle_ids or not self.inputs or not self.expected:
            raise ValueError("a case needs an id, an oracle, inputs and an expected outcome")
        object.__setattr__(self, "oracle_ids", tuple(self.oracle_ids))
        object.__setattr__(self, "inputs", MappingProxyType(dict(self.inputs)))
        object.__setattr__(self, "expected", MappingProxyType(copy.deepcopy(dict(self.expected))))

    def input_digests(self) -> tuple[str, ...]:
        return tuple(sorted(bytes_digest(content) for content in self.inputs.values()))


@dataclass(frozen=True)
class ReferenceDataset:
    dataset_id: str
    version: str
    cases: tuple[ReferenceCase, ...]
    #: Canonical digest of every input and expected value, fixed at construction.
    digest: str = field(init=False)

    def __post_init__(self) -> None:
        if not self.dataset_id or not self.version or not self.cases:
            raise ValueError("a dataset needs an id, a version and cases")
        object.__setattr__(self, "cases", tuple(self.cases))
        if len({case.case_id for case in self.cases}) != len(self.cases):
            raise ValueError("case ids must be unique")
        content = {
            "dataset_id": self.dataset_id,
            "version": self.version,
            "cases": [
                {
                    "case_id": case.case_id,
                    "oracle_ids": list(case.oracle_ids),
                    "negative": case.negative,
                    "inputs": {name: bytes_digest(value) for name, value in case.inputs.items()},
                    "expected": dict(case.expected),
                }
                for case in sorted(self.cases, key=lambda item: item.case_id)
            ],
        }
        object.__setattr__(self, "digest", canonical_digest(content))

    def case(self, case_id: str) -> ReferenceCase:
        for case in self.cases:
            if case.case_id == case_id:
                return case
        raise KeyError(case_id)
