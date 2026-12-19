# © Artur Czarnecki. All rights reserved.

"""Golden dataset admission: the bytes behind ``storage_ref`` must match the asset (PDC-D5-R002)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

from intergrax.contracts.evaluation_contracts import EvalContractError, EvalDataset, EvalRun
from intergrax.runtime.architecture.evaluation_assets import GoldenDatasetAsset

if TYPE_CHECKING:
    from intergrax.eval.evaluators import EvaluatorRegistry
    from intergrax.eval.typed_run import EvalExecutor, EvalRunProvenance


class GoldenDatasetAdmissionError(ValueError):
    """The dataset content cannot be admitted for its asset."""


class GoldenDatasetContentReader(Protocol):
    def read(self, storage_ref: str) -> bytes:
        """Return the raw content bytes behind ``storage_ref``."""
        ...


class RootConfinedGoldenDatasetFileReader:
    """Read dataset files below one root directory; a reference leaving the root is rejected."""

    def __init__(self, root: Path) -> None:
        self._root = root.resolve()

    def read(self, storage_ref: str) -> bytes:
        path = (self._root / storage_ref).resolve()
        if not path.is_relative_to(self._root):
            raise GoldenDatasetAdmissionError(f"storage_ref {storage_ref!r} escapes the dataset root")
        try:
            return path.read_bytes()
        except OSError as exc:
            raise GoldenDatasetAdmissionError(f"storage_ref {storage_ref!r} cannot be read") from exc


def _reject_duplicate_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    keys = [key for key, _ in pairs]
    if len(set(keys)) != len(keys):
        raise GoldenDatasetAdmissionError("dataset content repeats a JSON key")
    return dict(pairs)


def load_golden_dataset(asset: GoldenDatasetAsset, reader: GoldenDatasetContentReader) -> EvalDataset:
    """Return the dataset of ``asset``; raise on any digest, format or identity mismatch."""
    content = reader.read(asset.storage_ref)
    asset.verify_content(content)
    label = f"Dataset {asset.dataset_id}@{asset.version}"
    try:
        json.loads(content, object_pairs_hook=_reject_duplicate_keys)
        dataset = EvalDataset.model_validate_json(content, strict=True)
    except (ValueError, EvalContractError) as exc:
        raise GoldenDatasetAdmissionError(f"{label} content is not a valid dataset: {exc}") from exc
    if dataset.dataset_id != asset.dataset_id:
        raise GoldenDatasetAdmissionError(f"{label} content declares dataset_id {dataset.dataset_id!r}")
    if dataset.version != asset.version:
        raise GoldenDatasetAdmissionError(f"{label} content declares version {dataset.version!r}")
    content_ids = sorted(scenario.scenario_id for scenario in dataset.scenarios)
    if content_ids != sorted(asset.scenario_ids):
        raise GoldenDatasetAdmissionError(f"{label} content scenarios {content_ids} differ from the asset scenario_ids")
    return dataset


def execute_eval_run_on_admitted_dataset(
    asset: GoldenDatasetAsset,
    reader: GoldenDatasetContentReader,
    *,
    executor: EvalExecutor,
    registry: EvaluatorRegistry,
    provenance: EvalRunProvenance,
) -> EvalRun:
    """Run an evaluation over ``asset``; the dataset is admitted first, so tampered content never runs."""
    # Imported here: ``intergrax.eval`` imports runtime modules, and this module is imported by them.
    from intergrax.eval.typed_run import execute_eval_run

    dataset = load_golden_dataset(asset, reader)
    return execute_eval_run(dataset=dataset, executor=executor, registry=registry, provenance=provenance)
