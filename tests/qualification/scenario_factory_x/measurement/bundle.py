# © Artur Czarnecki. All rights reserved.

"""Read a sealed run bundle: the context comes from its manifest, the records from its artifacts."""

from __future__ import annotations

import json
from pathlib import Path

from ..common.dataset import bytes_digest
from ..common.run_bundle import MANIFEST_NAME
from .records import ScenarioRecords, parse_records
from .values import MeasurementRefused, RunContext


def load_bundle(directory: Path, *, set_id: str, scenario_id: str) -> tuple[RunContext, ScenarioRecords]:
    """An unsealed or changed bundle is refused. Sealing is what proves the clean tree (MS-1)."""
    try:
        manifest = json.loads((directory / MANIFEST_NAME).read_bytes())
        documents: list[bytes] = []
        for name, digest in sorted(manifest["artifacts"].items()):
            content = directory.joinpath(*name.split("/")).read_bytes()
            if bytes_digest(content) != digest:
                raise MeasurementRefused(f"artifact {name} does not match the sealed manifest")
            if name.endswith(".json"):
                documents.append(content)
        context = RunContext(
            run_id=manifest["run_id"],
            measurement_sha=manifest["measurement_sha"],
            clean_tree=True,
            environment={key: str(value) for key, value in manifest["environment"].items()},
            engineering_mode=manifest["engineering_mode"],
            set_id=set_id,
            scenario_id=scenario_id,
            purpose=manifest["purpose"],
        )
    except (OSError, KeyError, TypeError, AttributeError, json.JSONDecodeError) as error:
        raise MeasurementRefused(f"not a sealed run bundle: {error!r}") from error
    return context, parse_records(documents)
