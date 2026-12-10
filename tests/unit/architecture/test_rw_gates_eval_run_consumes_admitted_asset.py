# © Artur Czarnecki. All rights reserved.

"""NT-RW-GATES-D5-R002 — a runtime evaluation run consumes the golden dataset only through admission."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from intergrax.contracts.evaluation_contracts import EvalRevisionRef, EvalScenario, EvalSubjectOutput
from intergrax.eval.evaluators import EvaluatorRegistry, register_existing_evaluators
from intergrax.eval.typed_run import EvalRunProvenance
from intergrax.runtime.architecture.evaluation_assets import GoldenDatasetAsset
from intergrax.runtime.architecture.golden_dataset_admission import (
    GoldenDatasetAdmissionError,
    RootConfinedGoldenDatasetFileReader,
    execute_eval_run_on_admitted_dataset,
)

pytestmark = [pytest.mark.unit, pytest.mark.gate]


def _content() -> bytes:
    payload = {
        "dataset_id": "golden.x",
        "version": "1.0.0",
        "scenarios": [{"scenario_id": "scn.a"}, {"scenario_id": "scn.b"}],
    }
    return json.dumps(payload).encode("utf-8")


def _asset(content: bytes) -> GoldenDatasetAsset:
    return GoldenDatasetAsset(
        dataset_id="golden.x",
        version="1.0.0",
        storage_ref="set.json",
        scenario_ids=["scn.a", "scn.b"],
    ).bind_content(content)


def _provenance() -> EvalRunProvenance:
    return EvalRunProvenance(
        tenant_id="tenant-a",
        agent=EvalRevisionRef(ref_id="agent:x", revision="a-1"),
        model=EvalRevisionRef(ref_id="model:fake", revision="m-1"),
        prompt=EvalRevisionRef(ref_id="prompt:x", revision="p-1"),
        profile=EvalRevisionRef(ref_id="profile:default", revision="pr-1"),
        code_sha="0" * 40,
        seed=7,
    )


def test_run_over_admitted_asset_executes_every_scenario(tmp_path: Path) -> None:
    content = _content()
    (tmp_path / "set.json").write_bytes(content)
    seen: list[str] = []

    def executor(scenario: EvalScenario, seed: int) -> EvalSubjectOutput:
        seen.append(scenario.scenario_id)
        return EvalSubjectOutput(output_text="ok")

    run = execute_eval_run_on_admitted_dataset(
        _asset(content),
        RootConfinedGoldenDatasetFileReader(tmp_path),
        executor=executor,
        registry=register_existing_evaluators(EvaluatorRegistry()),
        provenance=_provenance(),
    )

    assert seen == ["scn.a", "scn.b"]
    assert run.dataset_id == "golden.x"


def test_run_over_tampered_content_is_refused_before_any_scenario_runs(tmp_path: Path) -> None:
    content = _content()
    asset = _asset(content)
    (tmp_path / "set.json").write_bytes(content.replace(b"scn.b", b"scn.c"))
    calls: list[str] = []

    def executor(scenario: EvalScenario, seed: int) -> EvalSubjectOutput:
        calls.append(scenario.scenario_id)
        return EvalSubjectOutput(output_text="ok")

    with pytest.raises(ValueError, match="digest mismatch"):
        execute_eval_run_on_admitted_dataset(
            asset,
            RootConfinedGoldenDatasetFileReader(tmp_path),
            executor=executor,
            registry=register_existing_evaluators(EvaluatorRegistry()),
            provenance=_provenance(),
        )
    assert calls == []


def test_run_over_unreadable_reference_is_refused(tmp_path: Path) -> None:
    content = _content()
    with pytest.raises(GoldenDatasetAdmissionError):
        execute_eval_run_on_admitted_dataset(
            _asset(content),
            RootConfinedGoldenDatasetFileReader(tmp_path),
            executor=lambda scenario, seed: EvalSubjectOutput(output_text="ok"),
            registry=register_existing_evaluators(EvaluatorRegistry()),
            provenance=_provenance(),
        )
