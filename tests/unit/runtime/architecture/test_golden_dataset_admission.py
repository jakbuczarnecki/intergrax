# © Artur Czarnecki. All rights reserved.

"""Golden dataset content admission (PDC-D5-R002): every mismatch is rejected."""

from __future__ import annotations

import importlib.util
import json
import shutil
from pathlib import Path
from types import ModuleType

import pytest
from intergrax.runtime.architecture.evaluation_assets import GoldenDatasetAsset
from intergrax.runtime.architecture.golden_dataset_admission import (
    GoldenDatasetAdmissionError,
    RootConfinedGoldenDatasetFileReader,
    load_golden_dataset,
)

pytestmark = [pytest.mark.unit, pytest.mark.gate]

_REPO = Path(__file__).resolve().parents[4]
_REPORT_SCRIPT = _REPO / "scripts" / "release" / "phase_v_governance_report.py"
_FIXTURE = _REPO / "scripts" / "release" / "golden" / "core_v1.json"


def _payload(**overrides: object) -> bytes:
    payload: dict[str, object] = {
        "dataset_id": "golden.x",
        "version": "1.0.0",
        "scenarios": [{"scenario_id": "scn.a"}, {"scenario_id": "scn.b"}],
    }
    payload.update(overrides)
    return json.dumps(payload).encode("utf-8")


def _asset(content: bytes, storage_ref: str = "set.json") -> GoldenDatasetAsset:
    return GoldenDatasetAsset(
        dataset_id="golden.x",
        version="1.0.0",
        storage_ref=storage_ref,
        scenario_ids=["scn.b", "scn.a"],
    ).bind_content(content)


def _reader(root: Path, content: bytes) -> RootConfinedGoldenDatasetFileReader:
    (root / "set.json").write_bytes(content)
    return RootConfinedGoldenDatasetFileReader(root)


def test_matching_content_is_admitted(tmp_path: Path) -> None:
    content = _payload()

    dataset = load_golden_dataset(_asset(content), _reader(tmp_path, content))

    assert [scenario.scenario_id for scenario in dataset.scenarios] == ["scn.a", "scn.b"]


def test_tampered_byte_is_rejected(tmp_path: Path) -> None:
    content = _payload()

    with pytest.raises(ValueError, match="content digest mismatch"):
        load_golden_dataset(_asset(content), _reader(tmp_path, content + b" "))


def test_unbound_digest_is_rejected(tmp_path: Path) -> None:
    content = _payload()
    asset = _asset(content).model_copy(update={"content_digest": None})

    with pytest.raises(ValueError, match="no bound content digest"):
        load_golden_dataset(asset, _reader(tmp_path, content))


@pytest.mark.parametrize("absolute", [False, True])
def test_path_escape_is_rejected(tmp_path: Path, absolute: bool) -> None:
    content = _payload()
    root = tmp_path / "root"
    root.mkdir()
    outside = tmp_path / "outside.json"
    outside.write_bytes(content)
    storage_ref = str(outside) if absolute else "../outside.json"

    with pytest.raises(GoldenDatasetAdmissionError, match="escapes the dataset root"):
        load_golden_dataset(_asset(content, storage_ref), RootConfinedGoldenDatasetFileReader(root))


def test_missing_file_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(GoldenDatasetAdmissionError, match="cannot be read"):
        load_golden_dataset(_asset(_payload()), RootConfinedGoldenDatasetFileReader(tmp_path))


@pytest.mark.parametrize(
    ("content", "message"),
    [
        (_payload(dataset_id="golden.other"), "declares dataset_id"),
        (_payload(version="2.0.0"), "declares version"),
        (_payload(scenarios=[{"scenario_id": "scn.a"}]), "differ from the asset scenario_ids"),
        (_payload(version=1), "not a valid dataset"),
        (_payload(unknown=True), "not a valid dataset"),
        (_payload(scenarios=[]), "not a valid dataset"),
        (_payload()[:-1] + b',"version":"1.0.0"}', "repeats a JSON key"),
        (b"not json", "not a valid dataset"),
    ],
)
def test_digest_bound_but_wrong_content_is_rejected(tmp_path: Path, content: bytes, message: str) -> None:
    with pytest.raises(GoldenDatasetAdmissionError, match=message):
        load_golden_dataset(_asset(content), _reader(tmp_path, content))


def _report_script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("phase_v_governance_report_under_test", _REPORT_SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_report_admits_the_pinned_fixture() -> None:
    report = _report_script()

    report._admit_evaluation_assets(report._build_evaluation_assets())


def test_report_fails_on_a_tampered_fixture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    report = _report_script()
    shutil.copyfile(_FIXTURE, tmp_path / _FIXTURE.name)
    (tmp_path / _FIXTURE.name).write_bytes(_FIXTURE.read_bytes().replace(b"0.2", b"0.9"))
    monkeypatch.setattr(report, "GOLDEN_DATASET_ROOT", tmp_path)

    with pytest.raises(ValueError, match="content digest mismatch"):
        report.main()
