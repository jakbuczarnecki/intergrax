"""EC-16: every campaign surface is classified and no classification outlives its inputs."""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest
from intergrax.core.qualification import campaign_c_requalification as campaign

pytestmark = pytest.mark.unit

_ROOT = Path(__file__).resolve().parents[4]
_RECORD = _ROOT / (
    "docs/project/maintainers/qualification/enterprise_quality_oversight/eqo_closure/runs/"
    "ec_acceleration_03_4dc76c0e/CAMPAIGN_C_18_LAYERS.jsonl"
)
_WITNESS = "tests/unit/x/test_x.py"
_LAYER = campaign.CampaignLayer(
    layer_id="CTRL-X",
    impact=campaign.LayerImpact.TARGETED_REPLAY,
    owner_gate="PT-Q12",
    blocker="PT-Q12: formal gate",
    recorded_revision="a" * 40,
    witnesses=(_WITNESS,),
)


def _rows() -> list[dict[str, object]]:
    return [json.loads(line) for line in _RECORD.read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def _parse(rows: list[dict[str, object]]) -> tuple[campaign.CampaignLayer, ...]:
    return campaign.parse_campaign_layers("\n".join(json.dumps(row) for row in rows))


def _judge(layer: campaign.CampaignLayer = _LAYER, **kwargs: object) -> campaign.LayerDisposition:
    arguments: dict[str, object] = {"target_revision": "b" * 40, "changed": frozenset(), "replay": None}
    arguments.update(kwargs)
    return campaign.judge_layer(layer, **arguments).disposition  # type: ignore[arg-type]


def test_committed_record_classifies_all_18_surfaces_with_existing_witnesses() -> None:
    layers = _parse(_rows())
    assert len(layers) == len(campaign.CAMPAIGN_C_LAYER_IDS) == 18
    assert all((_ROOT / witness).is_file() for layer in layers for witness in layer.witnesses)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("drift_class", "UNKNOWN"),
        ("af_close_node", ""),
        ("exact_formal_blocker", None),
        ("required_targeted_witness", ["--co"]),
        ("required_targeted_witness", ["tests/../x.py"]),
        ("layer_id", "OTHER-X"),
    ],
)
def test_record_with_an_unsupported_row_is_rejected(key: str, value: object) -> None:
    rows = _rows()
    rows[0][key] = value
    with pytest.raises(campaign.CampaignRecordError):
        _parse(rows)


def test_missing_and_duplicated_surfaces_are_rejected() -> None:
    rows = _rows()
    with pytest.raises(campaign.CampaignRecordError):
        _parse(rows[1:])
    with pytest.raises(campaign.CampaignRecordError):
        _parse([*rows, rows[0]])


def test_targeted_replay_without_a_witness_is_rejected() -> None:
    rows = _rows()
    row = next(item for item in rows if item["drift_class"] == "TARGETED_REPLAY")
    row["required_targeted_witness"] = []
    with pytest.raises(campaign.CampaignRecordError):
        _parse(rows)


def test_changed_product_input_invalidates() -> None:
    assert _judge(changed=frozenset({"intergrax/x.py"})) is campaign.LayerDisposition.INVALIDATED


@pytest.mark.parametrize("changed", [None, frozenset(), frozenset({"docs/x.md"})])
def test_doubt_requires_revalidation(changed: frozenset[str] | None) -> None:
    assert _judge(changed=changed) is campaign.LayerDisposition.REVALIDATION_REQUIRED


def test_only_a_replay_of_the_same_revision_and_witnesses_counts() -> None:
    replay = campaign.ReplayResult("b" * 40, (_WITNESS,), 1, "1 failed")
    assert _judge(replay=replay) is campaign.LayerDisposition.REEXECUTED
    for other in (
        campaign.ReplayResult("c" * 40, (_WITNESS,), 0, "ok"),
        campaign.ReplayResult("b" * 40, ("tests/unit/x/test_y.py",), 0, "ok"),
        campaign.ReplayResult("b" * 40, (_WITNESS,), None, "TIMEOUT"),
    ):
        assert _judge(replay=other) is campaign.LayerDisposition.REVALIDATION_REQUIRED


def test_replay_never_settles_a_full_requalification() -> None:
    layer = next(item for item in _parse(_rows()) if item.impact is campaign.LayerImpact.FULL_REQUAL_REQUIRED)
    replay = campaign.ReplayResult("b" * 40, layer.witnesses, 0, "ok")
    disposition = _judge(layer, replay=replay, changed=frozenset({"intergrax/x.py"}))
    assert disposition is campaign.LayerDisposition.INVALIDATED


def test_absent_witness_is_not_a_replay(tmp_path: Path) -> None:
    replay = campaign.run_replay(tmp_path, _LAYER, "b" * 40, timeout=5)
    assert replay.exit_code is None


def test_replay_reports_the_pytest_exit_code(tmp_path: Path) -> None:
    witness = tmp_path / _WITNESS
    witness.parent.mkdir(parents=True)
    witness.write_text("def test_fails():\n    assert False\n", encoding="utf-8")
    assert campaign.run_replay(tmp_path, _LAYER, "b" * 40, timeout=120).exit_code == 1


def test_timeout_stops_the_whole_process_tree(tmp_path: Path) -> None:
    marker = tmp_path / "grandchild-survived"
    grandchild = f"import pathlib, time; time.sleep(20); pathlib.Path({str(marker)!r}).touch()"
    witness = tmp_path / _WITNESS
    witness.parent.mkdir(parents=True)
    body = [
        "import subprocess, sys, time",
        "def test_hangs():",
        f"    subprocess.Popen([sys.executable, '-c', {grandchild!r}])",
        "    time.sleep(120)",
    ]
    witness.write_text("\n".join(body), encoding="utf-8")
    replay = campaign.run_replay(tmp_path, _LAYER, "b" * 40, timeout=12)
    assert (replay.exit_code, replay.summary) == (None, "TIMEOUT")
    time.sleep(22)
    assert not marker.exists()


def test_uncomparable_revision_yields_no_change_set() -> None:
    assert campaign.changed_since(_ROOT, "0" * 40, "HEAD") is None


def test_rejected_record_exits_with_code_2(tmp_path: Path) -> None:
    record = tmp_path / "layers.jsonl"
    record.write_text("{}\n", encoding="utf-8")
    assert campaign.main(["--layers", str(record)]) == 2
