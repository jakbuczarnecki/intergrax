# © Artur Czarnecki. All rights reserved.

"""ECS-S3-01: STATE-X catalogue vs accepted verdict (row by row) and real restore evidence."""

from __future__ import annotations

import re
import shutil
from pathlib import Path

import pytest
from intergrax.runtime.replay.contracts.artifact_dto import ArtifactDTO
from intergrax.runtime.replay.contracts.run_record_dto import RunRecordDTO
from intergrax.runtime.replay.sqlite_replay_store import (
    ReplayRunNotFoundError,
    SQLiteReplayArtifactStore,
    SQLiteRunRecordStore,
)
from tests.qualification.state_x._state_x_final_support import PRIMARY_FRZ_CRITERION_EVIDENCE
from tests.qualification.state_x.inventory import CURRENT_STATE_X_FAMILY_IDS

pytestmark = [pytest.mark.qualification]

_ROOT = Path(__file__).resolve().parents[4]
_QUAL = _ROOT / "docs/project/maintainers/qualification"
_CHECKLIST = _QUAL / "PLATFORM_ENTERPRISE_FREEZE_ACCEPTANCE_CHECKLIST.md"
_FINAL = _QUAL / "STATE_X_FINAL_CURRENT_HEAD_CERTIFICATION.md"
_STATE_X_DIR = _ROOT / "tests/qualification/state_x"


def _verdict_rows(text: str) -> dict[str, str]:
    rows: dict[str, str] = {}
    for line in text.splitlines():
        cells = [c.strip() for c in line.split("|")]
        if len(cells) > 6 and cells[1].startswith(("FRZ-STA-", "FRZ-REC-")):
            rows[cells[1]] = cells[5]
    return rows


def comparison_rows(verdict: dict[str, str]) -> list[tuple[str, str | None, str | None, bool]]:
    catalogue = {r.criterion_id: r.status for r in PRIMARY_FRZ_CRITERION_EVIDENCE}
    return [
        (cid, catalogue.get(cid), verdict.get(cid), catalogue.get(cid) == verdict.get(cid))
        for cid in sorted(catalogue.keys() | verdict.keys())
    ]


def test_catalogue_equals_accepted_verdict_row_by_row() -> None:
    rows = comparison_rows(_verdict_rows(_CHECKLIST.read_text(encoding="utf-8")))
    assert len(rows) == 18
    assert [r for r in rows if not r[3]] == []


def test_a_seeded_disagreement_and_a_missing_row_are_reported() -> None:
    verdict = _verdict_rows(_CHECKLIST.read_text(encoding="utf-8"))
    verdict["FRZ-REC-03"] = "OPEN"
    del verdict["FRZ-STA-01"]
    assert {r[0] for r in comparison_rows(verdict) if not r[3]} == {"FRZ-REC-03", "FRZ-STA-01"}


def test_family_set_equals_accepted_verdict_range() -> None:
    assert "SX-F01..F20" in _FINAL.read_text(encoding="utf-8")
    expected = tuple(f"SX-F{n:02d}" for n in range(1, 21))
    assert tuple(sorted(CURRENT_STATE_X_FAMILY_IDS)) == expected


def test_final_certification_status_equals_catalogue_status() -> None:
    text = _FINAL.read_text(encoding="utf-8")
    assert re.search(r"FRZ-STA-01\.\.08\s*\|\s*\*\*PASS\*\*", text)
    assert re.search(r"FRZ-REC-01\.\.10\s*\|\s*\*\*PASS\*\*", text)
    assert {r.status for r in PRIMARY_FRZ_CRITERION_EVIDENCE} == {"PASS"}


def test_existing_restore_round_trip_test_is_collected() -> None:
    name = "test_r5_q10_task_checkpoint_sqlite_operator_restore_round_trip"
    assert f"def {name}(" in (_STATE_X_DIR / "_r5_backup_restore_qualification_tests.py").read_text(encoding="utf-8")
    aggregator = (_STATE_X_DIR / "test_state_x_r5_backup_restore.py").read_text(encoding="utf-8")
    assert "_r5_backup_restore_qualification_tests import *" in aggregator


def _record(run_id: str, answer: str) -> RunRecordDTO:
    return RunRecordDTO(run_id=run_id, started_at=1.0, finished_at=2.0, status="completed", final_answer=answer)


def test_real_restore_of_durable_replay_stores(tmp_path: Path) -> None:
    db = tmp_path / "live.db"
    snapshot = tmp_path / "snapshot.db"
    artifact = ArtifactDTO("a1", "n", "text", None, None)
    runs = SQLiteRunRecordStore(str(db), tenant_id="t")
    arts = SQLiteReplayArtifactStore(str(db), tenant_id="t")
    runs.save("t", _record("run-1", "original"))
    arts.save("t", "run-1", artifact)
    runs.close()
    arts.close()
    shutil.copy2(db, snapshot)

    later = SQLiteRunRecordStore(str(db), tenant_id="t")
    later.save("t", _record("run-2", "after-snapshot"))
    assert later.get("t", "run-2") == _record("run-2", "after-snapshot")
    later.close()

    shutil.copy2(snapshot, db)
    restored_runs = SQLiteRunRecordStore(str(db), tenant_id="t")
    restored_arts = SQLiteReplayArtifactStore(str(db), tenant_id="t")
    assert restored_runs.get("t", "run-1") == _record("run-1", "original")
    assert restored_arts.list_for_run("t", "run-1") == [artifact]
    with pytest.raises(ReplayRunNotFoundError):
        restored_runs.get("t", "run-2")
