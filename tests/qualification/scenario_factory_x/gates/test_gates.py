# © Artur Czarnecki. All rights reserved.

from __future__ import annotations

from pathlib import Path

import pytest

from .definitions import GATES
from .evaluator import MET, NOT_MET, EvidenceEntry, evaluate, evaluate_all, load_evidence
from .trace_replay import SPECIFICATION, TRACE, TraceError, replay, replay_repository

_ROOT = Path(__file__).resolve().parents[4]
_RECORDED = Path(__file__).resolve().parent / "evidence" / "recorded.json"


def _complete(gate_id: str, root: Path) -> dict[str, EvidenceEntry]:
    """Invented evidence below ``root``, only to prove the evaluator can tell the cases apart."""
    (root / "record.md").write_text("unit fixture", encoding="utf-8")
    entry = EvidenceEntry(state=MET, link="record.md", signed_by="unit fixture")
    return {condition.condition_id: entry for condition in GATES[gate_id]}


def test_recorded_evidence_meets_the_entry_gate_only() -> None:
    results = evaluate_all(load_evidence(_RECORDED), _ROOT)
    assert {gate["gate_id"] for gate in results if gate["result"] == MET} == {"GATE-SFX-ENTRY"}
    assert len(results) == 4


@pytest.mark.parametrize("gate_id", sorted(GATES))
def test_one_missing_unsigned_or_unlinked_condition_is_not_met(gate_id: str, tmp_path: Path) -> None:
    full = _complete(gate_id, tmp_path)
    assert evaluate(gate_id, full, tmp_path)["result"] == MET
    signed = next((c.condition_id for c in GATES[gate_id] if c.signed), None)
    first = GATES[gate_id][0].condition_id
    broken = [
        {key: value for key, value in full.items() if key != first},
        {**full, first: EvidenceEntry(state=MET, link="absent.md", signed_by="unit fixture")},
    ]
    if signed:
        broken.append({**full, signed: EvidenceEntry(state=MET, link="record.md")})
    for evidence in broken:
        assert evaluate(gate_id, evidence, tmp_path)["result"] == NOT_MET


def test_all_requirements_are_mapped() -> None:
    report = replay_repository(_ROOT)
    assert (report["requirements"], report["unmapped_critical"]) == (72, [])
    assert {slot["evidence"] for slot in report["slots"]} == {"NOT RUN"}


def test_unmapped_critical_requirement_fails() -> None:
    trace = (_ROOT / TRACE).read_text(encoding="utf-8")
    specification = (_ROOT / SPECIFICATION).read_text(encoding="utf-8")
    head, marker, tail = specification.partition("\n## Appendix A")
    without = "\n".join(line for line in tail.split("\n") if not line.startswith("| REQ-SFX-001 |"))
    report = replay(trace, head + marker + without)
    assert (report["result"], report["unmapped_critical"]) == ("FAIL", ["REQ-SFX-001"])
    with pytest.raises(TraceError):
        replay("", specification)
