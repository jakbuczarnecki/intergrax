# © Artur Czarnecki. All rights reserved.

"""What a runner needs before a real run. Anything not provably there is listed as missing.

Gates and task acceptances are judged by the ``gates`` evaluator from
``gates/evidence/recorded.json``; a stated result without a resolving link (and a signature
where one is required) is not met. A decision counts only when ``operator_decisions/<ID>.md``
states ``| **Status** | **DECIDED``. A clean tree also means the evidence is committed. No
runner writes either source.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from ..gates.definitions import GATES
from ..gates.evaluator import MET, EvidenceError, evaluate, evaluate_acceptance, load_evidence
from .doubles import composed_doubles
from .run_bundle import RunBundleRefused, TreeReader, read_tree_state

QUALIFICATION_DOCS = Path("docs/project/maintainers/qualification/scenario_factory_x")
GATE_EVIDENCE = Path("tests/qualification/scenario_factory_x/gates/evidence/recorded.json")


def missing_record(repo_root: Path, record_id: str) -> str | None:
    """``record_id`` is a gate of ``gates`` or a task acceptance it defines."""
    try:
        evidence = load_evidence(repo_root / GATE_EVIDENCE)
    except EvidenceError:
        return f"record {record_id}: no readable {GATE_EVIDENCE.as_posix()}"
    if record_id in GATES:
        judged = evaluate(record_id, evidence, repo_root)
        unmet = sum(row["result"] != MET for row in judged["conditions"])
        return None if judged["result"] == MET else f"gate {record_id}: NOT MET ({unmet} conditions)"
    result, reason = evaluate_acceptance(record_id, evidence, repo_root)
    return None if result == MET else f"acceptance {record_id}: NOT MET ({reason})"


def missing_decision(repo_root: Path, decision_id: str) -> str | None:
    path = repo_root / QUALIFICATION_DOCS / "operator_decisions" / f"{decision_id}.md"
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return f"decision {decision_id}: not signed (no record)"
    if "| **Status** | **DECIDED" not in text:
        return f"decision {decision_id}: its record is not DECIDED"
    return None


def missing_preconditions(
    repo_root: Path,
    *,
    records: Sequence[str],
    decisions: Sequence[str] = (),
    tree_state: TreeReader = read_tree_state,
    base_url: str | None = None,
) -> list[str]:
    missing = composed_doubles(base_url)
    try:
        dirty = tree_state(repo_root).dirty_paths
        if dirty:
            missing.append(f"clean tree: {len(dirty)} modified or untracked paths")
    except RunBundleRefused as error:
        missing.append(f"clean tree: {error}")
    found = [missing_record(repo_root, item) for item in records]
    found += [missing_decision(repo_root, item) for item in decisions]
    return missing + [item for item in found if item is not None]
