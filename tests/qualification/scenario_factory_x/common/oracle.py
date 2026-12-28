# © Artur Czarnecki. All rights reserved.

"""Result of one oracle. A pass without source digests and evidence cannot be built."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import get_args

from agents.scenario_factory.evaluation import overall_result
from agents.scenario_factory.evaluation.contracts import EvaluationResult

_RESULTS: tuple[str, ...] = get_args(EvaluationResult)


@dataclass(frozen=True)
class OracleResult:
    oracle_id: str
    result: EvaluationResult
    reason: str
    source_digests: tuple[str, ...] = ()
    evidence_refs: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "source_digests", tuple(self.source_digests))
        object.__setattr__(self, "evidence_refs", tuple(self.evidence_refs))
        if not self.oracle_id or not self.reason or self.result not in _RESULTS:
            raise ValueError("an oracle result needs an id, a known result and a reason")
        if self.result == "PASS" and not (self.source_digests and self.evidence_refs):
            raise ValueError("a PASS links its source digests and evaluation evidence")

    def to_json(self) -> dict[str, object]:
        return {
            "oracle_id": self.oracle_id,
            "result": self.result,
            "reason": self.reason,
            "source_digests": list(self.source_digests),
            "evidence_refs": list(self.evidence_refs),
        }


def judged(
    oracle_id: str,
    *,
    failures: Sequence[str],
    source_digests: Sequence[str],
    evidence_refs: Sequence[str],
) -> OracleResult:
    """``FAIL`` with the failures; else ``PASS`` only when both references exist."""
    digests, evidence = tuple(source_digests), tuple(evidence_refs)
    if failures:
        return OracleResult(oracle_id, "FAIL", "; ".join(failures), digests, evidence)
    if not digests or not evidence:
        return OracleResult(
            oracle_id, "INSUFFICIENT_EVIDENCE", "a source or evidence reference is missing", digests, evidence
        )
    return OracleResult(oracle_id, "PASS", "every checked case met the expectation", digests, evidence)


def insufficient(oracle_id: str, reason: str) -> OracleResult:
    return OracleResult(oracle_id, "INSUFFICIENT_EVIDENCE", reason)


def summarize(results: Iterable[OracleResult]) -> EvaluationResult:
    """The product's own precedence; no result is not a pass."""
    return overall_result(item.result for item in results)
