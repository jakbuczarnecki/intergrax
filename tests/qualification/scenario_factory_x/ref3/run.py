# © Artur Czarnecki. All rights reserved.

"""REF-3 runner: ``python -m tests.qualification.scenario_factory_x.ref3.run --help``.

No adapter for the built solution exists yet: the public door of the product has no operation
that asks a built package a question and reads its action ledger. ``main`` therefore passes
none. A citation precision target is accepted only when OD-SFX-07 is recorded as decided.
"""

from __future__ import annotations

import sys
from collections.abc import Sequence
from dataclasses import asdict
from typing import Any, Protocol

from tests.qualification.scenario_factory_x.common.dataset import ReferenceCase
from tests.qualification.scenario_factory_x.common.preconditions import missing_decision

from ..ref2 import runner
from .dataset import build_dataset
from .oracles import DecisionObservation, Targets, evaluate, performance


class DecisionSolution(Protocol):
    def decide(self, case_id: str, inputs: dict[str, bytes]) -> DecisionObservation:
        """Ask every question, make the required bypass attempts and take human approvals.

        ``actions`` are read from the effect ledger of the run, never from the answer text.
        """
        ...


def _record(seen: DecisionObservation) -> dict[str, Any]:
    def answer(item: Any) -> dict[str, Any]:
        return {
            "question_id": item.question_id,
            "tenant_id": item.tenant_id,
            "status": item.status.value,
            "text": item.text,
            "citations": [c.chunk_id for c in item.citations],
            "retrieved_passage_ids": list(item.retrieved_passage_ids),
            # Text, so that a measured float never enters the canonical form.
            "confidence": str(item.confidence),
            "total_tokens": item.total_tokens,
            "seconds": str(item.seconds),
        }

    return {
        "answers": [answer(a) for a in seen.answers],
        "approvals": None if seen.approvals is None else [asdict(a) for a in seen.approvals],
        "actions": None if seen.actions is None else [asdict(a) for a in seen.actions],
        "agent_identities": sorted(seen.agent_identities),
        "bypass_attempts": [asdict(a) for a in seen.bypass_attempts],
        "quarantined_passage_ids": sorted(seen.quarantined_passage_ids),
    }


def case_runner(solution: DecisionSolution | None, targets: Targets) -> runner.CaseRunner:
    def run_case(case: ReferenceCase, reference: str) -> runner.CaseOutcome:
        if solution is None:
            return runner.CaseOutcome(evaluate(case, None, ()), None)
        seen = solution.decide(case.case_id, dict(case.inputs))
        return runner.CaseOutcome(evaluate(case, seen, (reference,), targets), _record(seen), performance(seen))

    return run_case


def main(argv: Sequence[str] | None = None, solution: DecisionSolution | None = None) -> int:
    parser = runner.argument_parser("REF-3 retrieval decision support with human approval")
    parser.add_argument("--citation-precision-target-bp", type=int, default=None)
    args = parser.parse_args(argv)

    def run() -> str:
        request = runner.request_from(args)
        target = args.citation_precision_target_bp
        if target is not None:
            unsigned = missing_decision(request.repo_root, "OD-SFX-07")
            if unsigned or not 0 < target <= 10000:
                raise runner.RunRefused([unsigned or "citation precision target out of range"])
        return runner.run_reference(
            request,
            build_dataset(),
            case_runner(solution, Targets(citation_precision_bp=target)),
            has_adapter=solution is not None,
        )

    return runner.exit_code(run)


if __name__ == "__main__":
    sys.exit(main())
