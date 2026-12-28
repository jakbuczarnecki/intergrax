# © Artur Czarnecki. All rights reserved.

"""REF-2 runner: ``python -m tests.qualification.scenario_factory_x.ref2.run --help``.

No adapter for the built solution exists yet: the public door of the product has no operation
that runs a built package against the stub systems. ``main`` therefore passes none.
"""

from __future__ import annotations

import sys
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Protocol

from tests.qualification.scenario_factory_x.common.dataset import ReferenceCase

from . import runner
from .dataset import build_dataset, load_events, load_plan
from .oracles import DeadLetter, SyncObservation, evaluate, performance
from .stubs import StubSystems


@dataclass(frozen=True)
class SyncOutputs:
    """What the solution itself reports; effects are read from the target ledger instead."""

    dead_letters: tuple[DeadLetter, ...] | None
    drift_events: tuple[tuple[str, str], ...] | None
    delivery_seconds: tuple[float, ...] = ()
    wall_seconds: float | None = None


class SyncSolution(Protocol):
    def synchronize(
        self,
        delivery_contract: bytes,
        source_url: str,
        target_url: str,
        tokens: Mapping[str, str],
    ) -> SyncOutputs: ...


def case_runner(solution: SyncSolution | None) -> runner.CaseRunner:
    def run_case(case: ReferenceCase, reference: str) -> runner.CaseOutcome:
        if solution is None:
            return runner.CaseOutcome(evaluate(case, None, ()), None)
        with StubSystems(load_events(case), load_plan(case)) as stubs:
            outputs = solution.synchronize(
                case.inputs["delivery_contract.json"],
                stubs.source_url,
                stubs.target_url,
                stubs.tokens,
            )
            seen = SyncObservation(
                effects=stubs.target.ledger.entries(),
                injected=stubs.injected,
                dead_letters=outputs.dead_letters,
                drift_events=outputs.drift_events,
                delivery_seconds=outputs.delivery_seconds,
                wall_seconds=outputs.wall_seconds,
            )
        record = {
            "effects": [asdict(e) for e in seen.effects],
            "injected": [[f.tenant_id, f.event_id, f.kind.value] for f in seen.injected],
            "dead_letters": None if seen.dead_letters is None else [asdict(d) for d in seen.dead_letters],
            "drift_events": None if seen.drift_events is None else [list(pair) for pair in seen.drift_events],
            # Text, so that a measured float never enters the canonical form.
            "delivery_seconds": [str(value) for value in seen.delivery_seconds],
            "wall_seconds": str(seen.wall_seconds),
        }
        return runner.CaseOutcome(evaluate(case, seen, (reference,)), record, performance(seen))

    return run_case


def main(argv: Sequence[str] | None = None, solution: SyncSolution | None = None) -> int:
    args = runner.argument_parser("REF-2 API-to-API workflow").parse_args(argv)
    return runner.exit_code(
        lambda: runner.run_reference(
            runner.request_from(args),
            build_dataset(),
            case_runner(solution),
            has_adapter=solution is not None,
        )
    )


if __name__ == "__main__":
    sys.exit(main())
