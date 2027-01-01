# © Artur Czarnecki. All rights reserved.

"""P5 dimension L — in-process admission only.

Callers in one process compete for the permits of one local admission. No broker, database, memory,
disk or other host resource is exhausted, and no broker alarm is raised.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass

import pytest
from intergrax.contracts.dependency_concurrency_admission import (
    DependencyConcurrencyAdmissionRequest,
    DependencyConcurrencyExceededError,
    DependencyConcurrencyOverloadMode,
)
from intergrax.runtime.resilience.dependency_attempt_boundary_composition import (
    materialize_tool_dependency_attempt_boundary,
)
from intergrax.runtime.resilience.local_dependency_concurrency_admission import (
    LocalDependencyConcurrencyAdmission,
)
from intergrax.tools.providers.http.idempotent_post_qual import HTTP_IDEMPOTENT_POST_QUAL_TOOL_ID
from testing_support.dependency_concurrency_admission_config import (
    tool_dependency_concurrency_admission_configuration,
)
from tests.qualification.dist_scale_x._p5_support import (
    new_run_id,
    p5_record,
    require_p5_infra,
    write_p5_manifest,
)
from tests.qualification.dist_scale_x.evidence_schema import DistScaleXMetricsSnapshot

pytestmark = [pytest.mark.qualification, pytest.mark.integration]


_LIMIT = 4
_CALLERS = 32
_ROUNDS = 5


@dataclass(frozen=True, slots=True)
class SaturationOutcome:
    admitted: int
    rejected: int
    max_concurrent: int


def saturate_admission(*, limit: int, callers: int, rounds: int) -> SaturationOutcome:
    """Concurrent callers against one admission; every round must free its permits."""
    config = tool_dependency_concurrency_admission_configuration(
        HTTP_IDEMPOTENT_POST_QUAL_TOOL_ID,
        max_concurrent_calls=limit,
        overload_mode=DependencyConcurrencyOverloadMode.REJECT,
    )
    boundary = materialize_tool_dependency_attempt_boundary(config, production_mode=True)
    assert boundary is not None
    binding = config.bindings[0]
    admission = LocalDependencyConcurrencyAdmission(
        policies={binding.identity: binding.policy},
    )
    request = DependencyConcurrencyAdmissionRequest(dependency=binding.identity, tenant_id=None)
    totals = {"admitted": 0, "rejected": 0, "active": 0, "max": 0}

    async def _call(release: asyncio.Event) -> None:
        try:
            permit = await admission.acquire(request)
        except DependencyConcurrencyExceededError:
            totals["rejected"] += 1
            return
        totals["admitted"] += 1
        totals["active"] += 1
        totals["max"] = max(totals["max"], totals["active"])
        try:
            await release.wait()
        finally:
            totals["active"] -= 1
            await permit.release()

    async def _run() -> None:
        for _ in range(rounds):
            release = asyncio.Event()
            tasks = [asyncio.create_task(_call(release)) for _ in range(callers)]
            await asyncio.sleep(0.05)
            release.set()
            await asyncio.wait_for(asyncio.gather(*tasks), timeout=30)

    asyncio.run(_run())
    return SaturationOutcome(
        admitted=totals["admitted"],
        rejected=totals["rejected"],
        max_concurrent=totals["max"],
    )


def test_p5_l_admission_reject_when_saturated() -> None:
    require_p5_infra()
    started = time.monotonic()
    outcome = saturate_admission(limit=_LIMIT, callers=_CALLERS, rounds=_ROUNDS)
    assert outcome.max_concurrent == _LIMIT
    assert outcome.admitted == _LIMIT * _ROUNDS, "permits must be reusable after release"
    assert outcome.rejected == (_CALLERS - _LIMIT) * _ROUNDS

    run_id = new_run_id("p5-l-adm")
    topo = (
        "L in-process admission only (no broker or host resource is exhausted); REJECT; "
        f"max_concurrent_calls={_LIMIT}; callers={_CALLERS}; rounds={_ROUNDS}"
    )
    write_p5_manifest(
        run_id=run_id,
        topology_description=topo,
        records=(
            p5_record(
                record_id=f"{run_id}-adm",
                workload_id="WL-4",
                dimension_ids=("L",),
                duration_seconds=time.monotonic() - started,
                topology_description=topo,
                metrics=DistScaleXMetricsSnapshot(
                    extra={
                        "max_concurrent_calls": float(_LIMIT),
                        "admitted": float(outcome.admitted),
                        "rejected": float(outcome.rejected),
                    },
                ),
                fault_description="in-process admission only: concurrent callers beyond the permit limit",
            ),
        ),
    )
