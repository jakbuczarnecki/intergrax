"""AHS-XP-02 re-derivation evidence: a completed LAB search on zero-cost in-process routes.

No network and no paid call: the host is a deterministic in-process double that logs usage in the
execution usage log; prices come from the fictional example table (not vendor prices).
Run from the repo root:
uv run python docs/project/maintainers/qualification/ahe_xp/AHS-XP-02/evidence/run-1/run_proof.py
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[8]
sys.path.insert(0, str(ROOT))

from intergrax.llm_adapters.base.usage_log import LLMAdapterUsageLog  # noqa: E402
from tests.integration.runtime.adaptive.agent_design_search import (  # noqa: E402
    test_ahs_xp_02_production_accounting as t,
)
from tests.unit.runtime.adaptive.agent_design_search.root_port_seam import accept_seam_ports  # noqa: E402


async def one_run(model: str) -> dict:
    host = t._UsageHost(LLMAdapterUsageLog(), model=model)
    controller, objective, owner, scope = t._search(host)
    result = await controller.run(objective)
    aggregate = owner.read_usage(scope)
    derived = owner.rederive(scope)
    verify = owner.verify(scope)
    full = owner.aggregate(scope)
    return {
        "model_route": model,
        "search_status": result.status,
        "arms_executed": len(host.tasks),
        "adas_reported_tokens": host.reported_total * len(host.tasks),
        "aggregate": {"executions": aggregate.executions, "tokens": aggregate.tokens, "monetary": aggregate.monetary},
        "rederived": {"executions": derived.executions, "tokens": derived.tokens, "monetary": derived.monetary},
        "verify_ok": verify.ok,
        "verify_reason": getattr(verify, "reason", None),
        "wall_seconds": full.wall_seconds,
        "peak_parallel_work": full.peak_parallel_work,
        "records": [
            {"kind": r.kind.value, "tokens": r.tokens, "monetary": r.monetary, "wall_seconds": r.wall_seconds}
            for r in owner.records(scope)
        ],
    }


def main() -> None:
    mp = pytest.MonkeyPatch()
    accept_seam_ports(mp)
    try:
        priced = asyncio.run(one_run("lab-model-arm"))
        unpriced = asyncio.run(one_run("model-without-price"))
    finally:
        mp.undo()
    checks = {
        "priced_search_completed": priced["search_status"] == "completed",
        "rederived_tokens_equal_aggregate": priced["rederived"]["tokens"] == priced["aggregate"]["tokens"],
        "rederived_tokens_equal_adas_reported": priced["rederived"]["tokens"] == priced["adas_reported_tokens"],
        "rederived_cost_equal_aggregate": priced["rederived"]["monetary"] == priced["aggregate"]["monetary"],
        "priced_verify_ok": priced["verify_ok"],
        "unpriced_cost_is_unknown_not_zero": unpriced["aggregate"]["monetary"] is None,
        "unpriced_not_verified": unpriced["verify_ok"] is False,
    }
    out = {
        "item": "AHS-XP-02",
        "paid_calls": 0,
        "price_table": "tests/fixtures/ahs_xp_02/example_price_table.json (fictional)",
        "priced": priced,
        "unpriced": unpriced,
        "checks": checks,
    }
    (Path(__file__).parent / "evidence.json").write_text(json.dumps(out, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(checks, indent=2))
    assert all(checks.values())


if __name__ == "__main__":
    main()
