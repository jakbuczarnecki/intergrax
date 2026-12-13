#!/usr/bin/env python3
# © Artur Czarnecki. All rights reserved.

"""AUDIT-IDEAL-24.3 — CPU/memory/concurrency quotas with tenant fairness."""

from __future__ import annotations

import sys

from intergrax.applications._shared.tenant_quota_wiring import resolve_tenant_quota_wiring
from intergrax.applications.contracts.environment_profile import ApplicationEnvironmentProfile
from intergrax.runtime.architecture.cost_quota import QuotaResourceType


def main() -> int:
    # NT-13 / Q-WB-03: no production module composes this wiring yet, so the shipped preset keeps the neutral value
    # and a strict composition refuses it. The gate declares the value on a copy and checks the wiring itself.
    env = ApplicationEnvironmentProfile.product_defaults()
    env.cost_profile = env.cost_profile.model_copy(update={"tenant_fairness_quotas_enabled": True})
    wiring = resolve_tenant_quota_wiring(env)
    if not wiring.enabled:
        print("tenant fairness quota wiring must resolve when the value is declared", file=sys.stderr)
        return 1
    plan = wiring.plan
    if plan is None or not plan.quotas:
        print("tenant fairness quota plan missing", file=sys.stderr)
        return 1
    resource_types = {quota.resource_type for quota in plan.quotas}
    required = {
        QuotaResourceType.CPU_SECONDS,
        QuotaResourceType.MEMORY_MB,
        QuotaResourceType.CONCURRENT_RUNS,
    }
    if not required.issubset(resource_types):
        print("tenant fairness quotas must cover cpu/memory/concurrency", file=sys.stderr)
        return 1
    print(f"OK: tenant fairness quotas ({len(plan.quotas)} tenant quotas)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
