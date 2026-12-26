# © Artur Czarnecki. All rights reserved.

"""ECS-S2-01-RP11 production delta dispositions: the product paths changed by ECS-S5-13 row D6-11 (OPD-101).

One path-exact row per product path of the change commit, head = that commit. Each description was written from its
diff. The witness is a test file that exists and exercises the change (changed or added by the same commit); its run
is recorded in ``REPIN_11.md``, which is not a ``witness=PASS`` claim. Produced by the implementer; not an
independent verification.
"""

from __future__ import annotations

from typing import Final

# Branch `ecs-s5-13-d6-11` at `ff56e98fb3`: the change commit of D6-11.
ECS_S2_01_RP11_QUALIFICATION_HEAD: Final[str] = "ff56e98fb30dbc7209654c7a1704db28ca4c6138"

ECS_S2_01_RP11_PROD_DELTA_BATCHES: Final[tuple[tuple[str, str, str], ...]] = (
    (
        "intergrax/applications/_shared/application_security_wiring.py",
        (
            "ff56e98fb3: TenantSecurityMiddleware takes the decision from tenant_scope_denial_reason with "
            "resource_is_global, records an empty resource tenant instead of the request tenant when the resource "
            "has none, and puts the denial reason into the check and the block result."
        ),
        "tests/unit/applications/test_application_security_wiring.py",
    ),
    (
        "intergrax/contracts/middleware_hook_semantics.py",
        ("ff56e98fb3: MiddlewareExecutionSubjectFacet gains resource_is_global, a strict boolean with default false."),
        "tests/unit/runtime/security/test_tenant_scope_resource_rule.py",
    ),
    (
        "intergrax/runtime/nexus/context/context_manager.py",
        (
            "ff56e98fb3: The BEFORE_CONTEXT_BUILD and AFTER_CONTEXT_BUILD hook subject names the task's resource "
            "tenant. The rest of the diff is layout."
        ),
        "tests/unit/runtime/security/test_tenant_scope_producers.py",
    ),
    (
        "intergrax/runtime/nexus/uaep/uaep_executor.py",
        (
            "ff56e98fb3: The UAEP run hook subject names the request tenant as the resource tenant of the run's "
            "own context, steps and output. The rest of the diff is layout."
        ),
        "tests/unit/runtime/security/test_tenant_scope_producers.py",
    ),
    (
        "intergrax/runtime/security/defense_plugin.py",
        (
            "ff56e98fb3: PluginSecurityDefenseMiddleware takes the decision from tenant_scope_denial_reason with "
            "resource_is_global and names the reason in the block result. The rest of the diff is import order "
            "and a lint comment."
        ),
        "tests/unit/runtime/security/test_tenant_scope_resource_rule.py",
    ),
    (
        "intergrax/runtime/security/tenant_scope.py",
        (
            "ff56e98fb3: New tenant_scope_denial_reason: a request with a tenant is denied on a resource without "
            "tenant unless it is declared global, and a global declaration on a tenant resource is denied; "
            "tenant_scope_is_valid is derived from it."
        ),
        "tests/unit/runtime/security/test_tenant_scope.py",
    ),
)
