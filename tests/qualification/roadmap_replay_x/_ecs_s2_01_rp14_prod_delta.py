# © Artur Czarnecki. All rights reserved.

"""ECS-S2-01-RP14 production delta dispositions: product paths whose combined content no earlier row head holds.

The tenant-isolation branch of PR 2361 and the campaign branch both changed these paths; the merge cf36761df2 combined
them, and no row head written before that merge contains the result. The freshness gate reads history without merge
file lists, so it does not report them. Every other product path of the PR head 73273e4316 has a row whose head holds
the content of the combined tree. One path-exact row per path, head = the merge d79cf0743e of the PR head. Each
description was written from the diff. The witness is a test file that exists and exercises the change; its run is
recorded in ``REPIN_14.md``, which is not a ``witness=PASS`` claim. Produced by the implementer; not an independent
verification.
"""

from __future__ import annotations

from typing import Final

# Branch `ecs-s5-42-ten3` at the merge of PR head 73273e4316.
ECS_S2_01_RP14_QUALIFICATION_HEAD: Final[str] = "d79cf0743e02bba61b4200f612a3153a35b2be5d"

ECS_S2_01_RP14_PROD_DELTA_BATCHES: Final[tuple[tuple[str, str, str], ...]] = (
    (
        "applications/local_workspace_application/serving/tenant_authority.py",
        (
            "cf36761df2 (with 1d22698ff1): a verified principal of another tenant than the host tenant is refused "
            "with principal_tenant_not_host_tenant, in the campaign form of the module."
        ),
        "applications/local_workspace_application/tests/host/test_lkw_host_tenant_gate.py",
    ),
    (
        "intergrax/runtime/nexus/tools/invoker.py",
        (
            "cf36761df2 (with 56fc54fb5c): a tool call of a run whose tenant differs from the wiring tenant is refused "
            "before governance grants and again on the redrive path, together with the campaign changes of the module."
        ),
        "tests/unit/tools/core/test_tool_tenant_isolation_gates.py",
    ),
    (
        "intergrax/tools/providers/records/handlers.py",
        (
            "cf36761df2 (with b3eacb8fcc): record handlers reach the partitions of the run tenant only and refuse a "
            "call without one, in place of the wired-store base class of the campaign branch."
        ),
        "tests/unit/tools/providers/records/test_records_tenant_scope.py",
    ),
)
