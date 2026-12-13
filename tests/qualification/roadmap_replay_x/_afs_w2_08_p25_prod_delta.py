# © Artur Czarnecki. All rights reserved.

"""AFS-W2-08-P25 production delta disposition (cancelled tasks start no provider call without a resolver)."""

from __future__ import annotations

from typing import Final

# Revision of the P25 branch that contains the product change and its regression tests; the evidence below was
# run green at it. Path-exact; not an independent replay.
AFS_W2_08_P25_QUALIFICATION_HEAD: Final[str] = "3cc16389316191525e29d084d3b589a1750aa8ae"

_EV_CANCEL_GUARD: Final[str] = "tests/unit/runtime/execution/test_p25_cancel_guard_without_resolver.py"

AFS_W2_08_P25_PROD_DELTA_BATCHES: Final[tuple[tuple[str, ...], ...]] = (
    (
        "intergrax/runtime/execution/runtime.py",
        "intergrax/runtime/execution/deadline_scope.py",
        "AFS-W2-08-P25: a root run without a deadline resolver but with a cancellation view now binds a "
        "cancellation-only protected-work admission (no projection, no clock, no timeout change; composed with "
        "any enclosing admission so the outer denial is never weakened); the with-resolver branch is unchanged; "
        "the rest of both files is ruff format/import order only",
        _EV_CANCEL_GUARD,
    ),
    (
        "applications/attestation_demo/host/factory.py",
        "AFS-W2-08-P25: the attestation demo debug router is built on the host's own host_execution instead of a "
        "second internal loop; no other change",
        "tests/unit/applications/test_p25_attestation_debug_router_host_execution.py",
    ),
)
