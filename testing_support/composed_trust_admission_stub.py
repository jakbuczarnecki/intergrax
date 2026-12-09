"""Test support: compose an admitting trust admission onto a reference process composition.

The reference lifecycle launcher refuses a NOT_COMPOSED trust admission (W-09). Lifecycle tests that
do not exercise trust verdicts use this stub capability runtime. Test-only; never product code.
"""

from __future__ import annotations

import dataclasses
from types import SimpleNamespace


def with_admitting_trust_admission[CompositionT](composition: CompositionT) -> CompositionT:
    """Return ``composition`` with a stub capability runtime whose trust re-check admits."""
    stub_runtime = SimpleNamespace(
        admin_service=SimpleNamespace(assert_revision_trust_admissible=lambda _revision: None),
    )
    return dataclasses.replace(composition, agent_capability_runtime=stub_runtime)
