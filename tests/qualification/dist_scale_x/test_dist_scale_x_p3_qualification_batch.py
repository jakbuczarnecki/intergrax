# © Artur Czarnecki. All rights reserved.

"""DIST-SCALE-X P3 consolidated qualification batch (P3 L3/L4 only — no P2 transitive)."""

from __future__ import annotations

import pytest
from tests.qualification.dist_scale_x.selection import (
    DIST_SCALE_X_P3_SELECTION_BATCH,
    run_selection_batch,
)

pytestmark = [pytest.mark.unit, pytest.mark.gate, pytest.mark.qualification]


def test_dist_scale_x_p3_consolidated_batch_passes() -> None:
    run_selection_batch(DIST_SCALE_X_P3_SELECTION_BATCH, argv=(), isolated=True)
