# © Artur Czarnecki. All rights reserved.

"""DIST-SCALE-X P2 consolidated qualification batch (P1 regression + P2 L3/L4)."""

from __future__ import annotations

import pytest
from tests.qualification.dist_scale_x.selection import (
    DIST_SCALE_X_P2_SELECTION_BATCH,
    run_selection_batch,
)

pytestmark = [pytest.mark.unit, pytest.mark.gate, pytest.mark.qualification]


def test_dist_scale_x_p2_consolidated_batch_passes() -> None:
    run_selection_batch(DIST_SCALE_X_P2_SELECTION_BATCH, argv=(), isolated=True)
