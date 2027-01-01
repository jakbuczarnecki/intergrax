# © Artur Czarnecki. All rights reserved.

"""DIST-SCALE-X P1 deterministic qualification batch (L1 + L2 only)."""

from __future__ import annotations

import pytest
from tests.qualification.dist_scale_x.catalog import DIST_SCALE_X_P1_SELECTION_BATCH
from tests.qualification.dist_scale_x.selection import run_selection_batch

pytestmark = [pytest.mark.unit, pytest.mark.gate, pytest.mark.qualification]


def test_dist_scale_x_p1_l1_l2_batch_passes() -> None:
    run_selection_batch(DIST_SCALE_X_P1_SELECTION_BATCH, argv=(), isolated=True)
