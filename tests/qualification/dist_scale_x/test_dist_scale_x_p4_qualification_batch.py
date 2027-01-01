# © Artur Czarnecki. All rights reserved.

"""DIST-SCALE-X P4 consolidated qualification batch (full envelope)."""

from __future__ import annotations

import pytest
from tests.qualification.dist_scale_x.selection import (
    DIST_SCALE_X_P4_SELECTION_BATCH,
    run_selection_batch,
)

pytestmark = [pytest.mark.unit, pytest.mark.gate, pytest.mark.qualification]


def test_dist_scale_x_p4_consolidated_batch_passes() -> None:
    run_selection_batch(DIST_SCALE_X_P4_SELECTION_BATCH, argv=(), isolated=True)
