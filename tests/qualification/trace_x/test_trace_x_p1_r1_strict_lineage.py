# © Artur Czarnecki. All rights reserved.

"""TRACE-X-P1-R1 strict durable child lineage qualification (TXP1R1-Q01..Q30)."""

from __future__ import annotations

import pytest
from intergrax.utils.attribute_access import optional
from tests.qualification.trace_x import _trace_x_p1_r1_qualification_tests as _gates

pytestmark = [pytest.mark.qualification, pytest.mark.gate]

for _name in dir(_gates):
    if _name.startswith("test_"):
        globals()[_name] = optional(_gates, _name)
