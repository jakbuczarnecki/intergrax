# © Artur Czarnecki. All rights reserved.

"""``python -m tests.qualification.scenario_factory_x.portability`` prints the matrix."""

from __future__ import annotations

import json

from .matrix import matrix

print(json.dumps(matrix(), indent=2))
