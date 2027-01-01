# © Artur Czarnecki. All rights reserved.

"""``python -m tests.qualification.scenario_factory_x.sandbox_probe --output <file>``."""

from __future__ import annotations

import sys
from pathlib import Path

# The application is no installed distribution; pytest adds this directory from its configuration.
sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "applications"))

from tests.qualification.scenario_factory_x.sandbox_probe.tool import main

raise SystemExit(main())
