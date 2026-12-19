# © Artur Czarnecki. All rights reserved.

"""COMPAT-X directory conftest: puts the inventory readers on the defined registry state.

Loaded by pytest before any test module of this directory is imported, whichever file is run and
whichever modules were collected earlier. See ``_compat_x_clean_registry_state`` (ECS-S2-01-GATE-R1).
"""

from __future__ import annotations

from tests.qualification.compat_x import _compat_x_clean_registry_state as _state

_state.install()
