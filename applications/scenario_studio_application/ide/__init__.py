# © Artur Czarnecki. All rights reserved.

"""Product IDE extension of Scenario Studio (decision D1, H16): installed and invoked explicitly.

``python -m scenario_studio_application.ide install|status|uninstall TARGET`` (from an
Intergrax checkout, ``applications/`` on ``PYTHONPATH``). Importing this package does nothing.
"""

from __future__ import annotations

from .installer import RECORD_NAME, ExtensionStatus, extension_files, install, status, uninstall

__all__ = ["RECORD_NAME", "ExtensionStatus", "extension_files", "install", "status", "uninstall"]
