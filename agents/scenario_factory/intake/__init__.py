# © Artur Czarnecki. All rights reserved.

"""SFX source intake (SFS-W1-04): provenance, rights, screening and quarantine."""

from __future__ import annotations

from .errors import IntakeRefusalCode, IntakeRefused
from .manifest import (
    SOURCE_INTAKE_MANIFEST_SCHEMA_ID,
    SourceIntakeManifest,
    SourceRecord,
    require_released_source,
)
from .scanner import MalwareScanner, MalwareScanResult, MalwareVerdict
from .screening import ScreeningLimits, ScreeningReason, ScreeningResult, screen_upload
from .service import IntakeOutcome, IntakeScope, SourceIntakeService, SourceUpload

__all__ = [
    "SOURCE_INTAKE_MANIFEST_SCHEMA_ID",
    "IntakeOutcome",
    "IntakeRefusalCode",
    "IntakeRefused",
    "IntakeScope",
    "MalwareScanResult",
    "MalwareScanner",
    "MalwareVerdict",
    "ScreeningLimits",
    "ScreeningReason",
    "ScreeningResult",
    "SourceIntakeManifest",
    "SourceIntakeService",
    "SourceRecord",
    "SourceUpload",
    "require_released_source",
    "screen_upload",
]
