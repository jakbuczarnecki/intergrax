"""Reuse scenario application fixtures for boundary tests."""

from __future__ import annotations

from platform_proofs.scenarios.enterprise_payment_uncertainty_recovery.tests.conftest import (
    lab_references,
    valid_execution_context,
)

__all__ = ["lab_references", "valid_execution_context"]
