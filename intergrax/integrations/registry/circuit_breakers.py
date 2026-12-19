# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Sanctioned Integrations-owned circuit-breaker composition surface (EBH-3-R2)."""

from __future__ import annotations

from intergrax.integrations._shared.circuit_breaker import create_integration_circuit_breaker
from intergrax.integrations.contracts.circuit_breaker import (
    IntegrationCircuitBreakerConfig,
    IntegrationCircuitBreakerPort,
)

__all__ = [
    "IntegrationCircuitBreakerConfig",
    "IntegrationCircuitBreakerPort",
    "create_integration_circuit_breaker",
]
