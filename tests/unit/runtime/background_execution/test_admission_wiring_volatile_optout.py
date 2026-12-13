"""Explicit volatile opt-out of background admission wiring (AFS-W2-03-P22)."""

from __future__ import annotations

import logging

import pytest
from intergrax.contracts.attempt_lifecycle import AttemptLifecycleError
from intergrax.integrations._shared.in_memory_document_store import InMemoryDocumentStore
from intergrax.runtime.background_execution.admission_wiring import (
    VOLATILE_BACKGROUND_ADMISSION_WARNING,
    wire_background_execution_admission_dependencies,
)

pytestmark = pytest.mark.unit


def test_default_call_refuses_volatile_stores() -> None:
    with pytest.raises(AttemptLifecycleError):
        wire_background_execution_admission_dependencies(document_store=InMemoryDocumentStore())


def test_explicit_opt_out_accepts_volatile_stores_and_stays_honest(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING):
        deps = wire_background_execution_admission_dependencies(
            document_store=InMemoryDocumentStore(),
            allow_volatile_development_stores=True,
        )
    assert deps.attempt_lifecycle.store.is_durable is False
    assert deps.execution_terminal.store.is_durable is False
    assert any(VOLATILE_BACKGROUND_ADMISSION_WARNING in r.getMessage() for r in caplog.records)
