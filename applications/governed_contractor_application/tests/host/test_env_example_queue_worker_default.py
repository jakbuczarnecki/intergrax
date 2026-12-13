# © Artur Czarnecki. All rights reserved.

"""The shipped ``.env.example`` pins the in-process queue worker off, and the settings loader reads that value."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from governed_contractor_application.host.settings import GovernedContractorBackendSettings

pytestmark = pytest.mark.unit

_ENV_EXAMPLE_PATH = Path(__file__).resolve().parents[2] / ".env.example"
_KEY = "GOVERNED_CONTRACTOR_INCLUDE_QUEUE_WORKER"


def _shipped_assignments() -> dict[str, str]:
    assignments: dict[str, str] = {}
    for line in _ENV_EXAMPLE_PATH.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        name, _, value = stripped.partition("=")
        assignments[name.strip()] = value.strip()
    return assignments


@pytest.fixture
def clean_environment(monkeypatch: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    for name in list(os.environ):
        if name.startswith("GOVERNED_CONTRACTOR_") or name in {"INTERGRAX_ENV", "INTERGRAX_SCHEDULER_POLL_SECONDS"}:
            monkeypatch.delenv(name)
    return monkeypatch


def test_shipped_example_pins_the_queue_worker_off() -> None:
    assignments = _shipped_assignments()

    assert _KEY in assignments
    assert assignments[_KEY] == "false"


def test_loader_reads_the_shipped_value_as_disabled(clean_environment: pytest.MonkeyPatch) -> None:
    clean_environment.setenv(_KEY, _shipped_assignments()[_KEY])

    assert GovernedContractorBackendSettings.from_env().include_queue_worker is False


def test_loader_default_matches_the_shipped_value(clean_environment: pytest.MonkeyPatch) -> None:
    assert GovernedContractorBackendSettings.from_env().include_queue_worker is False
    assert GovernedContractorBackendSettings().include_queue_worker is False


def test_loader_reads_an_operator_override_as_enabled(clean_environment: pytest.MonkeyPatch) -> None:
    clean_environment.setenv(_KEY, "true")

    assert GovernedContractorBackendSettings.from_env().include_queue_worker is True
