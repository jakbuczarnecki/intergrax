# © Artur Czarnecki. All rights reserved.

"""AFS-W7-10 — the lab sandbox tenant setting reaches the runtime wiring."""

from __future__ import annotations

from pathlib import Path

import pytest

from lab_application.host.settings import LabApplicationSettings

pytestmark = [pytest.mark.unit, pytest.mark.gate]


class _StopAtWiring(Exception):
    """Ends composition once the runtime wiring has received its arguments."""


def _record_tenant(recorded: list[str | None]):
    def _record(*_args, tenant_id: str | None = None, **_kwargs):
        recorded.append(tenant_id)
        raise _StopAtWiring

    return _record


@pytest.mark.parametrize("sandbox_tenant", ["acme", None])
def test_lab_application_runtime_wiring_gets_the_sandbox_tenant(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, sandbox_tenant: str | None
) -> None:
    import lab_application.host.factory as lab_factory

    recorded: list[str | None] = []
    monkeypatch.setattr(lab_factory, "build_harness_host_runtime", _record_tenant(recorded))

    with pytest.raises(_StopAtWiring):
        lab_factory.create_lab_application(
            settings=LabApplicationSettings(sandbox_tenant_id=sandbox_tenant),
            db_path=tmp_path / "lab.db",
        )

    assert recorded == [sandbox_tenant]


@pytest.mark.parametrize("sandbox_tenant", ["acme", None])
def test_lab_registry_wiring_gets_the_sandbox_tenant(
    monkeypatch: pytest.MonkeyPatch, sandbox_tenant: str | None
) -> None:
    import lab_application.host.wiring as lab_wiring

    recorded: list[str | None] = []
    monkeypatch.setattr(lab_wiring, "wire_application_environment", _record_tenant(recorded))

    with pytest.raises(_StopAtWiring):
        lab_wiring.build_lab_registry(settings=LabApplicationSettings(sandbox_tenant_id=sandbox_tenant))

    assert recorded == [sandbox_tenant]


def test_lab_application_composes_with_a_named_sandbox_tenant(tmp_path: Path) -> None:
    from lab_application.host.factory import create_lab_application
    from lab_application.host.wiring import build_lab_registry

    settings = LabApplicationSettings(sandbox_tenant_id="acme")

    assert create_lab_application(settings=settings, db_path=tmp_path / "lab.db") is not None
    assert build_lab_registry(settings=settings) is not None
