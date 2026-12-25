# © Artur Czarnecki. All rights reserved.

"""AFS-W7-05-P192/P235: application hosts hand a strict runtime a durable human decision store."""

from __future__ import annotations

import ast
import importlib
from pathlib import Path
from typing import Any

import pytest
from intergrax.applications.contracts.manifest import ApplicationManifest
from intergrax.contracts.execution_mode import ExecutionMode
from intergrax.integrations.providers.relational_store.sqlite.paths import (
    ENV_HUMAN_DECISIONS_DB,
    HUMAN_DECISIONS_DB_NAME,
)
from intergrax.runtime.human.store import SQLiteHumanDecisionStore
from intergrax.scaffold import new_application
from intergrax.scaffold.application_names import ScaffoldApplicationNames
from intergrax.scaffold.new_application_product import factory_py

pytestmark = [pytest.mark.unit, pytest.mark.gate]

_APPLICATIONS = Path(__file__).resolve().parents[3] / "applications"
_FLAG = "disable_human_decision_persistence"


def _waiver_lines(source: str, filename: str) -> list[int]:
    """Lines of calls that pass the acknowledgement; a parse error propagates and fails."""
    return [
        keyword.value.lineno
        for node in ast.walk(ast.parse(source, filename=filename))
        if isinstance(node, ast.Call)
        for keyword in node.keywords
        if keyword.arg == _FLAG and isinstance(keyword.value, ast.Constant) and keyword.value.value is True
    ]


def test_detector_reports_a_seeded_waiver() -> None:
    assert _waiver_lines(f"build(\n    {_FLAG}=True,\n)\n", "seeded.py") == [2]


def test_no_application_host_waives_human_decision_persistence() -> None:
    sources = sorted(
        path for path in _APPLICATIONS.glob("*/host/**/*.py") if "tests" not in path.relative_to(_APPLICATIONS).parts
    )
    assert sources

    waivers = [
        f"{path.relative_to(_APPLICATIONS).as_posix()}:{line}"
        for path in sources
        for line in _waiver_lines(path.read_text(encoding="utf-8-sig"), str(path))
    ]

    # No host keeps the acknowledgement; a kept site would be named here with its reason.
    assert waivers == []


def test_scaffolded_host_factory_hands_over_a_durable_store() -> None:
    source = factory_py(ScaffoldApplicationNames.resolve("human_decision_probe"))
    handed_over = [
        ast.unparse(keyword.value)
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Call)
        for keyword in node.keywords
        if keyword.arg == "human_decision_store"
    ]

    assert _waiver_lines(source, "generated_factory.py") == []
    assert handed_over == [
        "create_sqlite_human_decision_store(data_dir=checkpoints_db_path.parent "
        "if checkpoints_db_path is not None else None)"
    ]


class _HostRuntimeRequested(RuntimeError):
    """Abort the host factory at the runtime boundary, after recording what it hands over."""


@pytest.mark.parametrize(
    ("application", "factory_name", "manifest_builder"),
    [
        ("attestation_demo", "create_attestation_demo_application", "build_attestation_demo_manifest"),
        (
            "intergrax_assistant_application",
            "create_intergrax_assistant_application",
            "build_intergrax_assistant_manifest",
        ),
        ("poc_template_application", "create_poc_template_application", "build_poc_template_manifest"),
    ],
)
def test_strict_posture_host_hands_runtime_a_durable_store(
    application: str,
    factory_name: str,
    manifest_builder: str,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.delenv(ENV_HUMAN_DECISIONS_DB, raising=False)
    factory = importlib.import_module(f"{application}.host.factory")
    build_manifest = getattr(factory, manifest_builder)

    def _strict_manifest(*args: Any) -> ApplicationManifest:
        manifest = build_manifest(*args)
        env = manifest.resolved_environment()
        meta = env.meta.model_copy(update={"execution_mode": ExecutionMode.STRICT})
        return manifest.model_copy(update={"environment": env.model_copy(update={"meta": meta})})

    captured: dict[str, Any] = {}

    def _record(_manifest: Any, env: Any, **kwargs: Any) -> None:
        captured.update(kwargs, env=env)
        raise _HostRuntimeRequested()

    monkeypatch.setattr(factory, manifest_builder, _strict_manifest)
    monkeypatch.setattr(factory, "build_harness_host_runtime", _record)
    # Notification binding is a separate strict requirement, resolved before the runtime is built.
    monkeypatch.setattr(factory, "resolve_host_notification_adapter", lambda *_a, **_k: None, raising=False)

    with pytest.raises(_HostRuntimeRequested):
        getattr(factory, factory_name)(checkpoints_db_path=tmp_path / "checkpoints.db")

    assert captured["env"].execution_mode is ExecutionMode.STRICT
    assert "disable_human_decision_persistence" not in captured
    assert isinstance(captured.get("human_decision_store"), SQLiteHumanDecisionStore)
    assert (tmp_path / HUMAN_DECISIONS_DB_NAME).is_file()


@pytest.mark.parametrize(
    ("template", "expected"),
    [
        (
            new_application._factory_py,
            "create_sqlite_human_decision_store(data_dir=checkpoints_db_path.parent "
            "if checkpoints_db_path is not None else None)",
        ),
        (new_application._factory_minimal_py, "create_sqlite_human_decision_store()"),
    ],
)
def test_scaffold_templates_hand_over_a_durable_store(template, expected: str) -> None:
    source = template(ScaffoldApplicationNames.resolve("human_decision_probe"))
    handed_over = [
        ast.unparse(keyword.value)
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Call)
        for keyword in node.keywords
        if keyword.arg == "human_decision_store"
    ]

    assert _waiver_lines(source, "generated_factory.py") == []
    assert handed_over == [expected]
