# © Artur Czarnecki. All rights reserved.

"""The portable package of a reported run leaves the Studio through the API door (SFS-W2-11)."""

from __future__ import annotations

import base64
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from agents.scenario_factory.reporting import verify_bundle
from agents.scenario_factory.tests.reporting.support import FakeEvidence

from scenario_studio_application.tests.serving.lifecycle_support import (
    MISSION_ID,
    TENANT,
    Studio,
)
from scenario_studio_application.tests.support import api_client

pytestmark = pytest.mark.unit


@pytest.fixture
def studio(tmp_path: Path) -> Studio:
    """A sandbox tested and evaluated build; the platform event store is a named double."""
    studio = Studio(tmp_path)
    _compose(studio, run_evidence=FakeEvidence(tenant_id=TENANT))
    studio.walk_to("SANDBOX_TESTED")
    return studio


def _compose(studio: Studio, **ports: Any) -> None:
    studio.ports = replace(studio.ports, **ports)
    studio.client = api_client(studio.ports)


def _body(studio: Studio, **overrides: Any) -> dict[str, Any]:
    body = {
        "job_id": studio.job_id(),
        "mission_id": MISSION_ID,
        "candidate_id": "candidate-1",
        "run_id": studio.run_id,
        "scenario_origin": "SYNTHETIC",
    }
    return {**body, **overrides}


def _report(studio: Studio) -> None:
    studio.on(
        "sfx.run_report",
        mission_id=MISSION_ID,
        candidate_id="candidate-1",
        blueprint_ref={
            "artifact_id": studio.blueprint["artifact_id"],
            "version": studio.blueprint["version"],
            "schema_id": "sfx.scenario_blueprint.v1",
            "canonical_digest": studio.blueprint["canonical_digest"],
        },
        run_id=studio.run_id,
    )


def _refused(studio: Studio, **overrides: Any) -> str:
    return studio.refused("sfx.export_package", scenario_id="ref1", **_body(studio, **overrides))


def test_the_exported_package_verifies_offline(studio: Studio, tmp_path: Path) -> None:
    _report(studio)

    exported = studio.on("sfx.export_package", **_body(studio))

    target = tmp_path / "package"
    for item in exported["files"]:
        path = target / item["path"]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(base64.b64decode(item["content_base64"], validate=True))
    checked = subprocess.run(
        [
            sys.executable,
            "-I",
            str(target / verify_bundle.VERIFIER),
            str(target),
            "--tenant",
            TENANT,
            "--digest",
            exported["digest"],
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert checked.returncode == 0, checked.stdout + checked.stderr
    assert exported["label"] == "NOT PRODUCTION"


def test_exporting_twice_gives_the_same_package_and_writes_nothing(studio: Studio) -> None:
    _report(studio)
    states = studio.states()

    assert studio.on("sfx.export_package", **_body(studio)) == studio.on("sfx.export_package", **_body(studio))
    assert studio.states() == states


def test_a_run_without_a_stored_report_is_not_exported(studio: Studio) -> None:
    assert _refused(studio) == "sfx.reporting.not_reported"


def test_a_scenario_declared_sealed_is_not_exported(studio: Studio) -> None:
    _report(studio)

    assert _refused(studio, scenario_origin="SEALED") == "sfx.reporting.sealed_content"


def test_content_equal_to_a_sealed_file_is_not_exported(studio: Studio) -> None:
    _report(studio)
    exported = studio.on("sfx.export_package", **_body(studio))
    file = next(item for item in exported["files"] if item["path"].startswith("package/"))
    sealed = verify_bundle.sha256(base64.b64decode(file["content_base64"]))
    _compose(studio, sealed_digests=frozenset({sealed}))

    assert _refused(studio) == "sfx.reporting.sealed_content"


def test_a_tree_changed_after_the_run_is_not_exported(studio: Studio) -> None:
    _report(studio)
    module = next(iter(studio.generated.rglob("*_agent.py")))
    module.write_bytes(module.read_bytes() + b"\n# changed\n")

    assert _refused(studio) == "sfx.reporting.package_tree"
