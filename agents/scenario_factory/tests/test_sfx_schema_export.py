# © Artur Czarnecki. All rights reserved.

"""Schema export: determinism, drift, design agreement and tier-boundary coverage."""

from __future__ import annotations

from pathlib import Path

import pytest
from tests.unit.architecture import test_tier_dependency_boundaries as tiers

from agents.scenario_factory.contracts import CONTRACTS
from agents.scenario_factory.contracts.schema_export import (
    DESIGN_DIFFERENCES,
    SCHEMA_CONTRACTS,
    SCHEMA_DIR,
    design_differences,
    drifted_schemas,
    export_schemas,
    render_schema,
    schema_file_name,
)

pytestmark = pytest.mark.unit

_DESIGN_DIR = tiers.REPO / "docs/project/maintainers/qualification/scenario_factory_x/design/schemas"


def test_committed_schemas_match_the_contracts() -> None:
    assert drifted_schemas(SCHEMA_DIR) == []


def test_export_is_deterministic(tmp_path: Path) -> None:
    export_schemas(tmp_path)

    assert drifted_schemas(tmp_path) == []
    for contract in SCHEMA_CONTRACTS:
        assert (tmp_path / schema_file_name(contract)).read_bytes() == render_schema(contract).encode("utf-8")


def test_drift_reports_stale_missing_and_unexpected_files(tmp_path: Path) -> None:
    stale, missing, *_ = export_schemas(tmp_path)
    stale.write_text("{}\n", encoding="utf-8")
    missing.unlink()
    (tmp_path / "sfx.unknown.v1.schema.json").write_text("{}\n", encoding="utf-8")

    assert drifted_schemas(tmp_path) == sorted([stale.name, missing.name, "sfx.unknown.v1.schema.json"])


def test_contracts_agree_with_the_accepted_design_schemas() -> None:
    assert design_differences(_DESIGN_DIR) == []
    # Release 2 SFP-S7-05 added one approval kind and SFP-S13-09 two optional members of a model use;
    # every other difference stays forbidden.
    model_use = "/properties/turns/items/properties/model_use/anyOf/0/properties"
    assert list(DESIGN_DIFFERENCES) == [
        ("sfx.scenario_approval_ref.v1", "/properties/approval_kind/enum"),
        ("sfx.discovery_record.v1", f"{model_use}/configuration_version"),
        ("sfx.discovery_record.v1", f"{model_use}/failure"),
        # Release 2 SFP-S8-01 added the optional scenario type to three records.
        ("sfx.business_scenario_specification.v1", "/properties/scenario_type"),
        ("sfx.scenario_blueprint.v1", "/properties/scenario_type"),
        ("sfx.scenario_test_plan.v1", "/properties/scenario_type"),
        # Release 2 SFP-S16-02 added the optional link declaration reference to the blueprint.
        ("sfx.scenario_blueprint.v1", "/properties/link_declaration_ref"),
    ]


def test_design_comparison_detects_a_difference(tmp_path: Path) -> None:
    for contract in CONTRACTS:
        name = schema_file_name(contract)
        text = (_DESIGN_DIR / name).read_text(encoding="utf-8")
        (tmp_path / name).write_text(
            text.replace('"additionalProperties": false', '"additionalProperties": true', 1),
            encoding="utf-8",
        )

    assert {schema_id for schema_id, _ in design_differences(tmp_path)} == {
        contract.SCHEMA_ID for contract in CONTRACTS
    }


def test_package_is_covered_by_the_tier_boundary_gate() -> None:
    assert "scenario_factory" in tiers._agent_dirs()
