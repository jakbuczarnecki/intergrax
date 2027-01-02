# © Artur Czarnecki. All rights reserved.

"""COMPAT-X semantic owner matrix (mechanical current-HEAD evidence)."""

from __future__ import annotations

from pathlib import Path
from typing import Final

from tests.qualification.compat_x._compat_x_types import (
    POLICY_ONLY_DOMAIN_COMPOSITION_OWNER,
    CompatOwnerMatrixRow,
    OwnerResponsibilityState,
)

_REPO_ROOT = Path(__file__).resolve().parents[3]

COMPAT_X_OWNER_MATRIX: Final[tuple[CompatOwnerMatrixRow, ...]] = (
    CompatOwnerMatrixRow(
        concern="public_contract_identity_version",
        responsibility_state=OwnerResponsibilityState.CURRENT_CONFIRMED_OWNER,
        semantic_owner_path="intergrax/contracts/migrations/registry.py",
        composition_owner_path="intergrax/contracts/migrations/registry.py",
        evidence_paths=(
            "intergrax/contracts/migrations/registry.py",
            "tests/qualification/compat_x/test_compat_x_inventory_gates.py",
        ),
    ),
    CompatOwnerMatrixRow(
        concern="runtime_schema_registry",
        responsibility_state=OwnerResponsibilityState.CURRENT_CONFIRMED_OWNER,
        semantic_owner_path="intergrax/runtime/schema/registry.py",
        composition_owner_path="intergrax/runtime/schema/registry.py",
        evidence_paths=("intergrax/runtime/schema/registry.py",),
    ),
    CompatOwnerMatrixRow(
        concern="persisted_schema_migration",
        responsibility_state=OwnerResponsibilityState.FRAGMENTED_UNOWNED,
        semantic_owner_path="FRAGMENTED \u2014 contracts registry vs runtime local migrations",
        composition_owner_path="intergrax/runtime/schema/registry.py",
        evidence_paths=(
            "intergrax/contracts/migrations/registry.py",
            "intergrax/runtime/observability/causal_evidence_index.py",
            "intergrax/runtime/diagnostics/problem_occurrence_migration.py",
        ),
    ),
    CompatOwnerMatrixRow(
        concern="versioning_policy",
        responsibility_state=OwnerResponsibilityState.CURRENT_CONFIRMED_OWNER,
        semantic_owner_path="docs/project/capabilities/architecture/COMPAT_X_CONTRACT_SCHEMA_EVOLUTION.md",
        composition_owner_path="tests/qualification/compat_x",
        evidence_paths=(
            "docs/project/capabilities/architecture/COMPAT_X_CONTRACT_SCHEMA_EVOLUTION.md",
            "tests/qualification/compat_x/_compat_x_versioning_classification.py",
            "tests/qualification/compat_x/_compat_x_versioning_gates.py",
            "tests/qualification/compat_x/test_compat_x_versioning_r1_gates.py",
        ),
    ),
    CompatOwnerMatrixRow(
        concern="event_schema_evolution",
        responsibility_state=OwnerResponsibilityState.CANDIDATE_OWNER_REMEDIATION_REQUIRED,
        semantic_owner_path="intergrax/runtime/events/payload_registry.py",
        composition_owner_path="intergrax/runtime/events/event_kind_registry.py",
        evidence_paths=(
            "intergrax/runtime/events/payload_registry.py",
            "intergrax/runtime/events/spine_payload_codec.py",
        ),
    ),
    CompatOwnerMatrixRow(
        concern="event_evolution_policy",
        responsibility_state=OwnerResponsibilityState.FRAGMENTED_UNOWNED,
        semantic_owner_path="FRAGMENTED \u2014 payload registry without evolution policy",
        composition_owner_path="UNOWNED \u2014 COMPAT-X-R3",
        evidence_paths=("intergrax/runtime/events/payload_registry.py",),
    ),
    CompatOwnerMatrixRow(
        concern="platform_plugin_manifest_compatibility",
        responsibility_state=OwnerResponsibilityState.CURRENT_CONFIRMED_OWNER,
        semantic_owner_path="intergrax/core/plugins/package_contract.py",
        composition_owner_path="intergrax/core/distribution/platform_compatibility.py",
        evidence_paths=(
            "intergrax/core/plugins/package_contract.py",
            "intergrax/core/distribution/platform_compatibility.py",
            "intergrax/core/plugins/platform_semantics.py",
        ),
    ),
    CompatOwnerMatrixRow(
        concern="provider_contract_compatibility",
        responsibility_state=OwnerResponsibilityState.CURRENT_CONFIRMED_OWNER,
        semantic_owner_path="intergrax/integrations/registry/contract_spec.py",
        composition_owner_path="intergrax/integrations/registry/catalog.py",
        evidence_paths=(
            "intergrax/integrations/registry/contract_spec.py",
            "intergrax/integrations/registry/catalog.py",
            "intergrax/runtime/integrations/registry_v2.py",
        ),
    ),
    CompatOwnerMatrixRow(
        concern="plugin_provider_compatibility_policy",
        responsibility_state=OwnerResponsibilityState.CURRENT_CONFIRMED_OWNER,
        semantic_owner_path="docs/project/capabilities/architecture/COMPAT_X_CONTRACT_SCHEMA_EVOLUTION.md",
        composition_owner_path=POLICY_ONLY_DOMAIN_COMPOSITION_OWNER,
        evidence_paths=(
            "docs/project/capabilities/architecture/COMPAT_X_CONTRACT_SCHEMA_EVOLUTION.md",
            "tests/qualification/compat_x/_compat_x_plugin_provider_r4_inventory.py",
            "tests/qualification/compat_x/test_compat_x_plugin_provider_r4_gates.py",
        ),
    ),
    CompatOwnerMatrixRow(
        concern="external_contract_semantic_assessment",
        responsibility_state=OwnerResponsibilityState.CURRENT_CONFIRMED_OWNER,
        semantic_owner_path="intergrax/integrations/contracts/external_contract_compatibility.py",
        composition_owner_path="intergrax/integrations/external_contract_compatibility_extensions.py",
        evidence_paths=(
            "intergrax/integrations/contracts/external_contract_compatibility.py",
            "intergrax/integrations/external_contract_compatibility_extensions.py",
            "intergrax/integrations/external_contract_compatibility_service.py",
            "tests/qualification/external_contract_compatibility/test_external_contract_compatibility_certification.py",
        ),
    ),
    CompatOwnerMatrixRow(
        concern="deprecation_removal",
        responsibility_state=OwnerResponsibilityState.CURRENT_CONFIRMED_OWNER,
        semantic_owner_path="docs/project/capabilities/architecture/COMPAT_X_CONTRACT_SCHEMA_EVOLUTION.md",
        composition_owner_path=POLICY_ONLY_DOMAIN_COMPOSITION_OWNER,
        evidence_paths=(
            "docs/project/capabilities/architecture/COMPAT_X_CONTRACT_SCHEMA_EVOLUTION.md",
            "tests/qualification/compat_x/_compat_x_deprecation_r5_inventory.py",
            "tests/qualification/compat_x/test_compat_x_deprecation_r5_p0_gates.py",
        ),
    ),
    CompatOwnerMatrixRow(
        concern="compatibility_adapters",
        responsibility_state=OwnerResponsibilityState.CURRENT_CONFIRMED_OWNER,
        semantic_owner_path="intergrax/compat/langchain/documents.py",
        composition_owner_path="intergrax/compat/langchain/documents.py",
        evidence_paths=("intergrax/compat/langchain/documents.py",),
    ),
)


def owner_matrix_paths_exist() -> tuple[str, ...]:
    missing: list[str] = []
    for row in COMPAT_X_OWNER_MATRIX:
        for rel in row.evidence_paths:
            if rel.startswith("tests/") or rel.startswith("UNOWNED") or rel.startswith("FRAGMENTED"):
                continue
            if not (_REPO_ROOT / rel).is_file():
                missing.append(rel)
        for rel in (row.semantic_owner_path, row.composition_owner_path):
            if rel.startswith(("UNOWNED", "FRAGMENTED", "tests/", "N/A")):
                continue
            path = _REPO_ROOT / rel
            if path.is_file():
                continue
            if path.is_dir():
                continue
            missing.append(rel)
    return tuple(missing)
