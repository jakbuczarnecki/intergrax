# © Artur Czarnecki. All rights reserved.

"""ROADMAP-REPLAY-X closed-world constants @ AUDITED_HEAD."""

from __future__ import annotations

ROADMAP_REPLAY_X_AUDITED_HEAD = "5f54ba76d68e9065256ac4597bc8e8d9e012b6d2"
ROADMAP_REPLAY_X_INDEPENDENT_ACCEPTANCE_BASELINE_SHA = "5a3a05347aaea93a8e4086fc90bc08e6d5eeaf92"
B6_IMPLEMENTATION_SHA = "b7bf014ee03e32cd3510aa3a509eed6a25e750e2"
B6_LADDER_PUBLICATION_SHA = "5f54ba76d68e9065256ac4597bc8e8d9e012b6d2"
HISTORICAL_L2_TEST_EXECUTION_SHA = "22fbc0e837e819fe2a068295df5f527612dcf307"
DUP_X_ACCEPTANCE_SHA = "a7d83925b375b5f08eb0f175ced2c17fa026bba9"
# ECS-S2-03 re-pin. DUP_X_ACCEPTANCE_SHA stays the acceptance basis of the scoped dispositions. The
# "no unscoped production delta" gate counts from REPLAY_X_REPIN_BASE_SHA instead. The window between the
# last recorded replay head and the re-pin base was NOT replayed; it is inventoried in
# docs/project/maintainers/qualification/enterprise_campaign/ECS-S2-03/REPLAY_REPIN_WINDOW.json.
REPLAY_X_LAST_REPLAYED_HEAD_SHA = "4dc76c0eaf2375e617c9e5a3c3bb0c9a50556b15"
REPLAY_X_REPIN_BASE_SHA = "13923c024dcd4a1134cb003870c41fc598cb9dd8"

FRZ_ROW_COUNT = 225
FRZ_PASS_COUNT = 95
FRZ_OPEN_COUNT = 130

HISTORICAL_LEDGER_ROW_COUNT = 232
HISTORICAL_UNIQUE_STAGE_MIN = 225

NPSC_42_MODULE_PATHS: tuple[str, ...] = (
    "intergrax/applications/_shared/harness_host_runtime.py",
    "intergrax/applications/_shared/scenario_runtime_baseline.py",
    "intergrax/runtime/execution/application_host_orchestration_composition.py",
    "intergrax/runtime/execution/environment_host_task_execution.py",
    "intergrax/runtime/execution/environment_orchestration_materialization.py",
    "intergrax/runtime/execution/harness_host_internal_composition.py",
    "intergrax/runtime/execution/harness_host_orchestration_wiring.py",
    "intergrax/runtime/execution/harness_host_topology_submission_wiring.py",
    "intergrax/runtime/execution/host_orchestration_assembly_validation.py",
    "intergrax/runtime/execution/worker_host_task_execution_composition.py",
)

MANDATORY_QUAL_DOCS: tuple[str, ...] = (
    "docs/project/maintainers/qualification/ROADMAP_REPLAY_X_SHA_LADDER.md",
    "docs/project/maintainers/qualification/ROADMAP_REPLAY_X_FRZ_225_RECONCILIATION.md",
    "docs/project/maintainers/qualification/ROADMAP_REPLAY_X_HISTORICAL_STAGE_MATRIX.md",
    "docs/project/maintainers/qualification/ROADMAP_REPLAY_X_TASK_MATRIX.md",
    "docs/project/maintainers/qualification/ROADMAP_REPLAY_X_QUALIFICATION_MANIFEST.md",
    "docs/project/maintainers/qualification/ROADMAP_REPLAY_X_NPSC_4_2_REPLAY_DISPOSITION.md",
    "docs/project/maintainers/qualification/ROADMAP_REPLAY_X_C0_ROADMAP_DRIFT_AUDIT_RECORD.md",
    "docs/project/maintainers/qualification/ROADMAP_REPLAY_X_CLOSURE_MATRIX.md",
    "docs/project/maintainers/qualification/ROADMAP_REPLAY_X_PROTOCOL_03_INDEPENDENT_AUDIT_PACKAGE.md",
    "docs/project/maintainers/qualification/ROADMAP_REPLAY_X_PROTOCOL_03_INDEPENDENT_AUDIT_PASS_RECORD.md",
    "docs/project/maintainers/qualification/ROADMAP_REPLAY_X_OPERATOR_DECISION_REGISTER.md",
    "docs/project/maintainers/qualification/ROADMAP_REPLAY_X_OD_REPLAYX_08_CLOSURE_SIGNATURE_RECORD.md",
    "docs/project/maintainers/qualification/ROADMAP_REPLAY_X_ECAP_CURRENT_HEAD_AUDIT_REPORT.md",
    "docs/project/maintainers/qualification/ROADMAP_REPLAY_X_VBN_DELTA_RECONCILIATION.md",
    "docs/project/maintainers/qualification/ROADMAP_REPLAY_X_PARENT_IMPLEMENTATION_DOSSIER.md",
    "docs/project/maintainers/qualification/ROADMAP_REPLAY_X_PROD_QUAL_DRIFT_LOG.md",
    "docs/project/maintainers/qualification/ROADMAP_REPLAY_X_CLOSED_WORLD_INVENTORY.md",
    "docs/project/maintainers/qualification/ROADMAP_REPLAY_X_SECTION5_LEDGER_ROW_COUNT_RECONCILIATION.md",
    "docs/project/maintainers/qualification/ROADMAP_REPLAY_X_FRZ_PASS_IMPACT_MATRIX.md",
    "docs/project/maintainers/qualification/ROADMAP_REPLAY_X_VENDOR_BACKEND_DEPENDENCY_INVENTORY.md",
    "docs/project/maintainers/qualification/ROADMAP_REPLAY_X_CORE_HARDCODING_FINDINGS_REGISTER.md",
    "docs/project/maintainers/qualification/ROADMAP_REPLAY_X_CROSS_LAYER_REPLACEABILITY_MATRIX.md",
    "docs/project/maintainers/qualification/ROADMAP_REPLAY_X_ALLOWED_FIXED_SUBSTRATE_DECISIONS.md",
    "docs/project/maintainers/qualification/ROADMAP_REPLAY_X_VENDOR_SELECTION_REACHABILITY_EVIDENCE.md",
    "docs/project/maintainers/qualification/ROADMAP_REPLAY_X_ALTERNATIVE_BACKEND_BEHAVIORAL_PROOF.md",
    "docs/project/maintainers/qualification/ROADMAP_REPLAY_X_CURRENT_HEAD_VENDOR_NEUTRALITY_AUDIT.md",
)
