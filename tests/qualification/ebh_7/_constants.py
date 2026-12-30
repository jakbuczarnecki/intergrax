# © Artur Czarnecki. All rights reserved.

"""EBH-7 stage constants @ planning baseline."""

from __future__ import annotations

import json
from pathlib import Path

_MANIFEST_PATH = (
    Path(__file__).resolve().parents[3]
    / "docs/project/maintainers/qualification/ebh_7_p03_independent_replay/MANIFEST.json"
)
_MANIFEST = json.loads(_MANIFEST_PATH.read_text(encoding="utf-8"))

EBH7_PLANNING_BASELINE_SHA = "5df7018aa71f8107b07531c50507eada2cc76f86"
EBH7_AUTHORIZED_BASELINE_SHA = "81679e67225f42dfbc1c508516e19488b6fbf453"
# The two replay pins are data: a re-pin edits MANIFEST.json (and the ladder), never this file.
EBH7_TEST_EXECUTION_SHA: str = _MANIFEST["TEST_EXECUTION_SHA"]
EBH7_EVIDENCE_PUBLICATION_SHA: str = _MANIFEST["EVIDENCE_PUBLICATION_SHA"]
EBH7_INDEPENDENT_ACCEPTANCE_BASELINE_SHA = "dc18e36d971c93c8f631fbc86f73149d1b81b4d7"
EBH7_B5_TEST_EXECUTION_SHA = "4eb7eb1a89f82215d5356aa7d000198e432777b0"
EBH7_B5_REPLAY_HEAD_SHA = "210accb224aad276a472307c8fefe3798bd44f10"
EBH7_B5_GHA_RUN_ID = "41214574614"
EBH7_PARENT_REPLAY_ACCEPTANCE_SHA = "5a3a05347aaea93a8e4086fc90bc08e6d5eeaf92"
EBH7_REQUIREMENTS_TOTAL = 466
EBH7_TASKS_TOTAL = 92
# 238 at certification; +1 applications/legal_application/host/retention_wiring.py (T-IGX-218-A);
# +1 applications/local_workspace_application/tests/host/test_lkw_host_indexing_governance_wiring.py (ECS-S5-39-OPP):
# the wiring scan (discover_application_wiring_paths) has always counted *_wiring.py test files under
# applications/**, so a new such file raises the count; the scan itself is unchanged.
# +1 net in intergrax/integrations/registry/ composition roots, all inside G2 (AFS-W7-05-P269): added
# document_parser_settings_resolution, media_resolution, web_search_resolution; removed catalog_manifests,
# runtime_binding.
EBH7_MECHANISM_UNIQUE_COUNT = 241
EBH7_TENANT_E2E_COUNT = 26
EBH7_CROSS_DOMAIN_COUNT = 34
EBH7_RPL_MATRIX_ROWS = 56
