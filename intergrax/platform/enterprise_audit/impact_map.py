# © Artur Czarnecki. All rights reserved.

"""CHANGED-SINCE SSOT path → check_id impact map (C024/C029/C072)."""

from __future__ import annotations

import json
from importlib import resources
from pathlib import Path

from intergrax.platform.enterprise_audit.contracts import ManifestCheck

_IMPACT_RESOURCE = "changed_since_impact_map.v1.json"

_FAIL_CLOSED_PREFIXES = (
    "intergrax/platform/enterprise_audit/",
    "scripts/enterprise_audit/",
)

# CHANGED-SINCE default-deny (T-IGX-043-I, DP-66): a changed path under one of these prefixes must be classified,
# i.e. covered by a manifest entrypoint, by a map prefix that names at least one manifest check id, or by a rule of
# ``NO_CHECK_REQUIRED_RULES``. Anything else selects the FULL check set. This is a copy of ``PRODUCT_PATH_PREFIXES`` in
# ``scripts/governance/iiac_common.py`` (Tier-0 cannot import ``scripts/``); a parity test ties the two tuples.
PRODUCT_ESCALATION_PREFIXES: tuple[str, ...] = ("intergrax/", "agents/", "applications/")

# Path prefixes that need no check (documentation-like files inside the product tree). Empty by default: every
# exemption is an explicit, reviewed decision (OPEN_QUESTIONS Q-WD-03).
NO_CHECK_REQUIRED_RULES: tuple[str, ...] = ()


# ebh_2i contract surface purity + ebh_2a public contract boundary + immutable security audit trail script.
_APPLICATION_CHECK_IDS: tuple[str, ...] = (
    "ENT-A-BND-01",
    "ENT-A-CTR-01",
    "ENT-A-CTR-02",
    "ENT-A-CTR-03",
    "ENT-A-TYP-01",
    "ENT-A-SEC-01",
    "ENT-A-SEC-02",
    "VBN-CONTRACT-LEAKAGE",
)


# PDC product-domain prefix -> existing manifest check ids (B-P6-G, T-IGX-036-V). Longest prefix wins, so a more
# specific prefix repeats the ids of its parent area. Every id exists in the shipped manifest (91 checks); each
# rule names the entrypoint that already exercises the area.
PDC_DOMAIN_IMPACT_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    # ebh_3 dependency ownership gate + ebh_5 factory/plugin one-pass + hardening_3 layer boundary gate.
    (
        "intergrax/agent_distribution",
        (
            "ENT-A-BND-01",
            "ENT-A-OWN-01",
            "ENT-A-OWN-02",
            "ENT-A-OWN-03",
            "ENT-A-PLG-01",
            "ENT-A-PLG-02",
            "ENT-A-PLG-03",
        ),
    ),
    ("intergrax/applications", _APPLICATION_CHECK_IDS),
    # Application composition modules that AFS-W3G-09 moved out of intergrax/applications keep its ids.
    ("intergrax/application_runtime_graph.py", _APPLICATION_CHECK_IDS),
    ("intergrax/http_auth", _APPLICATION_CHECK_IDS),
    # state_x durable-state gates (content storage) + ebh_3 dependency ownership gate.
    ("intergrax/collaborative_work", ("ENT-A-OWN-01", "ENT-A-STA-01", "ENT-A-STA-02")),
    # tenant_x r4 context cross-tenant, context view mismatch and context-llm adversarial probes.
    ("intergrax/context", ("ENT-A-BND-01", "TEN-STATE", "TEN-ASYNC", "TEN-CROSS-TENANT")),
    # hardening_3 layer boundary gate + ebh_2i contract surface purity + ebh_2a public contract boundary.
    (
        "intergrax/contracts",
        ("ENT-A-BND-01", "ENT-A-BND-02", "ENT-A-CTR-01", "ENT-A-CTR-02", "ENT-A-CTR-03", "ENT-A-TYP-01"),
    ),
    # factory/plugin one-pass + immutable security audit trail script + config_x/tenant_x credential gates.
    (
        "intergrax/core",
        (
            "ENT-A-PLG-01",
            "ENT-A-PLG-02",
            "ENT-A-PLG-03",
            "ENT-A-SEC-01",
            "ENT-A-SEC-02",
            "TEN-CONFIG",
            "TEN-CREDENTIALS",
            "VBN-CORE-HARDCODING",
        ),
    ),
    # ebh_3 dependency ownership + ebh_2i contract surface purity + ebh_2a public contract boundary.
    ("intergrax/eval", ("ENT-A-OWN-01", "ENT-A-CTR-01", "ENT-A-TYP-01")),
    # harness_01 tool budget and zero-bypass gates classify intergrax/experiments (TOOLING_INTERNAL Nexus importers).
    ("intergrax/experiments/workflow.py", ("ENT-A-REL-02", "ENT-A-REL-03")),
    # Wave 06 PDC-touched experiment modules (exact-file; no package prefix under experiments/).
    ("intergrax/experiments/models.py", ("ENT-A-REL-02", "ENT-A-REL-03")),
    ("intergrax/experiments/persistence_contract.py", ("ENT-A-REL-02", "ENT-A-REL-03")),
    ("intergrax/experiments/store.py", ("ENT-A-REL-02", "ENT-A-REL-03")),
    ("intergrax/compat/langchain/documents.py", ("ENT-A-CTR-01", "ENT-A-CTR-02", "ENT-A-CTR-03")),
    # ee_a1 execution engine ownership + harness_w5 observability transport gate + layer boundary gate.
    (
        "intergrax/hosting",
        (
            "ENT-A-BND-01",
            "ENT-A-OWN-01",
            "ENT-A-EXE-01",
            "ENT-A-EXE-02",
            "ENT-A-EXE-03",
            "ENT-A-OBS-01",
            "ENT-A-OBS-02",
        ),
    ),
    # The marketplace gap acquisition strategy is a UCA plugin replaceable through MarketplaceGapAcquisitionPort. The
    # ebh_5 factory/plugin one-pass entrypoint proves it on the real class with a deterministic port: registry and
    # service dispatch, supports(), fail-closed identity checks and one mapping decision per port outcome.
    (
        "intergrax/marketplace/acquisition/uca_acquisition_strategy.py",
        ("ENT-A-PLG-01", "ENT-A-PLG-02", "ENT-A-PLG-03"),
    ),
    # ebh_5 replaceability matrix + tenant_x provider resolver mismatch probe + factory/plugin one-pass.
    ("intergrax/integrations", ("ENT-A-PLG-01", "TEN-PROVIDER", "VBN-REPLACEABILITY-MATRIX", "VBN-SILENT-FALLBACK")),
    # ebh_5 replaceability matrix + config_x shadow-selection gate + ebh_2i contract purity + tenant provider.
    (
        "intergrax/llm_adapters",
        (
            "ENT-A-CTR-01",
            "ENT-A-TYP-01",
            "ENT-A-PLG-01",
            "TEN-PROVIDER",
            "VBN-CONTRACT-LEAKAGE",
            "VBN-REPLACEABILITY-MATRIX",
            "VBN-SHADOW-SELECTION",
            "VBN-SILENT-FALLBACK",
        ),
    ),
    # state_x p0/r3 durable-state gates + tenant_x r4 state probe.
    ("intergrax/memory", ("ENT-A-STA-01", "ENT-A-STA-02", "ENT-A-STA-03", "TEN-STATE")),
    # state_x r3 redelivery/corrupt-state/same-run-id gates + tenant_x r4 async-queue and vendor-queue probes.
    (
        "intergrax/queueing",
        ("ENT-A-STA-03", "ENT-A-REC-01", "ENT-A-REC-02", "ENT-A-REC-03", "TEN-ASYNC", "TEN-RECOVERY"),
    ),
    # tenant_x r4 cross-tenant/state probes + ebh_2i contract surface purity + contract-leakage gate.
    ("intergrax/rag", ("ENT-A-CTR-01", "TEN-STATE", "TEN-CROSS-TENANT", "VBN-CONTRACT-LEAKAGE")),
    # gov_x2 governance catalog and proof-node gates + ebh_3 dependency ownership gate.
    ("intergrax/runtime/agent_governance", ("ENT-A-OWN-01", "ENT-A-GOV-01", "ENT-A-GOV-02", "ENT-A-GOV-03")),
    # hardening_3 layer boundary + ee_a1 execution engine ownership + ebh_3 ownership + gov_x2 governance gates.
    (
        "intergrax/runtime/architecture",
        (
            "ENT-A-BND-01",
            "ENT-A-BND-02",
            "ENT-A-OWN-01",
            "ENT-A-OWN-02",
            "ENT-A-OWN-03",
            "ENT-A-EXE-01",
            "ENT-A-EXE-02",
            "ENT-A-EXE-03",
            "ENT-A-GOV-01",
        ),
    ),
    # immutable security audit trail script + tenant_x r4 functional-evidence tenant probe.
    ("intergrax/runtime/attestation", ("ENT-A-SEC-01", "ENT-A-SEC-02", "TEN-EVIDENCE")),
    # tenant_x r4 functional-evidence tenant probe + ebh_2i contract surface purity.
    ("intergrax/runtime/evidence", ("ENT-A-CTR-01", "TEN-EVIDENCE")),
    # ee_a1 execution engine ownership + harness_w4 production tool boundedness + trace_x recorder tenant gate.
    (
        "intergrax/runtime/execution",
        ("ENT-A-EXE-01", "ENT-A-EXE-02", "ENT-A-EXE-03", "ENT-A-REL-01", "ENT-A-OBS-03", "TEN-TRACE"),
    ),
    # immutable security audit trail script + tenant_x r4 functional-evidence tenant probe.
    ("intergrax/runtime/execution_evidence", ("ENT-A-SEC-01", "ENT-A-SEC-02", "TEN-EVIDENCE")),
    # harness_w5 typed observability transport gate + ebh_5 observability/ops coupling gate.
    ("intergrax/runtime/integrations", ("ENT-A-OBS-01", "ENT-A-OBS-02", "VBN-OBS-OPS-COUPLING")),
    # ee_a1 execution engine ownership + harness_w4 tool boundedness + tenant provider probe + trace_x recorder.
    ("intergrax/runtime/llm", ("ENT-A-EXE-01", "ENT-A-EXE-02", "ENT-A-REL-01", "TEN-PROVIDER", "TEN-TRACE")),
    # state_x durable attempt-lifecycle/terminal state (p0 inventory, r3 corrupt-state fail-closed gate) + the tenant_x
    # r4 background-identity probe that already covers the sibling background_execution bootstrap/identity modules.
    (
        "intergrax/runtime/background_execution/admission_wiring.py",
        ("ENT-A-STA-01", "ENT-A-REC-03", "TEN-AUTHORITY"),
    ),
    # state_x classifies this durable evidence projection explicitly (non-authoritative projection) in its inventory.
    (
        "intergrax/runtime/governance/governance_evidence_persistence.py",
        ("ENT-A-STA-01", "ENT-A-STA-02", "ENT-A-REC-03"),
    ),
    # harness_w4 tool boundedness + state_x r3 redelivery gate + tenant_x r4 async/background-identity probes.
    (
        "intergrax/runtime/long_running",
        ("ENT-A-EXE-01", "ENT-A-REL-01", "ENT-A-REC-02", "TEN-ASYNC", "TEN-AUTHORITY", "TEN-RECOVERY"),
    ),
    # state_x durable-state gates + tenant_x r4 state and functional-evidence probes (artifact store).
    (
        "intergrax/runtime/nexus/artifacts",
        ("ENT-A-STA-01", "ENT-A-STA-02", "ENT-A-STA-03", "ENT-A-REC-03", "TEN-EVIDENCE", "TEN-STATE"),
    ),
    # tenant_x r4 context cross-tenant, context view mismatch and context-llm probes.
    ("intergrax/runtime/nexus/context", ("ENT-A-BND-01", "TEN-STATE", "TEN-ASYNC", "TEN-CROSS-TENANT")),
    # ee_a1 execution engine ownership certification + state_x projections gate.
    ("intergrax/runtime/nexus/engine", ("ENT-A-EXE-01", "ENT-A-EXE-02", "ENT-A-EXE-03", "ENT-A-STA-02")),
    # ee_a1 execution engine ownership certification + harness_01 tool budget gate.
    ("intergrax/runtime/nexus/orchestration", ("ENT-A-EXE-01", "ENT-A-EXE-02", "ENT-A-EXE-03", "ENT-A-REL-02")),
    # harness_w4 production tool boundedness + harness_01 tool budget and zero-bypass gates.
    ("intergrax/runtime/nexus/tools", ("ENT-A-REL-01", "ENT-A-REL-02", "ENT-A-REL-03")),
    # harness_w5 observability transport gate + trace_x recorder tenant gate.
    ("intergrax/runtime/nexus/tracing", ("ENT-A-OBS-01", "ENT-A-OBS-02", "ENT-A-OBS-03", "TEN-TRACE")),
    # harness_w5 typed observability transport gate + trace_x recorder tenant gate + obs/ops coupling gate.
    (
        "intergrax/runtime/observability",
        ("ENT-A-OBS-01", "ENT-A-OBS-02", "ENT-A-OBS-03", "TEN-TRACE", "VBN-OBS-OPS-COUPLING"),
    ),
    # state_x durable-state and corrupt-state gates + ebh_5 sqlite-effective gate.
    (
        "intergrax/runtime/persistence",
        ("ENT-A-STA-01", "ENT-A-STA-03", "ENT-A-REC-01", "ENT-A-REC-03", "TEN-STATE", "VBN-SQLITE-EFFECTIVE"),
    ),
    # No manifest check runs the pre-context policy audit (the IDEAL-L3 gate scripts and a pinned test do); the
    # nearest manifest gates are the gov_x2 governance catalog and proof-node gates.
    ("intergrax/runtime/policy/pre_context_policy_audit.py", ("ENT-A-GOV-01", "ENT-A-GOV-02", "ENT-A-GOV-03")),
    # gov_x2 catalog invariants "Fresh authorization immediately before meaningful side effect" and "Missing HITL
    # material cannot become approval" are proved by the gov_x2 catalog and proof-node gates.
    (
        "intergrax/runtime/policy/meaningful_side_effect_authorization.py",
        ("ENT-A-GOV-01", "ENT-A-GOV-02", "ENT-A-GOV-03"),
    ),
    ("intergrax/runtime/policy/mse_hitl_effect_gate.py", ("ENT-A-GOV-01", "ENT-A-GOV-02", "ENT-A-GOV-03")),
    # ebh_3 dependency ownership gate + factory/plugin one-pass + config_x shadow-selection gate.
    (
        "intergrax/runtime/registry",
        ("ENT-A-OWN-01", "ENT-A-OWN-02", "ENT-A-OWN-03", "ENT-A-PLG-01", "VBN-SHADOW-SELECTION"),
    ),
    # trace_x recorder tenant gate + state_x redelivery gate (replay models/engine).
    ("intergrax/runtime/replay", ("ENT-A-OBS-03", "ENT-A-REC-02", "ENT-A-STA-01", "TEN-TRACE")),
    # immutable security audit trail script + report redaction test + tenant_x credential/authority probes.
    (
        "intergrax/runtime/security",
        ("ENT-A-SEC-01", "ENT-A-SEC-02", "ENT-A-SEC-03", "TEN-AUTHORITY", "TEN-CREDENTIALS"),
    ),
    # ee_a1 execution engine ownership + tenant_x r4 async and background-identity probes.
    ("intergrax/runtime/task", ("ENT-A-EXE-01", "ENT-A-EXE-02", "TEN-ASYNC", "TEN-AUTHORITY")),
    # ebh_5 replaceability matrix + inventory drift + behavioral reachability gates.
    ("intergrax/runtime/vendor_knowledge", ("VBN-INVENTORY-DRIFT", "VBN-REACHABILITY", "VBN-REPLACEABILITY-MATRIX")),
    # factory/plugin one-pass + ebh_3 dependency ownership gate.
    ("intergrax/skills", ("ENT-A-OWN-01", "ENT-A-PLG-01", "ENT-A-PLG-02", "ENT-A-PLG-03")),
    # Entered the PDC wave diff through ECS-S5-42-P28 (#1943). The state_x family inventory lists it as a production
    # path of the idempotency state family, which the state_x p0 baseline gates read.
    ("intergrax/runtime/tools/in_memory_idempotency_store.py", ("ENT-A-STA-01", "ENT-A-STA-02")),
    # AFS-W7-05: modules the PDC wave diff touched that no check named. Each maps to the gates that exercise its
    # domain: ee_a1 execution engine ownership + harness_w4 tool boundedness for the stage loop and the codecraft
    # orchestrator.
    ("intergrax/autonomous_work/work_stage_capability_loop.py", ("ENT-A-EXE-01", "ENT-A-EXE-02", "ENT-A-REL-01")),
    ("intergrax/runtime/codecraft/orchestrator.py", ("ENT-A-EXE-01", "ENT-A-EXE-02", "ENT-A-EXE-03")),
    # harness_w5 typed observability transport gate + tenant_x r4 functional-evidence probe (failure evidence).
    (
        "intergrax/runtime/diagnostics/diagnostic_subsystem_failure_evidence.py",
        ("ENT-A-OBS-01", "ENT-A-OBS-02", "TEN-EVIDENCE"),
    ),
    # harness_w4 tool boundedness + harness_01 tool budget and zero-bypass gates (tool hooks, middleware).
    ("intergrax/runtime/hooks/tool_hooks.py", ("ENT-A-REL-01", "ENT-A-REL-02", "ENT-A-REL-03")),
    ("intergrax/runtime/middleware/pipeline.py", ("ENT-A-REL-01", "ENT-A-REL-02", "ENT-A-REL-03")),
    # gov_x2 governance catalog and proof-node gates (declarative policy enforcement and its authorization errors).
    ("intergrax/runtime/policy/declarative_enforcer.py", ("ENT-A-GOV-01", "ENT-A-GOV-02", "ENT-A-GOV-03")),
    ("intergrax/runtime/policy/side_effect_authorization_errors.py", ("ENT-A-GOV-01", "ENT-A-GOV-02", "ENT-A-GOV-03")),
    # state_x idempotency state family (p0 inventory) + state_x r3 redelivery gate for the claim heartbeat.
    ("intergrax/runtime/tools/idempotency_pre_effect_coordinator.py", ("ENT-A-STA-01", "ENT-A-STA-02")),
    ("intergrax/runtime/tools/ledger_claim_heartbeat.py", ("ENT-A-STA-01", "ENT-A-STA-02", "ENT-A-REC-02")),
    # ee_a1 execution ownership + state_x durable-state gate + tenant_x r4 state probe (shadow workspace).
    ("intergrax/runtime/workspace/shadow_workspace.py", ("ENT-A-EXE-01", "ENT-A-STA-01", "TEN-STATE")),
    # immutable security audit trail script + report redaction test (path containment helper).
    ("intergrax/utils/contained_path.py", ("ENT-A-SEC-01", "ENT-A-SEC-02", "ENT-A-SEC-03")),
    # AFS-W7-05 (P17): the state_x r3 proof module runs the CodeCraft session-ownership qualification tests.
    ("intergrax/runtime/codecraft/ownership.py", ("ENT-A-STA-03",)),
    # The CodeCraft provider of ephemeral capability execution drives the orchestrator: same ids as the orchestrator.
    (
        "intergrax/runtime/codecraft/autonomous_work_adapter.py",
        ("ENT-A-EXE-01", "ENT-A-EXE-02", "ENT-A-EXE-03"),
    ),
    # Lifecycle manager of the shadow workspaces: same domain and ids as shadow_workspace.py.
    ("intergrax/runtime/workspace/manager.py", ("ENT-A-EXE-01", "ENT-A-STA-01", "TEN-STATE")),
    # The config_x remediation gates mount the canonical harness task routes, which register this refusal handler.
    ("intergrax/fastapi_core/errors/untrusted_task_state.py", ("ENT-A-VBN-03",)),
    # Removed path: the composition moved to intergrax/runtime/execution and keeps the ids of that area.
    (
        "intergrax/autonomous_work/worker_recovery_governed_fulfillment_composition.py",
        ("ENT-A-EXE-01", "ENT-A-EXE-02", "ENT-A-EXE-03", "ENT-A-REL-01", "ENT-A-OBS-03", "TEN-TRACE"),
    ),
    # harness_w4 production tool boundedness + harness_01 budget gates + tenant_x r4 cross-tenant probe.
    (
        "intergrax/tools",
        ("ENT-A-REL-01", "ENT-A-REL-02", "ENT-A-REL-03", "TEN-CROSS-TENANT", "VBN-REPLACEABILITY-MATRIX"),
    ),
)


# Tier-3 root ``applications/`` prefix -> existing manifest check ids (B-P6-J, T-IGX-040-A). Kept apart from
# ``PDC_DOMAIN_IMPACT_RULES`` because that table holds ``intergrax/`` prefixes only. The root ``applications`` is
# not ``intergrax/applications``: longest prefix wins, so this rule matches paths under ``applications/`` only. It
# repeats the ids of the ``intergrax/applications`` rule (ebh_2i contract surface purity, ebh_2a public contract
# boundary, hardening_3 layer boundary gate, immutable security audit trail script); every id exists in the manifest.
PDC_TIER3_ROOT_IMPACT_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "applications",
        (
            "ENT-A-BND-01",
            "ENT-A-CTR-01",
            "ENT-A-CTR-02",
            "ENT-A-CTR-03",
            "ENT-A-TYP-01",
            "ENT-A-SEC-01",
            "ENT-A-SEC-02",
            "VBN-CONTRACT-LEAKAGE",
        ),
    ),
)


# evol_x test-support tree (EQOA-A6-003, X-A6-003): the eight files the dossier names (``_constants.py``,
# ``conftest.py``, six ``adapters/*``) and the rest of the tree are not entrypoints, so the generator never mapped
# them. They support the EVOL-X gates under ``tests/qualification/evol_x/gates``; each prefix therefore carries the
# five ids the shipped map already attaches to that ``gates`` directory. Kept apart from ``PDC_DOMAIN_IMPACT_RULES``,
# whose test requires ``intergrax/`` prefixes.
_EVOL_X_TREE_CHECK_IDS: tuple[str, ...] = (
    "ENT-A-EVOL-01",
    "ENT-A-EVOL-02",
    "ENT-A-EVOL-03",
    "ENT-A-INV-01",
    "ENT-A-REG-02",
)
EVOL_X_TREE_IMPACT_RULES: tuple[tuple[str, tuple[str, ...]], ...] = tuple(
    (f"tests/qualification/evol_x/{name}", _EVOL_X_TREE_CHECK_IDS)
    for name in ("_constants.py", "adapters", "conftest.py", "data", "experiments", "frz", "metrics")
)


# Engine files that T-IGX-043-I changes and that had no map entry: the three pinned PDC wave-diff tests require every
# touched product module to map to a check, and the engine tree is fail-closed. The FRZ coverage digest module and its
# schema are exercised by the FRZ coverage matrix test behind ``ENT-A-INV-02``.
ENGINE_TREE_IMPACT_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("intergrax/platform/enterprise_audit/data/schemas/frz_coverage.v1.schema.json", ("ENT-A-INV-02",)),
    (
        "intergrax/platform/enterprise_audit/digests.py",
        (
            "ENT-A-INV-02",
            "ENT-A-AUD-01",
            "ENT-A-CTL-01",
            "ENT-A-DEBT-01",
            "ENT-A-FRZ-01",
            "ENT-A-HRN-01",
            "ENT-A-TRC-01",
        ),
    ),
    ("intergrax/platform/enterprise_audit/manifest.py", ("ENT-A-INV-02",)),
)


# Wave-diff mapping (plan 3.6): product packages touched since the PDC baseline that no existing rule covers. The three
# pinned PDC wave-diff tests require every touched product module to map to a check. Until the owner supplies narrower
# ids each group maps to EVERY manifest check (explicit FULL): the generator attaches all manifest check ids. One entry
# per touched package group; re-derive the list at the integrated wave head.
WAVE_DIFF_FULL_IMPACT_PREFIXES: tuple[str, ...] = (
    # Slice 1 — remediation-wave groups touched on `development` since PDC baseline (no domain rule).
    "intergrax/debug",
    "intergrax/lab",
    "intergrax/model_inference",
    "intergrax/runtime/interactions",
    "intergrax/runtime/notifications",
    # Slice 2 — train-parity wave head + KNOWN_RED residuals (background_tasks, sandbox); manifest Part E BLOCKED.
    "agents/local_search",  # PT-WA: local search agent steps
    "agents/tool_selection_qualifier",  # PT-WA: tool selection qualifier agent
    "agents/web_search_qualifier",  # PT-WA: web search qualifier agent
    "agents/model_routing_qualifier",  # RW-RUNTIME (PR #670): model routing qualification types
    "intergrax/agents/readiness",  # touched since the PDC baseline: readiness scoreboard
    "intergrax/runtime/wiring",  # touched since the PDC baseline: LLM resolver wiring
    "intergrax/distributed",  # PT-FC4: key-value store durability attestation
    "intergrax/multimedia",  # RW-RUNTIME (PR #670): images loader
    "intergrax/background_tasks",
    "intergrax/runtime/sandbox",
    # Slice 3 (043-M Part E): PDC-touched residuals — FULL impact (all manifest ids per prefix).
    "agents/boundary_demo",
    "agents/external_contractor_adapter",
    "agents/lab",
    "agents/organization_worker",
    "intergrax/agents",
    "intergrax/harness",
    "intergrax/runtime/capacity",
    "intergrax/runtime/events",
    "intergrax/runtime/human",
    "intergrax/runtime/nexus",
    "intergrax/runtime/task_memory",
    "intergrax/scaffold",
    # Slice 4 (Wave 06): Campaign B compat tree touched since PDC baseline (FULL per prefix).
    "intergrax/compat",
    # Slice 5 (Part E / T-IGX-043-M): intergrax/globals touched on development (Wave 06 AUTH-03 / T-IGX-066-B).
    "intergrax/globals",
    # Slice 6 (T-IGX-043-M Part E / EC-W3-09): exact paths — FULL manifest check escalation.
    "intergrax/prompts/registry/pin_config.py",
    "intergrax/prompts/registry/yaml_registry.py",
    "intergrax/runtime/enterprise_reliability/default_provider_invocation_recovery_policy.py",
    # PDC wave-diff residual — exact file (EQOA / T-IGX-097-A lifecycle); no fastapi_core package prefix.
    "intergrax/fastapi_core/app_factory.py",
    # PDC wave-diff residual — exact file (T-IGX-078-C); no intergrax/runtime package prefix.
    "intergrax/runtime/decision_exposure_mapping.py",
    # Slice 7 (T-IGX-093-C / AHE-ACC-01-PDC-IMPACT-01): integration wave residuals — FULL per prefix.
    "intergrax/runtime/adaptive/agent_design_search",
    # Slice 8 (T-IGX-043-I, mandate M-002): PDC wave-diff residuals - exact files only, no package prefix.
    "intergrax/llm/messages.py",
    "intergrax/runtime/governance/governance_policy_decision_evidence_recording.py",
    "intergrax/runtime/governance/production_governance_composition.py",
    "intergrax/runtime/governance/sqlite_execution_metrics_store.py",
    "intergrax/runtime/policy/runtime_policy_engine.py",
    # Slice 9 (T-IGX-216-A): exact file that entered the PDC wave diff through evaluation asset admission.
    "intergrax/runtime/adaptive/governance_pipeline.py",
    # Slice 10 (mandate M-003): later wave-diff residuals - exact files only, no package prefix and no narrowed ids.
    "intergrax/cli/doctor.py",
    "intergrax/proof_data/descriptor.py",
    "intergrax/runtime/adaptive/profile_mutation_store.py",
    "intergrax/runtime/adaptive/profile_orchestration_resolver.py",
    "intergrax/runtime/adaptive/profile_pointer_store.py",
    "intergrax/runtime/governance/continuity_providers/errors.py",
    "intergrax/runtime/governance/policy_actions.py",
    "intergrax/runtime/governance/post_run_governance_binding.py",
    "intergrax/runtime/hooks/hook_context.py",
    "intergrax/runtime/policy/pre_model_policy_evaluation.py",
    "intergrax/runtime/policy/pre_output_policy_bridge.py",
    "intergrax/runtime/prediction/context/predictive_context_aggregator.py",
    "intergrax/utils/attribute_access.py",
    # Slice 11 (mandate M-003, EC-17): getattr/setattr removal wave (M-002 C-04) - exact files only, FULL impact.
    "agents/intergrax_assistant/tests/test_intergrax_assistant_agent.py",
    "agents/legal/tests/test_legal_agent.py",
    "agents/local_indexer/tests/test_local_indexer_agent.py",
    "agents/local_synthesizer/tests/test_local_synthesizer_agent.py",
    "agents/problem_radar/tests/test_problem_radar_agent.py",
    "agents/signoff_probe/tests/test_signoff_probe_agent.py",
    "agents/vendor_discovery/tests/test_vendor_discovery_agent.py",
    "intergrax/runtime/cancellation/coordinator.py",
    "intergrax/utils/cooperative_cancellation.py",
    # Slice 12 (mandate M-003, EC-19 B1): later wave-diff residuals - exact files only, FULL impact.
    "agents/dispute_analyst/tests/test_dispute_analyst_agent.py",
    "agents/dispute_intake/tests/test_dispute_intake_agent.py",
    "agents/dispute_scenario/tests/test_dispute_scenario_agent.py",
    "agents/dispute_strategist/tests/test_dispute_strategist_agent.py",
    "intergrax/runtime/codecraft/qualified_capability_execution_handler.py",
    "intergrax/runtime/codecraft/qualified_capability_execution_wiring.py",
    "intergrax/runtime/governance/execution_admission_composition.py",
    "intergrax/runtime/governance/root_execution_authority_admission.py",
    "intergrax/runtime/kernel/step_kernel.py",
    "intergrax/runtime/resilience/dependency_attempt_execution_boundary.py",
    "intergrax/runtime/transport/bootstrap.py",
    # Slice 13 (mandate M-002): remaining getattr/setattr removal wave - exact files only, FULL impact.
    "intergrax/cli/main.py",
    "intergrax/runtime/decision_plugin_pre_load.py",
    "intergrax/utils/lazy_export.py",
    # AFS-W3-08 (043-N wiring, 043-M wave diff; KR-31): later PDC-touched modules - exact files only, FULL impact.
    "intergrax/cli/mvp_evolution.py",
    "intergrax/proof_data/transport/http.py",
    "intergrax/runtime/decision_flow.py",
    "intergrax/runtime/decision_flow_host.py",
    "intergrax/runtime/external_operations/operation_termination.py",
    "intergrax/runtime/token_optimization/proofs/vllm_prefix_cache_live.py",
    "intergrax/speech_adapters/providers/elevenlabs_speech.py",
    "intergrax/utils/egress_http_clients.py",
    "intergrax/websearch/fetcher/http_fetcher.py",
    # AFS-W3G-09: removed paths of the command modules moved to intergrax/applications/cli - exact files only.
    "intergrax/cli/apps.py",
    "intergrax/cli/command_set.py",
    "intergrax/cli/doctor_diff_app.py",
    "intergrax/cli/doctor_health_app.py",
    "intergrax/cli/envs.py",
    "intergrax/cli/init_project.py",
    # ECS-S1-16 (AFS-W3-22 HARDEN-2C wave diff): durable Problem lifecycle modules - exact files only, FULL impact.
    "intergrax/runtime/diagnostics/document_store_problem_persistence.py",
    "intergrax/runtime/diagnostics/problem_lifecycle.py",
    # ECS-S5-42-P13 (PDC-XD12-REGRESSION): modules changed since the PDC baseline with no entry - exact files only, FULL
    # impact (the same set the default deny selects for an unmapped product path).
    "intergrax/fastapi_core/execution/adapters/in_flight_adapter.py",
    "intergrax/runtime/adaptive/activation_consistency.py",
    "intergrax/runtime/adaptive/adaptation_executor.py",
    "intergrax/runtime/adaptive/adaptation_models.py",
    "intergrax/runtime/adaptive/policy_learning_approval.py",
    "intergrax/runtime/adaptive/profile_promotion.py",
    "intergrax/runtime/adaptive/promotion_authority.py",
    "intergrax/runtime/context_lifecycle/sqlite_repository.py",
    "intergrax/runtime/enterprise_reliability/provider_invocation_lifecycle.py",
    "intergrax/runtime/enterprise_reliability/provider_invocation_recovery_execution_validation.py",
    "intergrax/runtime/enterprise_reliability/sqlite_provider_invocation_store.py",
    "intergrax/runtime/external_operations/worker_execution_ownership_revocation_trust.py",
    "intergrax/runtime/governance/contracts/stage_approval.py",
    "intergrax/runtime/governance/orchestration_consequential_effect_reliability_boundary.py",
    "intergrax/runtime/governance/orchestration_governance_evidence_composition.py",
    "intergrax/runtime/governance/sqlite_stage_approval_store.py",
    "intergrax/runtime/middleware/hook_runtime_guard.py",
    "intergrax/runtime/tools/sqlite_idempotency_store.py",
    "intergrax/utils/sqlite_schema_migration.py",
    # AFS-W7-05-P17: modules changed since the PDC baseline with no specific check - exact files only, FULL impact.
    "intergrax/fastapi_core/runs/default_service.py",
    "intergrax/fastapi_core/runs/router.py",
    "intergrax/fastapi_core/runs/service.py",
    "intergrax/fastapi_core/runs/store_base.py",
    "intergrax/fastapi_core/runs/store_memory.py",
    "intergrax/fastapi_core/runs/store_runtime.py",
    "intergrax/runtime/hooks/parity.py",
    "intergrax/websearch/capture/service.py",
)


def fail_closed_prefixes() -> tuple[str, ...]:
    return _FAIL_CLOSED_PREFIXES


def _parse_impact_map(raw: object, *, source: str) -> dict[str, frozenset[str]]:
    """Parse the impact-map JSON object; every malformed shape raises (fail closed, never an empty map)."""
    if not isinstance(raw, dict):
        raise ValueError(f"impact map {source}: top level must be an object")
    if raw.get("schema_version") != 1:
        raise ValueError(f"impact map {source}: schema_version must be 1, got {raw.get('schema_version')!r}")
    table = raw.get("path_prefix_to_check_ids")
    if not isinstance(table, dict):
        raise ValueError(f"impact map {source}: path_prefix_to_check_ids must be an object")
    prefixes: dict[str, frozenset[str]] = {}
    for prefix, ids in table.items():
        if not isinstance(ids, list) or not all(isinstance(i, str) for i in ids):
            raise ValueError(f"impact map {source}: ids of prefix {prefix!r} must be a list of strings")
        normalized = str(prefix).replace("\\", "/").rstrip("/")
        prefixes[normalized] = frozenset(ids)
    return prefixes


def load_impact_map_from_path(path: Path) -> dict[str, frozenset[str]]:
    return _parse_impact_map(json.loads(path.read_text(encoding="utf-8")), source=str(path))


def load_default_impact_map() -> dict[str, frozenset[str]]:
    pkg = resources.files("intergrax.platform.enterprise_audit")
    text = (pkg / "data" / _IMPACT_RESOURCE).read_text(encoding="utf-8")
    return _parse_impact_map(json.loads(text), source=_IMPACT_RESOURCE)


def build_impact_map_from_manifest(checks: tuple[ManifestCheck, ...]) -> dict[str, frozenset[str]]:
    """Derive longest-prefix owners from manifest entrypoints + platform module paths."""
    mapping: dict[str, set[str]] = {}

    def add(prefix: str, check_id: str) -> None:
        key = prefix.replace("\\", "/").rstrip("/")
        mapping.setdefault(key, set()).add(check_id)

    for check in checks:
        ep = check.entrypoint.replace("\\", "/")
        if "::" in ep:
            ep = ep.split("::", 1)[0]
        add(ep, check.check_id)
        parts = Path(ep).parts
        if len(parts) > 1:
            add("/".join(parts[:-1]), check.check_id)

    platform_rules: tuple[tuple[str, tuple[str, ...]], ...] = (
        ("intergrax/platform/enterprise_audit/changed_since.py", ("C024", "C025", "C029", "C072")),
        # The impact map and its SSOT own CHANGED-SINCE selection; the evol_x selection gates exercise them. These two
        # paths name real manifest ids (the legacy C0xx ids above are not manifest ids, so a change here would select
        # an id the manifest does not have).
        ("intergrax/platform/enterprise_audit/impact_map.py", ("ENT-A-EVOL-01", "ENT-A-EVOL-02", "ENT-A-EVOL-03")),
        (
            "intergrax/platform/enterprise_audit/data/changed_since_impact_map.v1.json",
            ("ENT-A-EVOL-01", "ENT-A-EVOL-02", "ENT-A-EVOL-03"),
        ),
        ("intergrax/platform/enterprise_audit/sandbox.py", ("C014", "C015", "C016", "C017")),
        ("intergrax/platform/enterprise_audit/report.py", ("C013",)),
        (
            "intergrax/platform/enterprise_audit/data/schemas/enterprise_audit_report.v1.schema.json",
            ("C013", "C026", "C027"),
        ),
        ("intergrax/platform/enterprise_audit/baseline.py", ("C022", "C023", "C028", "C026")),
        ("intergrax/platform/enterprise_audit/runner.py", ("C004", "C002", "C009")),
        ("intergrax/platform/enterprise_audit/vbn.py", ("C004", "C002", "C009")),
        ("intergrax/platform/enterprise_audit/modes.py", ("C011", "C067", "C071")),
        ("intergrax/platform/enterprise_audit/validators.py", ("C026", "C027", "C069")),
        ("intergrax/platform/enterprise_audit/evidence.py", ("C006", "C068", "C073", "C049")),
        ("intergrax/platform/enterprise_audit/data/enterprise_audit_check_manifest.v1.json", ("C019", "C021", "C030")),
        ("scripts/enterprise_audit/build_impact_map.py", ("C029", "C024")),
        ("scripts/enterprise_audit/run_qual_wave.py", ("C051", "C074")),
    )
    for path, ids in platform_rules:
        for cid in ids:
            add(path, cid)

    for prefix, ids in (
        *PDC_DOMAIN_IMPACT_RULES,
        *PDC_TIER3_ROOT_IMPACT_RULES,
        *EVOL_X_TREE_IMPACT_RULES,
        *ENGINE_TREE_IMPACT_RULES,
    ):
        for cid in ids:
            add(prefix, cid)

    for prefix in WAVE_DIFF_FULL_IMPACT_PREFIXES:
        for check in checks:
            add(prefix, check.check_id)

    return {k: frozenset(v) for k, v in mapping.items()}


def check_ids_for_changed_path(path: str, prefixes: dict[str, frozenset[str]]) -> frozenset[str]:
    normalized = path.replace("\\", "/")
    matched: set[str] = set()
    for prefix, ids in sorted(prefixes.items(), key=lambda kv: len(kv[0]), reverse=True):
        if normalized == prefix or normalized.startswith(prefix + "/"):
            matched.update(ids)
            break
    return frozenset(matched)


def unmapped_fail_closed_paths(
    changed: frozenset[str],
    *,
    prefixes: dict[str, frozenset[str]],
    entrypoint_covered: frozenset[str],
) -> frozenset[str]:
    unmapped: set[str] = set()
    for path in changed:
        if not any(path.startswith(p) for p in _FAIL_CLOSED_PREFIXES):
            continue
        if path in entrypoint_covered:
            continue
        if check_ids_for_changed_path(path, prefixes):
            continue
        unmapped.add(path)
    return frozenset(unmapped)


def is_product_path(path: str) -> bool:
    return path.replace("\\", "/").startswith(PRODUCT_ESCALATION_PREFIXES)


def requires_classification(path: str) -> bool:
    """True when a changed path lies in the product tree or in the audit tooling and must be covered by a check."""
    normalized = path.replace("\\", "/")
    return is_product_path(normalized) or normalized.startswith(_FAIL_CLOSED_PREFIXES)


def _no_check_required(path: str) -> bool:
    return any(path == rule.rstrip("/") or path.startswith(rule.rstrip("/") + "/") for rule in NO_CHECK_REQUIRED_RULES)


def unmapped_product_paths(
    changed: frozenset[str],
    *,
    prefixes: dict[str, frozenset[str]],
    manifest_check_ids: frozenset[str],
    entrypoint_covered: frozenset[str],
) -> frozenset[str]:
    """Changed product (or audit-tooling) paths that no manifest check covers (default-deny, DP-66).

    A path is covered by a manifest entrypoint, by a map prefix whose ids include at least one *manifest* check id
    (legacy ``C0xx`` ids are not coverage), or by ``NO_CHECK_REQUIRED_RULES``.
    """
    unmapped: set[str] = set()
    for path in changed:
        normalized = path.replace("\\", "/")
        if not requires_classification(normalized):
            continue
        if path in entrypoint_covered or normalized in entrypoint_covered:
            continue
        if check_ids_for_changed_path(normalized, prefixes) & manifest_check_ids:
            continue
        if _no_check_required(normalized):
            continue
        unmapped.add(normalized)
    return frozenset(unmapped)


def selected_check_ids_from_impact(
    changed: frozenset[str],
    *,
    prefixes: dict[str, frozenset[str]],
) -> frozenset[str]:
    selected: set[str] = set()
    for path in changed:
        selected.update(check_ids_for_changed_path(path, prefixes))
    return frozenset(selected)
