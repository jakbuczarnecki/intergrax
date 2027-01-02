# © Artur Czarnecki. All rights reserved.

"""B6-F10 canonical inputs — closed normative sets parsed from authoritative sources @ HEAD."""

from __future__ import annotations

import ast
import importlib.util
import json
import re
import shlex
import subprocess
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Final

from tests.qualification.ebh_7._ebh7_f10_types import ChangeClass

_REPO: Final[Path] = Path(__file__).resolve().parents[3]
_QUAL = "docs/project/maintainers/qualification"
FRZ_CHECKLIST_REL: Final[str] = f"{_QUAL}/PLATFORM_ENTERPRISE_FREEZE_ACCEPTANCE_CHECKLIST.md"
ECAP_PROTOCOL_REL: Final[str] = f"{_QUAL}/ENTERPRISE_CONTINUOUS_ARCHITECTURE_ASSURANCE_PROTOCOL.md"
ROADMAP_REL: Final[str] = "docs/project/maintainers/plans/PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md"
AGENTS_REL: Final[str] = "AGENTS.md"
EBH7_FAMILY_MATRIX_REL: Final[str] = f"{_QUAL}/EBH_7_ENTERPRISE_FAMILY_COVERAGE_MATRIX.md"
DUP_X_CLASS_MATRIX_REL: Final[str] = f"{_QUAL}/DUP_X_CLASS_COVERAGE_MATRIX.md"
MANIFEST_REL: Final[str] = f"{_QUAL}/ebh_7_p03_independent_replay/MANIFEST.json"
ECAP_REPORT_REL: Final[str] = f"{_QUAL}/EBH_7_ECAP_CURRENT_HEAD_AUDIT_REPORT.md"
F10_MATRIX_REL: Final[str] = f"{_QUAL}/EBH_7_B6_F10_ECAP_NORMATIVE_MATRIX.md"
_IDENTITY_SCRIPT_REL: Final[str] = "scripts/qualification/verify_ebh7_p03_immutable_evidence.py"

DUP_X_INDEPENDENT_ACCEPTANCE_SHA: Final[str] = "a7d83925b375b5f08eb0f175ced2c17fa026bba9"
ROADMAP_REPLAY_X_ACCEPTANCE_SHA: Final[str] = "5a3a05347aaea93a8e4086fc90bc08e6d5eeaf92"

_TIER_LINE_RE = re.compile(r"Tier-(\d) (\S+/)")
_FRZ_ID_RE = re.compile(r"\bFRZ-([A-Z]+)-\d+\b")
_ECAP_FAMILY_HEADER_RE = re.compile(r"^#### FRZ-([A-Z]+) — ")
_ECAP_CLOSING_RE = re.compile(r"^\| \*\*Primary closing stage\(s\)\*\* \| (.+?) \|\s*$")
_ROADMAP_STAGE_ROW_RE = re.compile(r"^\| \*\*([A-Z0-9][A-Za-z0-9\-]+)\*\* \|")
_ROADMAP_STATUS_MARK_RE = re.compile(r"\[([ x])\]")
_ROADMAP_VBN_RE = re.compile(r"^(\d{1,2})\. (.+)$")
_EBH7_FAMILY_ROW_RE = re.compile(r"^\| ([A-Z]{3,4}) \|")
_DUP_CLASS_ROW_RE = re.compile(r"^\| \*\*(DUP-\d{2})\*\* \|(?:[^|]*\|){2}\s*(.+?)\s*\|\s*$")
_CLOSING_STAGE_TOKEN_RE = re.compile(r"[A-Z][A-Z0-9]*(?:-[A-Z0-9]+)*\*?")


@dataclass(frozen=True, slots=True)
class TierRecord:
    tier_id: str
    root: str
    forbidden_top_level_imports: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class TierImportException:
    path: str
    module_prefix: str
    evidence_doc: str


@dataclass(frozen=True, slots=True)
class FamilyRecord:
    family_id: str
    owner: str
    gate_nodes: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class DupRecord:
    record_id: str
    dup_classes: tuple[str, ...]
    status: str


@dataclass(frozen=True, slots=True)
class ResponsibilityFamily:
    family_id: str
    owner_doc: str
    implementation_path: str
    composition_root: str


@dataclass(frozen=True, slots=True)
class OwnerDeltaBinding:
    """Current-HEAD owner resolution where the accepted DUP-X SSOT pointer no longer resolves."""

    owner_doc: str = ""
    implementation_path: str = ""
    discovery_check: str = ""


@dataclass(frozen=True, slots=True)
class VendorConcern:
    concern_id: str
    domain: str
    semantic_owner: str
    composition_owner: str
    classification: str
    structural_evidence: str
    outstanding_debt: str


@dataclass(frozen=True, slots=True)
class DomainNaDisposition:
    domain: str
    kind: str
    discovery_paths: tuple[str, ...]
    rationale: str


@dataclass(frozen=True, slots=True)
class C4Rule:
    prefix: str
    classes: tuple[ChangeClass, ...]
    reason: str


@dataclass(frozen=True, slots=True)
class F10Inputs:
    # Execution identity
    head_sha: str
    test_execution_sha: str
    identity_violations: tuple[str, ...]
    profile_argv: tuple[str, ...]
    in_process_failures: dict[str, str]
    # C1
    frz_families: tuple[str, ...]
    ecap_closing_stages: dict[str, tuple[str, ...]]
    roadmap_stage_order: dict[str, int]
    roadmap_closed_stages: frozenset[str]
    ebh6_families: tuple[FamilyRecord, ...]
    ebh7_family_matrix_ids: tuple[str, ...]
    rollup_families: dict[str, str]
    tiers: tuple[TierRecord, ...]
    tier_import_violations: tuple[tuple[str, str], ...]
    tier_import_exceptions: tuple[TierImportException, ...]
    # C2
    dup_classes: tuple[str, ...]
    dup_class_doc_results: dict[str, str]
    dup_records: tuple[DupRecord, ...]
    rf_families: tuple[ResponsibilityFamily, ...]
    rf_owner_delta: dict[str, OwnerDeltaBinding]
    c2_surfaces: tuple[tuple[str, tuple[str, ...]], ...]
    dup_counters: dict[str, int]
    # C3
    roadmap_vbn_domains: tuple[tuple[int, str], ...]
    vbn_domains: tuple[str, ...]
    vendor_concerns: tuple[VendorConcern, ...]
    domain_na: dict[str, DomainNaDisposition]
    # C4
    accepted_baseline_sha: str
    authorized_baseline_sha: str
    ancestry: dict[tuple[str, str], bool]
    changed_paths: tuple[str, ...]
    c4_rules: tuple[C4Rule, ...]
    c4_class_regressions: dict[ChangeClass, tuple[str, ...]]
    # C5
    report_text: str
    matrix_disk_text: str
    existing_paths: frozenset[str] = field(default_factory=frozenset)
    # Executable evidence of families whose ECAP closing stage is already CLOSED (family id -> whole-file nodes)
    c1_closed_stage_family_evidence: dict[str, tuple[str, ...]] = field(default_factory=dict)


# --- C2 normative surfaces (ECAP §2.C C2 / roadmap §3.1 duplication coverage) ---------------------------------

C2_NORMATIVE_SURFACES: Final[tuple[tuple[str, tuple[str, ...]], ...]] = (
    ("execution-dispatch", ("RF-EXE-01",)),
    ("governance", ("RF-GOV-01",)),
    ("state-persistence-recovery", ("RF-STA-01", "RF-RCV-01")),
    ("provider-backend-selection", ("RF-CAP-01", "RF-PRV-01")),
    ("configuration-profile", ("RF-CAP-01",)),
    ("registries", ("RF-REG-01", "RF-PLG-01")),
    ("tenant-context", ("RF-TEN-01",)),
    ("observability", ("RF-OBS-01",)),
    ("trace-evidence", ("RF-PRV-02",)),
    ("scheduler-background", ("RF-BGW-01",)),
    ("compatibility", ("RF-LEG-01",)),
    ("composition", ("RF-CMP-01", "RF-T3-01")),
)

RF_OWNER_DELTA: Final[dict[str, OwnerDeltaBinding]] = {
    "RF-EXE-01": OwnerDeltaBinding(owner_doc="docs/project/architecture/UNIFIED_EXECUTION_ARCHITECTURE.md"),
    "RF-BGW-01": OwnerDeltaBinding(owner_doc="docs/project/architecture/BACKGROUND_TASKS.md"),
    "RF-GOV-01": OwnerDeltaBinding(owner_doc="docs/project/architecture/GOVERNED_EXECUTION.md"),
    "RF-RCV-01": OwnerDeltaBinding(owner_doc="docs/project/architecture/RECOVERY_AND_COMPENSATION.md"),
    "RF-STA-01": OwnerDeltaBinding(
        owner_doc="docs/project/architecture/MEMORY_ARCHITECTURE.md",
        implementation_path="intergrax/runtime/persistence/",
    ),
    "RF-TEN-01": OwnerDeltaBinding(
        owner_doc="docs/project/architecture/UNIFIED_EXECUTION_ARCHITECTURE.md",
        implementation_path="intergrax/runtime/security/tenant_scope.py",
    ),
    "RF-CMP-01": OwnerDeltaBinding(discovery_check="dup_x.composition_root_union"),
    "RF-T3-01": OwnerDeltaBinding(discovery_check="dup_x.tier3_host_factory_census"),
}

ROLLUP_FAMILIES: Final[dict[str, str]] = {"VBN": "C3"}

TIER_IMPORT_EXCEPTIONS: Final[tuple[TierImportException, ...]] = ()

_ENT_AUDIT_UNIT = "tests/qualification/ent_audit_x/unit"
_EVOL_FRZ = "tests/qualification/evol_x/frz"
C1_CLOSED_STAGE_FAMILY_EVIDENCE: Final[dict[str, tuple[str, ...]]] = {
    "AUD": (
        f"{_ENT_AUDIT_UNIT}/test_frz_coverage_matrix_complete.py",
        f"{_ENT_AUDIT_UNIT}/test_frz_aud_03_unmapped_neg.py",
        f"{_ENT_AUDIT_UNIT}/test_frz_aud_w402_neg.py",
    ),
    "EVOL": (
        f"{_EVOL_FRZ}/test_evol_x_frz_01_semantic_impact.py",
        f"{_EVOL_FRZ}/test_evol_x_frz_02_graph_coverage.py",
        f"{_EVOL_FRZ}/test_evol_x_frz_03_blast_radius.py",
        f"{_EVOL_FRZ}/test_evol_x_frz_04_contract_consumers.py",
        f"{_EVOL_FRZ}/test_evol_x_frz_05_workflow_evolution.py",
        f"{_EVOL_FRZ}/test_evol_x_frz_06_regression_selection.py",
        f"{_EVOL_FRZ}/test_evol_x_frz_07_deploy_rollback.py",
        f"{_EVOL_FRZ}/test_evol_x_frz_08_change_diagnostics.py",
        f"{_EVOL_FRZ}/test_evol_x_frz_09_extensibility.py",
        f"{_EVOL_FRZ}/test_evol_x_frz_10_requalification.py",
    ),
}

_APP_HOST: Final[str] = (
    "Tier-3 application host (same class as the intergrax/applications/ rule); "
    "enumerated per application so a new application stays unknown"
)
_AGENT_DOC: Final[str] = (
    "agent instruction artifacts (markdown); read by agent tooling only, "
    "not imported by intergrax/, agents/, applications/"
)

C4_RULES: Final[tuple[C4Rule, ...]] = (
    C4Rule(
        "docs/",
        (ChangeClass.DOCUMENTATION_ONLY,),
        "documentation tree; markdown and diagrams only",
    ),
    C4Rule(
        "tests/",
        (ChangeClass.QUALIFICATION_INFRASTRUCTURE,),
        "test code and fixtures; executed only by the qualification and unit suites",
    ),
    C4Rule(
        "scripts/qualification/",
        (ChangeClass.QUALIFICATION_INFRASTRUCTURE,),
        "qualification verifiers and renderers; not imported by shipped code",
    ),
    C4Rule(
        "scripts/ci/",
        (ChangeClass.QUALIFICATION_INFRASTRUCTURE,),
        "CI helper scripts; run by workflows only",
    ),
    C4Rule(
        ".github/",
        (ChangeClass.QUALIFICATION_INFRASTRUCTURE,),
        "workflows and repository automation; no effect on shipped code",
    ),
    C4Rule(
        "pyproject.toml",
        (ChangeClass.COMPOSITION_CONFIGURATION,),
        "packaging and dependency composition of the shipped distribution (exact path)",
    ),
    C4Rule(
        "uv.lock",
        (ChangeClass.COMPOSITION_CONFIGURATION,),
        "locked dependency composition of the shipped distribution (exact path)",
    ),
    C4Rule(
        "intergrax/applications/",
        (ChangeClass.COMPOSITION_CONFIGURATION,),
        "application composition helpers and hosts",
    ),
    C4Rule(
        "intergrax/contracts/",
        (ChangeClass.CONTRACT,),
        "public contract modules of the platform",
    ),
    C4Rule(
        "intergrax/integrations/registry/",
        (ChangeClass.OWNER_AUTHORITY,),
        "integration registry; owner of provider authority",
    ),
    C4Rule(
        "intergrax/integrations/providers/",
        (ChangeClass.VENDOR_BACKEND,),
        "vendor and backend provider integrations",
    ),
    C4Rule(
        "intergrax/memory/stores/",
        (ChangeClass.STATE_RECOVERY,),
        "durable memory store implementations",
    ),
    C4Rule(
        "intergrax/runtime/security/",
        (ChangeClass.SECURITY_GOVERNANCE_TENANT,),
        "runtime security and tenant scope enforcement",
    ),
    C4Rule(
        "intergrax/runtime/governance/",
        (ChangeClass.SECURITY_GOVERNANCE_TENANT,),
        "runtime governance plane",
    ),
    C4Rule(
        "intergrax/runtime/nexus/tools/invoker.py",
        (
            ChangeClass.RUNTIME_BEHAVIOR,
            ChangeClass.SECURITY_GOVERNANCE_TENANT,
        ),
        "tool invoker: runtime execution path with tenant and policy enforcement (exact path)",
    ),
    C4Rule(
        "intergrax/runtime/",
        (ChangeClass.RUNTIME_BEHAVIOR,),
        "Tier-1 runtime code executed at run time",
    ),
    C4Rule(
        "governance/tickets/",
        (ChangeClass.DOCUMENTATION_ONLY,),
        "markdown ticket and plan records only (no code, no import)",
    ),
    C4Rule(
        ".claude/skills/",
        (ChangeClass.DOCUMENTATION_ONLY,),
        _AGENT_DOC,
    ),
    C4Rule(
        ".cursor/skills/",
        (ChangeClass.DOCUMENTATION_ONLY,),
        _AGENT_DOC,
    ),
    C4Rule(
        ".cursor/rules/",
        (ChangeClass.DOCUMENTATION_ONLY,),
        "agent rule artifacts (markdown/mdc); read by agent tooling only, "
        "not imported by intergrax/, agents/, applications/",
    ),
    C4Rule(
        "agent-env/",
        (ChangeClass.DOCUMENTATION_ONLY,),
        "shared agent environment (rules, skills, plans, personas as markdown); "
        "not imported by intergrax/, agents/, applications/",
    ),
    C4Rule(
        "AGENTS.md",
        (ChangeClass.DOCUMENTATION_ONLY,),
        "root documentation (exact path)",
    ),
    C4Rule(
        "CLAUDE.md",
        (ChangeClass.DOCUMENTATION_ONLY,),
        "root documentation (exact path)",
    ),
    C4Rule(
        "CONTRIBUTING.md",
        (ChangeClass.DOCUMENTATION_ONLY,),
        "root documentation (exact path)",
    ),
    C4Rule(
        "README.md",
        (ChangeClass.DOCUMENTATION_ONLY,),
        "root documentation (exact path)",
    ),
    C4Rule(
        "CITATION.cff",
        (ChangeClass.DOCUMENTATION_ONLY,),
        "root citation metadata (exact path)",
    ),
    C4Rule(
        "LICENSE",
        (ChangeClass.DOCUMENTATION_ONLY,),
        "root license text (exact path)",
    ),
    C4Rule(
        "governance/",
        (ChangeClass.QUALIFICATION_INFRASTRUCTURE,),
        "delivery-gate configuration (policy registry, trusted pin, agent-control-plane, rollout, workflows) "
        "consumed by scripts/governance and CI only; the more specific governance/tickets/ rule "
        "keeps the records documentation-only",
    ),
    C4Rule(
        ".claude/settings.json",
        (ChangeClass.QUALIFICATION_INFRASTRUCTURE,),
        "agent-tooling configuration with no effect on shipped code (exact path)",
    ),
    C4Rule(
        ".gitattributes",
        (ChangeClass.QUALIFICATION_INFRASTRUCTURE,),
        "repository configuration with no effect on shipped code (exact path)",
    ),
    C4Rule(
        ".gitignore",
        (ChangeClass.QUALIFICATION_INFRASTRUCTURE,),
        "repository configuration with no effect on shipped code (exact path)",
    ),
    C4Rule(
        "testing_support/",
        (ChangeClass.QUALIFICATION_INFRASTRUCTURE,),
        "test-support library imported only by tests and */tests/ packages "
        "(git grep: no import from shipped modules; scaffold templates only emit it as generated text)",
    ),
    C4Rule(
        "scripts/governance/",
        (ChangeClass.QUALIFICATION_INFRASTRUCTURE,),
        "developer and delivery-gate tooling; git grep finds no import from intergrax/, agents/ or applications/",
    ),
    C4Rule(
        "scripts/enterprise_audit/",
        (ChangeClass.QUALIFICATION_INFRASTRUCTURE,),
        "audit tooling; git grep finds no import from intergrax/, agents/ or applications/ "
        "(the impact map names its paths as data only)",
    ),
    C4Rule(
        "scripts/maintenance/",
        (
            ChangeClass.QUALIFICATION_INFRASTRUCTURE,
            ChangeClass.RUNTIME_BEHAVIOR,
        ),
        "maintenance gates; stronger pair because shipped code launches scripts/maintenance/lkw-host.py "
        "(lkw_hybrid_daemon) and runs scripts/maintenance/check_eval_scenario_library.py "
        "(eval_evidence_runner) at run time",
    ),
    C4Rule(
        "scripts/dev/",
        (ChangeClass.QUALIFICATION_INFRASTRUCTURE,),
        "developer tooling; git grep finds no reference from intergrax/, agents/ or applications/",
    ),
    C4Rule(
        "scripts/__init__.py",
        (
            ChangeClass.QUALIFICATION_INFRASTRUCTURE,
            ChangeClass.RUNTIME_BEHAVIOR,
        ),
        "package marker of scripts; stronger pair because shipped code imports scripts.gates "
        "and scripts.proof through it (exact path)",
    ),
    C4Rule(
        "scripts/gates/",
        (
            ChangeClass.QUALIFICATION_INFRASTRUCTURE,
            ChangeClass.RUNTIME_BEHAVIOR,
        ),
        "gate scripts; stronger pair because intergrax/runtime/architecture/obs_diag_x3_ast_gates.py "
        "imports them lazily",
    ),
    C4Rule(
        "applications/dispute_sim_application/",
        (ChangeClass.COMPOSITION_CONFIGURATION,),
        _APP_HOST,
    ),
    C4Rule(
        "applications/governed_contractor_application/",
        (ChangeClass.COMPOSITION_CONFIGURATION,),
        _APP_HOST,
    ),
    C4Rule(
        "applications/intergrax_assistant_application/",
        (ChangeClass.COMPOSITION_CONFIGURATION,),
        _APP_HOST,
    ),
    C4Rule(
        "applications/lab_application/",
        (ChangeClass.COMPOSITION_CONFIGURATION,),
        _APP_HOST,
    ),
    C4Rule(
        "applications/legal_application/",
        (ChangeClass.COMPOSITION_CONFIGURATION,),
        _APP_HOST,
    ),
    C4Rule(
        "applications/local_workspace_application/",
        (ChangeClass.COMPOSITION_CONFIGURATION,),
        _APP_HOST,
    ),
    C4Rule(
        "applications/poc_template_application/",
        (ChangeClass.COMPOSITION_CONFIGURATION,),
        _APP_HOST,
    ),
    C4Rule(
        "applications/research_application/",
        (ChangeClass.COMPOSITION_CONFIGURATION,),
        _APP_HOST,
    ),
    C4Rule(
        "applications/shipped_product_manifest_catalog.py",
        (ChangeClass.COMPOSITION_CONFIGURATION,),
        "Tier-3 shipped product manifest catalog (exact path)",
    ),
    C4Rule(
        "intergrax/cli/",
        (ChangeClass.COMPOSITION_CONFIGURATION,),
        "command hosts and launchers that compose runtime services",
    ),
    C4Rule(
        "intergrax/core/catalog_bootstrap.py",
        (ChangeClass.COMPOSITION_CONFIGURATION,),
        "catalog bootstrap composition (exact path)",
    ),
    C4Rule(
        "intergrax/core/plugins/",
        (ChangeClass.RUNTIME_BEHAVIOR,),
        "plugin admission and revision activation executed at run time",
    ),
    C4Rule(
        "intergrax/agent_distribution/",
        (ChangeClass.RUNTIME_BEHAVIOR,),
        "agent distribution, installation and runtime revision activation executed at run time",
    ),
    C4Rule(
        "intergrax/collaborative_work/",
        (ChangeClass.RUNTIME_BEHAVIOR,),
        "collaborative work content handling executed at run time",
    ),
    C4Rule(
        "intergrax/context/",
        (ChangeClass.RUNTIME_BEHAVIOR,),
        "context assembly and budgeting executed at run time",
    ),
    C4Rule(
        "intergrax/eval/",
        (ChangeClass.RUNTIME_BEHAVIOR,),
        "evaluation runs executed at run time",
    ),
    C4Rule(
        "intergrax/hosting/",
        (ChangeClass.RUNTIME_BEHAVIOR,),
        "hosting engine and supervisor executed at run time",
    ),
    C4Rule(
        "intergrax/rag/",
        (ChangeClass.RUNTIME_BEHAVIOR,),
        "retrieval and ingest executed at run time",
    ),
    C4Rule(
        "intergrax/skills/",
        (ChangeClass.RUNTIME_BEHAVIOR,),
        "skill lifecycle and execution pinning executed at run time",
    ),
    C4Rule(
        "intergrax/tools/",
        (ChangeClass.RUNTIME_BEHAVIOR,),
        "tool providers executed at run time",
    ),
    C4Rule(
        "intergrax/platform/",
        (ChangeClass.RUNTIME_BEHAVIOR,),
        "platform package root executed at run time",
    ),
    C4Rule(
        "intergrax/context/policy/",
        (
            ChangeClass.RUNTIME_BEHAVIOR,
            ChangeClass.SECURITY_GOVERNANCE_TENANT,
        ),
        "egress policy of the context layer",
    ),
    C4Rule(
        "intergrax/core/security/",
        (ChangeClass.SECURITY_GOVERNANCE_TENANT,),
        "raw-secret gate and security configuration",
    ),
    C4Rule(
        "intergrax/platform/enterprise_audit/",
        (
            ChangeClass.QUALIFICATION_INFRASTRUCTURE,
            ChangeClass.RUNTIME_BEHAVIOR,
        ),
        "continuous audit runner, check manifest and impact map ship inside intergrax/ and execute at run time",
    ),
    C4Rule(
        "intergrax/llm_adapters/",
        (ChangeClass.VENDOR_BACKEND,),
        "LLM vendor adapters, routing and model catalog (same regression as intergrax/integrations/providers/)",
    ),
    C4Rule(
        "intergrax/memory/",
        (ChangeClass.STATE_RECOVERY,),
        "durable memory state (intergrax/memory/stores/ is more specific and keeps its rule)",
    ),
    C4Rule(
        "intergrax/queueing/",
        (ChangeClass.STATE_RECOVERY,),
        "durable task-queue state",
    ),
    C4Rule(
        "intergrax/memory/contracts/",
        (
            ChangeClass.CONTRACT,
            ChangeClass.STATE_RECOVERY,
        ),
        "public contract modules of the memory state owner",
    ),
    C4Rule(
        "intergrax/queueing/contracts/",
        (
            ChangeClass.CONTRACT,
            ChangeClass.STATE_RECOVERY,
        ),
        "public contract modules of the queue state owner",
    ),
    # T-IGX-041-K: exact-path entries for three paths changed by the P7 repairs; siblings stay unknown.
    C4Rule(
        "intergrax/experiments/workflow.py",
        (
            ChangeClass.RUNTIME_BEHAVIOR,
            ChangeClass.SECURITY_GOVERNANCE_TENANT,
        ),
        "experiment workflow: runs a root task through UnifiedTaskRunner and admits a governance identity",
    ),
    C4Rule(
        "intergrax/integrations/credentials/secrets_store_resolver.py",
        (ChangeClass.SECURITY_GOVERNANCE_TENANT,),
        "secrets-store credential resolver: enforces the tenant scope before a secret is read",
    ),
    C4Rule(
        "platform_proofs/scenarios/ai_incident_investigation/application/investigator_agent.py",
        (ChangeClass.QUALIFICATION_INFRASTRUCTURE,),
        "proof-library fixture agent: not shipped and imported only by the proof scenario and tests",
    ),
    # T-IGX-041-O: exact-path entries for three paths changed by the P8 repair loop; siblings stay unknown.
    C4Rule(
        "intergrax/integrations/_shared/p3/clients.py",
        (
            ChangeClass.VENDOR_BACKEND,
            ChangeClass.SECURITY_GOVERNANCE_TENANT,
        ),
        "catalog adapters over vendor backends (secret store, graph, observability, blob) with object-key confinement",
    ),
    C4Rule(
        "platform_proofs/scenarios/ai_incident_investigation/application/runtime_composition.py",
        (ChangeClass.QUALIFICATION_INFRASTRUCTURE,),
        "proof-library scenario composition: not shipped, imported only by the proof scenario, testing_support, tests",
    ),
    C4Rule(
        "platform_proofs/scenarios/indirect_prompt_injection/proof.json",
        (ChangeClass.QUALIFICATION_INFRASTRUCTURE,),
        "proof-library scenario descriptor read only by the proof suite discovery",
    ),
    # AFS-W3-22-P71: rules for the paths added after the accepted baseline; one rule per component.
    C4Rule(
        "agents/dispute_analyst/",
        (ChangeClass.RUNTIME_BEHAVIOR,),
        (
            "Tier-2 agent package (agent class, contract, steps) run by the agent engine; the range touches "
            "only its smoke test (canonical_agent_run_smoke_scope) and notebook (NexusLoop production_mode "
            "flag)"
        ),
    ),
    C4Rule(
        "agents/dispute_intake/",
        (ChangeClass.RUNTIME_BEHAVIOR,),
        (
            "Tier-2 agent package (agent class, contract, steps) run by the agent engine; the range touches "
            "only its smoke test (canonical_agent_run_smoke_scope) and notebook (NexusLoop production_mode "
            "flag)"
        ),
    ),
    C4Rule(
        "agents/dispute_scenario/",
        (ChangeClass.RUNTIME_BEHAVIOR,),
        (
            "Tier-2 agent package (agent class, contract, steps) run by the agent engine; the range touches "
            "only its smoke test (canonical_agent_run_smoke_scope) and notebook (NexusLoop production_mode "
            "flag)"
        ),
    ),
    C4Rule(
        "agents/dispute_strategist/",
        (ChangeClass.RUNTIME_BEHAVIOR,),
        (
            "Tier-2 agent package (agent class, contract, steps) run by the agent engine; the range touches "
            "only its smoke test (canonical_agent_run_smoke_scope) and notebook (NexusLoop production_mode "
            "flag)"
        ),
    ),
    C4Rule(
        "agents/intergrax_assistant/",
        (ChangeClass.RUNTIME_BEHAVIOR,),
        (
            "Tier-2 agent package (agent class, contract, steps) run by the agent engine; the range touches "
            "only its smoke test (canonical_agent_run_smoke_scope) and notebook (NexusLoop production_mode "
            "flag)"
        ),
    ),
    C4Rule(
        "agents/legal/",
        (ChangeClass.RUNTIME_BEHAVIOR,),
        (
            "Tier-2 agent package (agent class, contract, steps) run by the agent engine; the range touches "
            "only its smoke test (canonical_agent_run_smoke_scope) and notebook (NexusLoop production_mode "
            "flag)"
        ),
    ),
    C4Rule(
        "agents/local_indexer/",
        (ChangeClass.RUNTIME_BEHAVIOR,),
        (
            "Tier-2 agent package (agent class, contract, steps) run by the agent engine; the range touches "
            "only its smoke test (canonical_agent_run_smoke_scope) and notebook (NexusLoop production_mode "
            "flag)"
        ),
    ),
    C4Rule(
        "agents/local_synthesizer/",
        (ChangeClass.RUNTIME_BEHAVIOR,),
        (
            "Tier-2 agent package (agent class, contract, steps) run by the agent engine; the range touches "
            "only its smoke test (canonical_agent_run_smoke_scope) and notebook (NexusLoop production_mode "
            "flag)"
        ),
    ),
    C4Rule(
        "agents/signoff_probe/",
        (ChangeClass.RUNTIME_BEHAVIOR,),
        (
            "Tier-2 agent package (agent class, contract, steps) run by the agent engine; the range touches "
            "only its smoke test (canonical_agent_run_smoke_scope) and notebook (NexusLoop production_mode "
            "flag)"
        ),
    ),
    C4Rule(
        "agents/problem_radar/",
        (ChangeClass.RUNTIME_BEHAVIOR,),
        (
            "Tier-2 agent package run by the agent engine; the range touches only its smoke test "
            "(canonical_agent_run_smoke_scope)"
        ),
    ),
    C4Rule(
        "agents/vendor_discovery/",
        (ChangeClass.RUNTIME_BEHAVIOR,),
        (
            "Tier-2 agent package run by the agent engine; the range touches only its smoke test "
            "(canonical_agent_run_smoke_scope)"
        ),
    ),
    C4Rule(
        "agents/boundary_demo/",
        (ChangeClass.RUNTIME_BEHAVIOR,),
        (
            "Tier-2 demo agent: now derives from the Agent contract, builds its runtime context through "
            "build_lab_agent_runtime_context and takes get_steps(context); executed by the agent engine"
        ),
    ),
    C4Rule(
        "agents/lab/",
        (ChangeClass.RUNTIME_BEHAVIOR,),
        (
            "Tier-2 lab mock agents: get_steps(context) signature and import order only in the range; "
            "executed by the agent engine in lab runs"
        ),
    ),
    C4Rule(
        "agents/local_search/",
        (ChangeClass.RUNTIME_BEHAVIOR,),
        (
            "Tier-2 agent: search job step retrieves through the rag retrieval source scope contract; "
            "executed by the agent engine"
        ),
    ),
    C4Rule(
        "agents/organization_worker/",
        (ChangeClass.RUNTIME_BEHAVIOR,),
        "Tier-2 organization worker agent: runtime context and steps executed by the agent engine",
    ),
    C4Rule(
        "agents/tool_selection_qualifier/",
        (ChangeClass.RUNTIME_BEHAVIOR,),
        "Tier-2 qualifier agent: tool selection step executed by the agent engine",
    ),
    C4Rule(
        "agents/external_contractor_adapter/",
        (
            ChangeClass.RUNTIME_BEHAVIOR,
            ChangeClass.SECURITY_GOVERNANCE_TENANT,
        ),
        (
            "Tier-2 agent whose strict host injection now validates tool dependency concurrency admission and"
            " an immutable runtime policy bundle with canonical digest before a context is built"
        ),
    ),
    C4Rule(
        "agents/model_routing_qualifier/",
        (
            ChangeClass.RUNTIME_BEHAVIOR,
            ChangeClass.VENDOR_BACKEND,
        ),
        (
            "Tier-2 qualifier agent: maps typed LLMProviderError categories to invocation failure kinds and "
            "unwraps model-call runtime evidence of the routing adapter"
        ),
    ),
    C4Rule(
        "agents/web_search_qualifier/",
        (
            ChangeClass.RUNTIME_BEHAVIOR,
            ChangeClass.VENDOR_BACKEND,
        ),
        (
            "Tier-2 qualifier agent over a web-search provider; the range removes its "
            "search_provider_resolver and changes the job step"
        ),
    ),
    C4Rule(
        "agents/README.md",
        (ChangeClass.DOCUMENTATION_ONLY,),
        "markdown overview of the agents tree (exact path)",
    ),
    C4Rule(
        "applications/attestation_demo/",
        (
            ChangeClass.COMPOSITION_CONFIGURATION,
            ChangeClass.SECURITY_GOVERNANCE_TENANT,
        ),
        (
            "Tier-3 application host: factory binds fail-closed harness identity "
            "(bind_fail_closed_harness_identity), releases resources on startup failure and wires the "
            "reference document store; enumerated per application so a new application stays unknown"
        ),
    ),
    C4Rule(
        "applications/USAGE.md",
        (ChangeClass.DOCUMENTATION_ONLY,),
        "markdown usage guide of the applications tree (exact path)",
    ),
    C4Rule(
        "applications/legal_agent/IMPLEMENTATION_PLAN.md",
        (ChangeClass.DOCUMENTATION_ONLY,),
        "markdown plan only; the directory holds no code (exact path)",
    ),
    C4Rule(
        "intergrax/agents/",
        (ChangeClass.RUNTIME_BEHAVIOR,),
        "Tier-0 agent base, defaults, reference harness and UAEP protocol executed at run time",
    ),
    C4Rule(
        "intergrax/agents/persistence/",
        (ChangeClass.STATE_RECOVERY,),
        (
            "agent checkpoint store, compensation queue and idempotency ledger bridge (sqlite state; schema "
            "migration now under locked_schema_migration)"
        ),
    ),
    C4Rule(
        "intergrax/agents/readiness/",
        (
            ChangeClass.QUALIFICATION_INFRASTRUCTURE,
            ChangeClass.RUNTIME_BEHAVIOR,
        ),
        (
            "fleet readiness scoreboard and checklist ship inside intergrax/; the scoreboard now imports an "
            "agent module only when it is inventoried and located under agents/"
        ),
    ),
    C4Rule(
        "intergrax/application_runtime_graph.py",
        (ChangeClass.COMPOSITION_CONFIGURATION,),
        "declarative Tier-3 runtime graph resolution from application pyproject (exact path)",
    ),
    C4Rule(
        "intergrax/autonomous_work/",
        (
            ChangeClass.RUNTIME_BEHAVIOR,
            ChangeClass.SECURITY_GOVERNANCE_TENANT,
        ),
        (
            "work stage capability loop: execution identity is now minted through an injected "
            "ExecutionIdentityAuthorityPort instead of the default authority"
        ),
    ),
    C4Rule(
        "intergrax/background_tasks/",
        (ChangeClass.RUNTIME_BEHAVIOR,),
        ("worker runtime and the active-work controller used for hosted shutdown (cooperative cancellation)"),
    ),
    C4Rule(
        "intergrax/compat/",
        (
            ChangeClass.RUNTIME_BEHAVIOR,
            ChangeClass.SECURITY_GOVERNANCE_TENANT,
        ),
        "LangChain document bridge: metadata scope now confirmed against the bound scope",
    ),
    C4Rule(
        "intergrax/core/plugin_env.py",
        (
            ChangeClass.RUNTIME_BEHAVIOR,
            ChangeClass.SECURITY_GOVERNANCE_TENANT,
        ),
        "plugin entry-point discovery gate: discovers only with a provenance policy (exact path)",
    ),
    C4Rule(
        "intergrax/core/qualification/",
        (ChangeClass.QUALIFICATION_INFRASTRUCTURE,),
        "campaign C change-impact gate and targeted replay CLI; imported by no shipped code",
    ),
    C4Rule(
        "intergrax/debug/",
        (
            ChangeClass.RUNTIME_BEHAVIOR,
            ChangeClass.SECURITY_GOVERNANCE_TENANT,
        ),
        "debug application, CLI and router: tenant authority for debug intake and host wiring target",
    ),
    C4Rule(
        "intergrax/distributed/",
        (
            ChangeClass.STATE_RECOVERY,
            ChangeClass.SECURITY_GOVERNANCE_TENANT,
        ),
        ("distributed KV, idempotency and rate-limit stores: tenant key escaping and durability attestation"),
    ),
    C4Rule(
        "intergrax/distributed/contracts/",
        (
            ChangeClass.CONTRACT,
            ChangeClass.STATE_RECOVERY,
        ),
        "public contract of the distributed KV store (durability attestation)",
    ),
    C4Rule(
        "intergrax/distributed/providers/",
        (
            ChangeClass.STATE_RECOVERY,
            ChangeClass.SECURITY_GOVERNANCE_TENANT,
            ChangeClass.VENDOR_BACKEND,
        ),
        "Redis and SQLite distributed store providers; tenant key parts escaped in redis_tenant_key",
    ),
    C4Rule(
        "intergrax/experiments/models.py",
        (ChangeClass.STATE_RECOVERY,),
        "experiment models; exact path so siblings and experiments/workflow.py keep their own rule",
    ),
    C4Rule(
        "intergrax/experiments/persistence_contract.py",
        (ChangeClass.STATE_RECOVERY,),
        ("experiment persistence contract; exact path so siblings and experiments/workflow.py keep their own rule"),
    ),
    C4Rule(
        "intergrax/experiments/store.py",
        (ChangeClass.STATE_RECOVERY,),
        (
            "experiment sqlite store, schema migration now under locked_schema_migration; exact path so "
            "siblings and experiments/workflow.py keep their own rule"
        ),
    ),
    C4Rule(
        "intergrax/fastapi_core/",
        (ChangeClass.RUNTIME_BEHAVIOR,),
        (
            "FastAPI app factory and execution adapters: shutdown lifespan of a factory-owned execution "
            "adapter, in-flight adapter"
        ),
    ),
    C4Rule(
        "intergrax/globals/settings.py",
        (ChangeClass.COMPOSITION_CONFIGURATION,),
        "global settings: language, locale and timezone defaults changed to neutral values (exact path)",
    ),
    C4Rule(
        "intergrax/harness/",
        (ChangeClass.RUNTIME_BEHAVIOR,),
        "Tier-0 harness host seams package; authoring facade moved out of its __init__",
    ),
    C4Rule(
        "intergrax/http_auth/",
        (ChangeClass.SECURITY_GOVERNANCE_TENANT,),
        "API-key guard and principal for harness HTTP and MCP surfaces (hmac compare)",
    ),
    C4Rule(
        "intergrax/integrations/_shared/",
        (ChangeClass.VENDOR_BACKEND,),
        ("shared integration plumbing: circuit breaker, health, P2 factories (p3/clients.py keeps its own rule)"),
    ),
    C4Rule(
        "intergrax/integrations/contracts/",
        (ChangeClass.CONTRACT,),
        "public contract modules of the integrations layer",
    ),
    C4Rule(
        "intergrax/integrations/qualification/",
        (ChangeClass.RUNTIME_BEHAVIOR,),
        "scoped adaptive integration intake now passes a root cancellation view into ExecutionRuntime",
    ),
    C4Rule(
        "intergrax/integrations/configured_relational_store_execution_binding.py",
        (
            ChangeClass.STATE_RECOVERY,
            ChangeClass.COMPOSITION_CONFIGURATION,
        ),
        (
            "binds a configured relational store into an execution; requirement commit and recovery staging "
            "ports: pin record and requirement recovery staging of the execution integration configuration "
            "(exact path)"
        ),
    ),
    C4Rule(
        "intergrax/integrations/execution_bound_configured_relational_store_port.py",
        (
            ChangeClass.STATE_RECOVERY,
            ChangeClass.COMPOSITION_CONFIGURATION,
        ),
        (
            "execution-bound port over a configured relational store: pin record and requirement recovery "
            "staging of the execution integration configuration (exact path)"
        ),
    ),
    C4Rule(
        "intergrax/integrations/execution_bound_integration_resolution.py",
        (
            ChangeClass.STATE_RECOVERY,
            ChangeClass.COMPOSITION_CONFIGURATION,
        ),
        (
            "resolves integrations bound to an execution: pin record and requirement recovery staging of the "
            "execution integration configuration (exact path)"
        ),
    ),
    C4Rule(
        "intergrax/integrations/execution_integration_configuration_pin_reconciliation.py",
        (
            ChangeClass.STATE_RECOVERY,
            ChangeClass.COMPOSITION_CONFIGURATION,
        ),
        (
            "reconciles execution integration configuration pins; candidate staging may now be a callable and"
            " only the subject row is read: pin record and requirement recovery staging of the execution "
            "integration configuration (exact path)"
        ),
    ),
    C4Rule(
        "intergrax/lab/",
        (ChangeClass.COMPOSITION_CONFIGURATION,),
        "lab organization worker composition over the debug store and dev_support registry bootstrap",
    ),
    C4Rule(
        "intergrax/llm/messages.py",
        (ChangeClass.RUNTIME_BEHAVIOR,),
        "model message and context block types used on the model-call path (exact path)",
    ),
    C4Rule(
        "intergrax/marketplace/",
        (ChangeClass.RUNTIME_BEHAVIOR,),
        "capability acquisition strategy: strategy id moved to a contract, behaviour unchanged",
    ),
    C4Rule(
        "intergrax/model_inference/",
        (
            ChangeClass.RUNTIME_BEHAVIOR,
            ChangeClass.VENDOR_BACKEND,
        ),
        "vision inference adapters (Hugging Face, Triton, stub), registry, profile and task runner",
    ),
    C4Rule(
        "intergrax/multimedia/",
        (ChangeClass.RUNTIME_BEHAVIOR,),
        ("image and video smart loaders; image captioning now resolved through a contract; images_loader removed"),
    ),
    C4Rule(
        "intergrax/prompts/registry/",
        (
            ChangeClass.RUNTIME_BEHAVIOR,
            ChangeClass.STATE_RECOVERY,
        ),
        "prompt pin configuration gains content digests used for resume checks; yaml registry",
    ),
    C4Rule(
        "intergrax/proof_data/",
        (ChangeClass.RUNTIME_BEHAVIOR,),
        ("data-package descriptor and HTTP transport; transport now builds its client through the egress guard"),
    ),
    C4Rule(
        "intergrax/scaffold/",
        (ChangeClass.COMPOSITION_CONFIGURATION,),
        ("generators for applications, agents, Docker and build documents; produce host composition templates"),
    ),
    C4Rule(
        "intergrax/speech_adapters/",
        (ChangeClass.VENDOR_BACKEND,),
        "speech vendor adapters (ElevenLabs)",
    ),
    C4Rule(
        "intergrax/utils/",
        (
            ChangeClass.RUNTIME_BEHAVIOR,
            ChangeClass.SECURITY_GOVERNANCE_TENANT,
        ),
        (
            "shared utilities: egress HTTP client guard, contained_path, cooperative cancellation, sqlite "
            "schema migration lock"
        ),
    ),
    C4Rule(
        "intergrax/websearch/",
        (
            ChangeClass.RUNTIME_BEHAVIOR,
            ChangeClass.SECURITY_GOVERNANCE_TENANT,
        ),
        "web fetcher now builds its client through the egress guard",
    ),
    C4Rule(
        "prompts/skills/",
        (ChangeClass.RUNTIME_BEHAVIOR,),
        ("skill prompt catalog (yaml) resolved at run time by the prompt registry (DEFAULT_PROMPT_CATALOG=prompts)"),
    ),
    C4Rule(
        "configs/pricing/",
        (
            ChangeClass.COMPOSITION_CONFIGURATION,
            ChangeClass.RUNTIME_BEHAVIOR,
        ),
        "model price table read at run time by the owner accounting factory (PRODUCT_PRICE_TABLE_PATH)",
    ),
    C4Rule(
        "benchmarks/token_optimization/",
        (ChangeClass.QUALIFICATION_INFRASTRUCTURE,),
        ("token-optimization benchmark fixtures read only by the fixture-dataset tests and diagnostics scripts"),
    ),
    C4Rule(
        "platform_proofs/scenarios/ai_incident_investigation/README.md",
        (ChangeClass.DOCUMENTATION_ONLY,),
        "proof scenario readme (exact path)",
    ),
    C4Rule(
        "platform_proofs/scenarios/ai_incident_investigation/application/decision_verification_stage.py",
        (ChangeClass.QUALIFICATION_INFRASTRUCTURE,),
        (
            "proof-library scenario stage: not shipped, imported only by the proof scenario and tests (exact "
            "path; siblings stay unknown)"
        ),
    ),
    C4Rule(
        "platform_proofs/scenarios/ai_incident_investigation/application/scenario.py",
        (ChangeClass.QUALIFICATION_INFRASTRUCTURE,),
        (
            "proof-library scenario stage: not shipped, imported only by the proof scenario and tests (exact "
            "path; siblings stay unknown)"
        ),
    ),
    C4Rule(
        "platform_proofs/scenarios/ai_incident_investigation/integration/",
        (ChangeClass.QUALIFICATION_INFRASTRUCTURE,),
        ("proof-library scenario integration validation: not shipped, imported only by the proof suite and tests"),
    ),
    C4Rule(
        "platform_proofs/test_domain/fake_publish/output/report.html",
        (ChangeClass.QUALIFICATION_INFRASTRUCTURE,),
        "generated proof output (exact path), removed from tracking by EDER-D-0040; not shipped",
    ),
    C4Rule(
        "platform_proofs/scenarios/indirect_prompt_injection/",
        (ChangeClass.QUALIFICATION_INFRASTRUCTURE,),
        "proof-library scenario: not shipped, imported only by the proof suite and tests",
    ),
    C4Rule(
        "platform_proofs/scenarios/verified_product_identification/",
        (ChangeClass.QUALIFICATION_INFRASTRUCTURE,),
        "proof-library scenario (data package, embedding bootstrap, proof-50 tooling): not shipped",
    ),
    C4Rule(
        "proof_infrastructure/governed_hybrid_knowledge_proof/",
        (ChangeClass.QUALIFICATION_INFRASTRUCTURE,),
        (
            "proof harness of the governed hybrid knowledge proof (runner, Docker scenarios, bootstrap, strict "
            "composition): not shipped (absent from pyproject packaging), no import from intergrax/, agents/ or "
            "applications/; enumerated per component, siblings of proof_infrastructure/ stay unknown"
        ),
    ),
    C4Rule(
        "conftest.py",
        (ChangeClass.QUALIFICATION_INFRASTRUCTURE,),
        ("root pytest configuration: test admission and a generated host signing secret fixture (exact path)"),
    ),
    C4Rule(
        ".env.example",
        (ChangeClass.COMPOSITION_CONFIGURATION,),
        (
            "example environment file; documents language, locale, region and timezone variables read by "
            "GlobalSettings (exact path)"
        ),
    ),
    C4Rule(
        "scripts/build/",
        (ChangeClass.COMPOSITION_CONFIGURATION,),
        (
            "Tier-3 application image builder: materializes a minimal Docker build context from the "
            "application pyproject"
        ),
    ),
    C4Rule(
        "scripts/check_no_upward_application_imports.py",
        (ChangeClass.QUALIFICATION_INFRASTRUCTURE,),
        "import-boundary checker run by gates (exact path)",
    ),
    C4Rule(
        "scripts/claude/",
        (ChangeClass.QUALIFICATION_INFRASTRUCTURE,),
        "Claude Code profile helpers and settings; run by the operator tooling only",
    ),
    C4Rule(
        "scripts/cursor/",
        (ChangeClass.QUALIFICATION_INFRASTRUCTURE,),
        "Cursor factory, integrator and worktree helpers; run by the operator tooling only",
    ),
    C4Rule(
        "scripts/hooks/",
        (ChangeClass.QUALIFICATION_INFRASTRUCTURE,),
        "agent stop, guard and reconcile hooks; run by agent hosts only",
    ),
    C4Rule(
        "scripts/observer/",
        (ChangeClass.QUALIFICATION_INFRASTRUCTURE,),
        "autonomy observer (store, sources, report); not imported by shipped code",
    ),
    C4Rule(
        "scripts/demo/",
        (ChangeClass.QUALIFICATION_INFRASTRUCTURE,),
        "factory demo pipeline copied by tests/unit/demo; not shipped",
    ),
    C4Rule(
        "scripts/demob/",
        (ChangeClass.QUALIFICATION_INFRASTRUCTURE,),
        "factory E2E demo helpers used by tests/unit/demob; not shipped",
    ),
    C4Rule(
        "scripts/docs/",
        (ChangeClass.QUALIFICATION_INFRASTRUCTURE,),
        "documentation maintenance and validation scripts",
    ),
    C4Rule(
        "scripts/proof/dg001b4_pre_b5_qualification_contracts.py",
        (ChangeClass.QUALIFICATION_INFRASTRUCTURE,),
        "DG-001B qualification support helper (exact path)",
    ),
    C4Rule(
        "scripts/proof/dg001b_r5_qualification_support.py",
        (ChangeClass.QUALIFICATION_INFRASTRUCTURE,),
        "DG-001B R5 qualification support helper (exact path)",
    ),
    C4Rule(
        "scripts/proof/dg001d_r4_qualification_support.py",
        (ChangeClass.QUALIFICATION_INFRASTRUCTURE,),
        "DG-001D R4 qualification support helper (exact path)",
    ),
    C4Rule(
        "scripts/release/",
        (ChangeClass.QUALIFICATION_INFRASTRUCTURE,),
        "release reports, gates and golden record writers; run by release tooling only",
    ),
    C4Rule(
        ".agents/",
        (ChangeClass.QUALIFICATION_INFRASTRUCTURE,),
        (
            "agent-host configuration: rules and skills markdown, hooks.json and guard hook scripts run by "
            "the agent host; no effect on shipped code"
        ),
    ),
    C4Rule(
        ".codex/",
        (ChangeClass.QUALIFICATION_INFRASTRUCTURE,),
        ("Codex agent configuration, plugin skills and guard hook run by the agent host; no effect on shipped code"),
    ),
    C4Rule(
        ".claude/agents/",
        (ChangeClass.DOCUMENTATION_ONLY,),
        (
            "agent instruction artifacts (markdown); read by agent tooling only, not imported by intergrax/, "
            "agents/, applications/"
        ),
    ),
    C4Rule(
        ".cursor/agents/",
        (ChangeClass.DOCUMENTATION_ONLY,),
        (
            "agent instruction artifacts (markdown); read by agent tooling only, not imported by intergrax/, "
            "agents/, applications/"
        ),
    ),
    C4Rule(
        ".cursor/publication/",
        (ChangeClass.DOCUMENTATION_ONLY,),
        "delivery-wave publication records (json: wave, branch, base_sha); read by agent tooling only",
    ),
    C4Rule(
        ".cursor/cli.json",
        (ChangeClass.QUALIFICATION_INFRASTRUCTURE,),
        "Cursor CLI permission allow-list (exact path)",
    ),
    C4Rule(
        ".cursor/hooks.json",
        (ChangeClass.QUALIFICATION_INFRASTRUCTURE,),
        "Cursor hook registration (exact path)",
    ),
    C4Rule(
        ".cursorignore",
        (ChangeClass.QUALIFICATION_INFRASTRUCTURE,),
        "editor indexing exclusion list (exact path)",
    ),
    C4Rule(
        ".cursorindexingignore",
        (ChangeClass.QUALIFICATION_INFRASTRUCTURE,),
        "editor indexing exclusion list (exact path)",
    ),
    C4Rule(
        ".githooks/",
        (ChangeClass.QUALIFICATION_INFRASTRUCTURE,),
        "local pre-commit and pre-push hook scripts; run by git only",
    ),
    C4Rule(
        ".tmp/proof/AHS-XP-02/",
        (ChangeClass.QUALIFICATION_INFRASTRUCTURE,),
        "former location of one proof's run script and evidence (moved under docs/); the rule stays "
        "because the pinned range still holds the paths; not imported by any code",
    ),
    C4Rule(
        "AGENTS.override.md",
        (ChangeClass.DOCUMENTATION_ONLY,),
        "agent instruction markdown (exact path)",
    ),
    C4Rule(
        "GEMINI.md",
        (ChangeClass.DOCUMENTATION_ONLY,),
        "agent instruction markdown (exact path)",
    ),
    C4Rule(
        "coordination/adaptive-harness-evolution/",
        (ChangeClass.DOCUMENTATION_ONLY,),
        "file-exchange markdown records only (no code, no import)",
    ),
    C4Rule(
        "coordination/arch-freeze/",
        (ChangeClass.DOCUMENTATION_ONLY,),
        "file-exchange markdown records only (no code, no import)",
    ),
    C4Rule(
        "coordination/enterprise-campaign/",
        (ChangeClass.DOCUMENTATION_ONLY,),
        "file-exchange markdown records only (no code, no import)",
    ),
    C4Rule(
        "coordination/intelligence/",
        (ChangeClass.DOCUMENTATION_ONLY,),
        "file-exchange markdown records only (no code, no import)",
    ),
    C4Rule(
        "coordination/ARCHITECT_COORDINATOR_INSTRUCTIONS.md",
        (ChangeClass.DOCUMENTATION_ONLY,),
        "file-exchange markdown (exact path)",
    ),
    C4Rule(
        "coordination/README.md",
        (ChangeClass.DOCUMENTATION_ONLY,),
        "file-exchange markdown (exact path)",
    ),
    C4Rule(
        "coordination/REPORT_TEMPLATE.md",
        (ChangeClass.DOCUMENTATION_ONLY,),
        "file-exchange markdown (exact path)",
    ),
    C4Rule(
        "coordination/SPEC_TEMPLATE.md",
        (ChangeClass.DOCUMENTATION_ONLY,),
        "file-exchange markdown (exact path)",
    ),
    # AFS-W6-11-P66: exact-path entries for paths changed since the accepted baseline; siblings stay unknown.
    C4Rule(
        "applications/README.md",
        (ChangeClass.DOCUMENTATION_ONLY,),
        "markdown overview of the applications tree; no code reads it (exact path)",
    ),
    C4Rule(
        "intergrax_product_catalog.json",
        (ChangeClass.COMPOSITION_CONFIGURATION,),
        (
            "repository product catalog declaration: the shipped CLI (intergrax/applications/cli/product_catalog.py) "
            "reads it and imports the named registration module of applications/ (exact path)"
        ),
    ),
    C4Rule(
        "platform_proofs/scenarios/enterprise_payment_uncertainty_recovery/README.md",
        (ChangeClass.DOCUMENTATION_ONLY,),
        "proof scenario readme (exact path)",
    ),
    C4Rule(
        "platform_proofs/scenarios/enterprise_payment_uncertainty_recovery/docs/ERL_QUAL_004_FULL_EXECUTION_INTEGRATION.md",
        (ChangeClass.DOCUMENTATION_ONLY,),
        "proof scenario markdown (exact path)",
    ),
    C4Rule(
        "platform_proofs/scenarios/enterprise_payment_uncertainty_recovery/docs/ERL_QUAL_004_TRACING_INTEGRATION.md",
        (ChangeClass.DOCUMENTATION_ONLY,),
        "proof scenario markdown (exact path)",
    ),
    C4Rule(
        "platform_proofs/scenarios/enterprise_payment_uncertainty_recovery/application/execution/__init__.py",
        (ChangeClass.QUALIFICATION_INFRASTRUCTURE,),
        (
            "proof-library scenario package exports: not packaged in the wheel, imported only by the scenario and "
            "tests; intergrax/ names the scenario only as a surface id string (exact path)"
        ),
    ),
    C4Rule(
        "platform_proofs/scenarios/enterprise_payment_uncertainty_recovery/composition/__init__.py",
        (ChangeClass.QUALIFICATION_INFRASTRUCTURE,),
        (
            "proof-library scenario lab composition package: not packaged in the wheel, imported only by the "
            "scenario and tests (exact path)"
        ),
    ),
    C4Rule(
        "platform_proofs/scenarios/enterprise_payment_uncertainty_recovery/composition/lab_execution.py",
        (ChangeClass.QUALIFICATION_INFRASTRUCTURE,),
        (
            "proof-library scenario lab composition root: not packaged in the wheel, imported only by tests; "
            "intergrax/ names the scenario only as a surface id string (exact path)"
        ),
    ),
    C4Rule(
        "platform_proofs/scenarios/enterprise_payment_uncertainty_recovery/external_payment/tests/conftest.py",
        (ChangeClass.QUALIFICATION_INFRASTRUCTURE,),
        "scenario-local pytest fixtures (exact path)",
    ),
    C4Rule(
        "platform_proofs/scenarios/enterprise_payment_uncertainty_recovery/external_payment/tests/"
        "test_scenario_payment_workflow_port.py",
        (ChangeClass.QUALIFICATION_INFRASTRUCTURE,),
        "scenario-local boundary test (exact path)",
    ),
    # AFS-W7-05-P265: exact-path entries for paths changed since the previous M3 candidate.
    C4Rule(
        "applications/TIER3_READINESS.md",
        (ChangeClass.DOCUMENTATION_ONLY,),
        "applications readiness note (exact path)",
    ),
    C4Rule(
        "intergrax/capability_catalog/__init__.py",
        (ChangeClass.CONTRACT,),
        "public exports of the capability catalog (exact path)",
    ),
    C4Rule(
        "intergrax/capability_catalog/federation.py",
        (ChangeClass.RUNTIME_BEHAVIOR,),
        "federated catalog read model (exact path)",
    ),
    C4Rule(
        "intergrax/capability_catalog/snapshot.py",
        (ChangeClass.RUNTIME_BEHAVIOR,),
        "federated catalog snapshot (exact path)",
    ),
    C4Rule(
        "intergrax/capability_catalog/snapshot_cache.py",
        (ChangeClass.RUNTIME_BEHAVIOR,),
        "catalog snapshot cache plugins (exact path)",
    ),
    C4Rule(
        "intergrax/codecraft/__init__.py",
        (ChangeClass.CONTRACT,),
        "codecraft exports; compatibility re-export moved to the contracts module (exact path)",
    ),
    C4Rule(
        "intergrax/codecraft/profile.py",
        (ChangeClass.CONTRACT,),
        "removed module; compatibility re-export moved to the contracts module (exact path)",
    ),
    C4Rule(
        "intergrax/codecraft/static_gate.py",
        (ChangeClass.SECURITY_GOVERNANCE_TENANT,),
        "static code gate before sandbox execution (exact path)",
    ),
    C4Rule(
        "intergrax/codecraft/test_runner.py",
        (ChangeClass.RUNTIME_BEHAVIOR,),
        "craft test command run in the sandbox (exact path)",
    ),
    C4Rule(
        "intergrax/core/memory_bootstrap.py",
        (
            ChangeClass.RUNTIME_BEHAVIOR,
            ChangeClass.SECURITY_GOVERNANCE_TENANT,
        ),
        "memory store plugin bootstrap; admits plugin provenance (exact path)",
    ),
    C4Rule(
        "intergrax/integrations/core/__init__.py",
        (ChangeClass.CONTRACT,),
        "integration core exports; compatibility re-export moved to the contracts module (exact path)",
    ),
    C4Rule(
        "intergrax/integrations/core/binding.py",
        (ChangeClass.CONTRACT,),
        "removed module; compatibility re-export moved to the contracts module (exact path)",
    ),
    C4Rule(
        "intergrax/integrations/core/defaults.py",
        (ChangeClass.CONTRACT,),
        "removed module; compatibility re-export moved to the contracts module (exact path)",
    ),
    C4Rule(
        "intergrax/integrations/core/slug.py",
        (ChangeClass.COMPOSITION_CONFIGURATION,),
        "integration slug resolution for the open catalog (exact path)",
    ),
    C4Rule(
        "intergrax/integrations/credentials/scope_validation.py",
        (ChangeClass.SECURITY_GOVERNANCE_TENANT,),
        "scoped credential grant validation (exact path)",
    ),
)

_TOOLS = "tests/unit/runtime/nexus/tools"
C4_CLASS_REGRESSIONS: Final[dict[ChangeClass, tuple[str, ...]]] = {
    ChangeClass.DOCUMENTATION_ONLY: (
        "tests/qualification/ebh_7/test_ebh_7_b6_f10_f11_corrective_gates.py::test_b6_f10_matrix_markdown_matches_generated",
    ),
    ChangeClass.QUALIFICATION_INFRASTRUCTURE: (
        "tests/qualification/ebh_7/test_ebh_7_p03_b5_immutable_gates.py",
        "tests/qualification/ebh_7/test_ebh_7_b6_f10_certification_adversarial.py",
    ),
    ChangeClass.CONTRACT: ("tests/unit/architecture/test_ebh_2a_public_contract_boundary_gate.py",),
    ChangeClass.OWNER_AUTHORITY: ("tests/unit/runtime/architecture/test_ee_final_arch_owner_uniqueness.py",),
    ChangeClass.COMPOSITION_CONFIGURATION: (
        "tests/qualification/config_x/test_config_x_final_reconciliation_gates.py",
        "tests/qualification/ebh_5/test_ebh_5_l2_integrity_gates.py",
    ),
    ChangeClass.RUNTIME_BEHAVIOR: (
        f"{_TOOLS}/test_runtime_tool_invoker_policy.py",
        f"{_TOOLS}/test_runtime_tool_invoker_dependency_admission.py",
        f"{_TOOLS}/test_tool_runtime_scope_enforcement.py",
    ),
    ChangeClass.SECURITY_GOVERNANCE_TENANT: (
        f"{_TOOLS}/test_runtime_tool_invoker_cross_tenant.py",
        "tests/unit/runtime/security/test_tenant_scope.py",
        "tests/qualification/ebh_7/tenant_platform_e2e/test_ebh7_integrated_tenant_boundary_proofs.py",
    ),
    ChangeClass.STATE_RECOVERY: (
        "tests/qualification/ebh_7/test_ebh_7_terminal_rpl_gates.py::test_ebh7_fixed_substrate_rpl_positive",
        "tests/qualification/ebh_7/test_ebh_7_terminal_rpl_gates.py::test_ebh7_fixed_substrate_rpl_negative",
    ),
    ChangeClass.VENDOR_BACKEND: (
        "tests/qualification/ebh_7/test_ebh_7_int2e_bundle_regression.py",
        "tests/qualification/ebh_5/test_ebh_5_behavioral_package_c_v2.py",
    ),
    ChangeClass.UNKNOWN: (),
}


# --- Parsers (pure; injectable text) ----------------------------------------------------------------------------


def _read(rel: str) -> str:
    path = _REPO / rel
    return path.read_text(encoding="utf-8") if path.is_file() else ""


def _git(*args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=_REPO, text=True).strip()


def _is_ancestor(ancestor: str, head: str) -> bool:
    proc = subprocess.run(["git", "merge-base", "--is-ancestor", ancestor, head], cwd=_REPO, capture_output=True)
    return proc.returncode == 0


def parse_frz_families(checklist_text: str) -> tuple[str, ...]:
    return tuple(sorted({m.group(1) for m in _FRZ_ID_RE.finditer(checklist_text)}))


def parse_ecap_closing_stages(ecap_text: str) -> dict[str, tuple[str, ...]]:
    stages: dict[str, tuple[str, ...]] = {}
    current: str | None = None
    for line in ecap_text.splitlines():
        header = _ECAP_FAMILY_HEADER_RE.match(line)
        if header:
            current = header.group(1)
            continue
        closing = _ECAP_CLOSING_RE.match(line)
        if closing and current and current not in stages:
            stage_cell = closing.group(1).split(";", 1)[0]
            stages[current] = tuple(_CLOSING_STAGE_TOKEN_RE.findall(stage_cell))
    return stages


def parse_roadmap_stage_rows(roadmap_text: str) -> tuple[dict[str, int], frozenset[str]]:
    """Stage status table rows: ``| **STAGE** | name | scope | [ ]/[x] status |`` (first occurrence wins)."""
    order: dict[str, int] = {}
    closed: set[str] = set()
    for index, line in enumerate(roadmap_text.splitlines()):
        match = _ROADMAP_STAGE_ROW_RE.match(line)
        if not match:
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        status = _ROADMAP_STATUS_MARK_RE.search(cells[-1]) if len(cells) == 4 else None
        stage = match.group(1)
        if status is None or stage in order:
            continue
        order[stage] = index
        if status.group(1) == "x":
            closed.add(stage)
    return order, frozenset(closed)


def parse_roadmap_vbn_domains(roadmap_text: str) -> tuple[tuple[int, str], ...]:
    lines = roadmap_text.splitlines()
    start = next((i for i, ln in enumerate(lines) if ln.startswith("#### Mandatory domain taxonomy")), None)
    if start is None:
        return ()
    domains: list[tuple[int, str]] = []
    for line in lines[start + 1 :]:
        if line.startswith("#### ") or line.startswith("Per-concern record fields"):
            break
        match = _ROADMAP_VBN_RE.match(line.strip())
        if match:
            domains.append((int(match.group(1)), match.group(2).strip()))
    return tuple(domains)


def parse_agents_tiers(agents_text: str) -> tuple[TierRecord, ...]:
    tiers: list[TierRecord] = []
    for line in agents_text.splitlines():
        found = _TIER_LINE_RE.findall(line)
        if len(found) >= 4:
            for tier_no, root in found:
                if tier_no in ("0", "1"):
                    forbidden = ("agents", "applications")
                elif tier_no == "2":
                    forbidden = ("applications",)
                else:
                    forbidden = ()
                tiers.append(TierRecord(f"Tier-{tier_no}", root, forbidden))
            break
    return tuple(tiers)


def parse_ebh7_family_matrix_ids(matrix_text: str) -> tuple[str, ...]:
    return tuple(m.group(1) for ln in matrix_text.splitlines() if (m := _EBH7_FAMILY_ROW_RE.match(ln)))


def parse_dup_class_doc_results(doc_text: str) -> dict[str, str]:
    return {m.group(1): m.group(2) for ln in doc_text.splitlines() if (m := _DUP_CLASS_ROW_RE.match(ln))}


def scan_tier_import_violations(tiers: tuple[TierRecord, ...]) -> tuple[tuple[str, str], ...]:
    violations: list[tuple[str, str]] = []
    for tier in tiers:
        if not tier.forbidden_top_level_imports or tier.tier_id == "Tier-1":
            continue
        for path in sorted((_REPO / tier.root).rglob("*.py")):
            rel = path.relative_to(_REPO).as_posix()
            tree = ast.parse(path.read_text(encoding="utf-8-sig"), filename=rel)
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    modules = [alias.name for alias in node.names]
                elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                    modules = [node.module]
                else:
                    continue
                for module in modules:
                    if module.split(".", 1)[0] in tier.forbidden_top_level_imports:
                        violations.append((rel, module))
    return tuple(sorted(set(violations)))


def profile_argv_from_command(command: str) -> tuple[str, ...]:
    parts = shlex.split(command, posix=False)
    if parts[:3] == ["uv", "run", "pytest"]:
        return tuple(parts[3:])
    if parts[:1] == ["pytest"]:
        return tuple(parts[1:])
    raise AssertionError(f"Unrecognized pytest profile command: {command!r}")


def _identity_allowlist() -> Callable[[str], bool]:
    spec = importlib.util.spec_from_file_location("_ebh7_p03_identity", _REPO / _IDENTITY_SCRIPT_REL)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module._path_allowed


def executable_identity_violations(test_execution_sha: str, head_sha: str) -> tuple[str, ...]:
    if test_execution_sha == head_sha:
        return ()
    if not _is_ancestor(test_execution_sha, head_sha):
        return (f"TEST_EXECUTION_SHA {test_execution_sha} is not an ancestor of executed HEAD {head_sha}",)
    allowed = _identity_allowlist()
    changed = _git("diff", "--name-only", test_execution_sha, head_sha).splitlines()
    return tuple(p for p in (c.strip() for c in changed) if p and not allowed(p))


# --- In-process validators (real execution @ HEAD) --------------------------------------------------------------


def _run_checks(checks: dict[str, Callable[[], None]]) -> dict[str, str]:
    failures: dict[str, str] = {}
    for name, check in checks.items():
        try:
            check()
        except AssertionError as exc:
            failures[name] = str(exc)[:300] or "assertion failed"
    return failures


def _in_process_checks() -> dict[str, Callable[[], None]]:
    from tests.qualification.dup_x._closed_world_inventory import (
        COMPOSITION_ROOT_HINTS,
        assert_dup_x_closed_world_integrity,
        discover_application_host_factory_paths,
        discover_integration_env_slug_reads_outside_factory,
        discover_normative_composition_root_union,
        discover_production_tools_base_imports,
    )
    from tests.qualification.ebh_5._inventory_closed_world_validation import inventory_validation_errors
    from tests.qualification.ebh_5._replaceability_matrix import undocumented_qualified_rows
    from tests.qualification.ebh_6._config_x_reconciliation import assert_ebh6_config_x_fully_reconciled
    from tests.qualification.ebh_6._findings_register import count_prohibited_unresolved, count_unclassified

    def _expect_empty(label: str, value: object) -> None:
        assert not value, f"{label}: {sorted(value)[:5] if isinstance(value, (set, frozenset)) else value}"

    def _composition_union() -> None:
        union = discover_normative_composition_root_union()
        assert COMPOSITION_ROOT_HINTS[0] in union, "composition root union lacks canonical hint"

    def _tier3_census() -> None:
        assert len(discover_application_host_factory_paths()) >= 9, "Tier-3 host factory census < 9"

    def _ebh6_unclassified() -> None:
        assert count_unclassified() == 0, f"EBH-6 unclassified={count_unclassified()}"

    def _ebh6_prohibited() -> None:
        assert count_prohibited_unresolved() == 0, f"EBH-6 PROHIBITED unresolved={count_prohibited_unresolved()}"

    return {
        "dup_x.closed_world_integrity": assert_dup_x_closed_world_integrity,
        "dup_x.composition_root_union": _composition_union,
        "dup_x.tier3_host_factory_census": _tier3_census,
        "dup_x.env_slug_reads_outside_factory": lambda: _expect_empty(
            "env slug reads outside factory", discover_integration_env_slug_reads_outside_factory()
        ),
        "dup_x.production_tools_base_imports": lambda: _expect_empty(
            "production tools_base imports", discover_production_tools_base_imports()
        ),
        "ebh5.inventory_closed_world": lambda: _expect_empty("inventory errors", inventory_validation_errors()),
        "ebh5.qualified_proof_integrity": lambda: _expect_empty("invalid QUALIFIED", undocumented_qualified_rows()),
        "ebh6.unclassified_zero": _ebh6_unclassified,
        "ebh6.prohibited_unresolved_zero": _ebh6_prohibited,
        "config_x.head_reconciled_54": assert_ebh6_config_x_fully_reconciled,
    }


def _dup_counters() -> dict[str, int]:
    from tests.qualification.dup_x import _findings_register as reg

    return {
        "unresolved_duplicate_blockers": reg.count_unresolved_duplicate_blockers(),
        "unresolved_shadow_authority": reg.count_unresolved_shadow_authority(),
        "open_gaps": reg.count_open_gaps(),
        "open_candidates": reg.count_open_candidates(),
        "unclassified_candidates": reg.count_unclassified_candidates(),
        "open_bypass": reg.count_open_bypass_unresolved(),
        "retained_parallel_without_dossier": len(reg.retained_parallel_without_dossier()),
        "unknown_reachability": len(reg.findings_with_unknown_reachability()),
    }


def _dup_records() -> tuple[DupRecord, ...]:
    from tests.qualification.dup_x._findings_register import DUP_X_CANDIDATE_RECORDS, DUP_X_FINDING_RECORDS

    rows = [DupRecord(r.finding_id, r.dup_classes, r.status.value) for r in DUP_X_FINDING_RECORDS]
    rows.extend(DupRecord(r.candidate_id, r.dup_classes, r.status.value) for r in DUP_X_CANDIDATE_RECORDS)
    return tuple(rows)


def _vendor_concerns() -> tuple[VendorConcern, ...]:
    from tests.qualification.ebh_5._vendor_backend_inventory import VENDOR_BACKEND_DEPENDENCY_INVENTORY

    return tuple(
        VendorConcern(
            concern_id=r.concern_id,
            domain=r.domain.value,
            semantic_owner=r.semantic_owner,
            composition_owner=r.composition_selection_owner,
            classification=r.extensibility_classification.value,
            structural_evidence=r.structural_replaceability_evidence_id,
            outstanding_debt=r.outstanding_debt,
        )
        for r in VENDOR_BACKEND_DEPENDENCY_INVENTORY
    )


def _domain_na() -> dict[str, DomainNaDisposition]:
    from tests.qualification.ebh_5._roadmap_domain_na_evidence import roadmap_domain_na_dispositions

    return {
        d.domain.value: DomainNaDisposition(d.domain.value, d.kind, d.discovery_paths, d.rationale)
        for d in roadmap_domain_na_dispositions()
    }


def _ebh6_families() -> tuple[FamilyRecord, ...]:
    from tests.qualification.ebh_6._family_catalog import EBH6_FAMILY_CATALOG

    return tuple(FamilyRecord(r.family_id, r.primary_historical_owner, r.gate_test_ids) for r in EBH6_FAMILY_CATALOG)


def _rf_families() -> tuple[ResponsibilityFamily, ...]:
    from tests.qualification.dup_x._closed_world_inventory import DUP_X_RESPONSIBILITY_FAMILIES

    return tuple(
        ResponsibilityFamily(r.family_id, r.canonical_owner_doc, r.implementation_owner_path, r.composition_root)
        for r in DUP_X_RESPONSIBILITY_FAMILIES
    )


def _path_resolves(rel: str) -> bool:
    if "*" in rel:
        return any(_REPO.glob(rel))
    return (_REPO / rel.split("#", 1)[0]).exists()


def _referenced_paths(inputs_paths: list[str]) -> frozenset[str]:
    return frozenset(p for p in inputs_paths if p and _path_resolves(p))


@lru_cache(maxsize=1)
def cached_canonical_f10_inputs() -> F10Inputs:
    """Single in-process build per pytest session; callers derive variants via ``dataclasses.replace``."""
    return build_canonical_f10_inputs()


def build_canonical_f10_inputs() -> F10Inputs:
    from tests.qualification.dup_x._findings_register import DUP_CLASSES
    from tests.qualification.ebh_5._vendor_backend_types import RoadmapVendorDomain
    from tests.qualification.ebh_7._constants import EBH7_AUTHORIZED_BASELINE_SHA, EBH7_PARENT_REPLAY_ACCEPTANCE_SHA

    manifest = json.loads(_read(MANIFEST_REL))
    test_sha = manifest["TEST_EXECUTION_SHA"]
    head = _git("rev-parse", "HEAD")
    roadmap = _read(ROADMAP_REL)
    order, closed = parse_roadmap_stage_rows(roadmap)
    tiers = parse_agents_tiers(_read(AGENTS_REL))
    rf_families = _rf_families()
    ebh6 = _ebh6_families()
    accepted = EBH7_PARENT_REPLAY_ACCEPTANCE_SHA
    ancestry = {
        (DUP_X_INDEPENDENT_ACCEPTANCE_SHA, test_sha): _is_ancestor(DUP_X_INDEPENDENT_ACCEPTANCE_SHA, test_sha),
        (accepted, EBH7_AUTHORIZED_BASELINE_SHA): _is_ancestor(accepted, EBH7_AUTHORIZED_BASELINE_SHA),
        (EBH7_AUTHORIZED_BASELINE_SHA, test_sha): _is_ancestor(EBH7_AUTHORIZED_BASELINE_SHA, test_sha),
        (accepted, test_sha): _is_ancestor(accepted, test_sha),
    }
    candidate_paths: list[str] = [t.root for t in tiers]
    candidate_paths += [e.evidence_doc for e in TIER_IMPORT_EXCEPTIONS]
    for rf in rf_families:
        candidate_paths += [rf.owner_doc, rf.implementation_path, rf.composition_root]
    for delta in RF_OWNER_DELTA.values():
        candidate_paths += [delta.owner_doc, delta.implementation_path]
    na = _domain_na()
    for disposition in na.values():
        candidate_paths += list(disposition.discovery_paths)
    nodes = [n for f in ebh6 for n in f.gate_nodes]
    nodes += [n for regs in C4_CLASS_REGRESSIONS.values() for n in regs]
    candidate_paths += [n.split("::", 1)[0] for n in nodes]
    return F10Inputs(
        head_sha=head,
        test_execution_sha=test_sha,
        identity_violations=executable_identity_violations(test_sha, head),
        profile_argv=profile_argv_from_command(manifest["pytest_profile"]["command"]),
        in_process_failures=_run_checks(_in_process_checks()),
        frz_families=parse_frz_families(_read(FRZ_CHECKLIST_REL)),
        ecap_closing_stages=parse_ecap_closing_stages(_read(ECAP_PROTOCOL_REL)),
        roadmap_stage_order=order,
        roadmap_closed_stages=closed,
        ebh6_families=ebh6,
        ebh7_family_matrix_ids=parse_ebh7_family_matrix_ids(_read(EBH7_FAMILY_MATRIX_REL)),
        rollup_families=dict(ROLLUP_FAMILIES),
        tiers=tiers,
        tier_import_violations=scan_tier_import_violations(tiers),
        tier_import_exceptions=TIER_IMPORT_EXCEPTIONS,
        dup_classes=DUP_CLASSES,
        dup_class_doc_results=parse_dup_class_doc_results(_read(DUP_X_CLASS_MATRIX_REL)),
        dup_records=_dup_records(),
        rf_families=rf_families,
        rf_owner_delta=dict(RF_OWNER_DELTA),
        c2_surfaces=C2_NORMATIVE_SURFACES,
        dup_counters=_dup_counters(),
        roadmap_vbn_domains=parse_roadmap_vbn_domains(roadmap),
        vbn_domains=tuple(d.value for d in RoadmapVendorDomain),
        vendor_concerns=_vendor_concerns(),
        domain_na=na,
        accepted_baseline_sha=accepted,
        authorized_baseline_sha=EBH7_AUTHORIZED_BASELINE_SHA,
        ancestry=ancestry,
        changed_paths=tuple(p for p in _git("diff", "--name-only", accepted, test_sha).splitlines() if p.strip()),
        c4_rules=C4_RULES,
        c4_class_regressions=dict(C4_CLASS_REGRESSIONS),
        report_text=_read(ECAP_REPORT_REL),
        matrix_disk_text=_read(F10_MATRIX_REL),
        existing_paths=_referenced_paths(candidate_paths),
        c1_closed_stage_family_evidence=dict(C1_CLOSED_STAGE_FAMILY_EVIDENCE),
    )
