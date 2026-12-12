# © Artur Czarnecki. All rights reserved.

"""Declared entry symbols of the NOT_COMPOSED capabilities gated by the closed-world check (AFS-W2-03).

The NOT_COMPOSED mark itself lives in the composition manifest (``not_composed`` rows). This table only
declares, per marked EX id, which entry symbols must stay unreferenced in production code and where
they are defined. Adding a capability here requires its mark in the manifest.
"""

from __future__ import annotations

from scripts.gates.not_composed_closed_world import KIND_ATTR_ASSIGN, KIND_KEYWORD, KIND_METHOD, KIND_SYMBOL, Entry

_ADMIN = "intergrax/agent_distribution/admin_service.py"
_ART = "intergrax/runtime/nexus/artifacts"
_EMERGENCY = "intergrax/agent_distribution/emergency_revocation_response.py"
_LIFECYCLE = "intergrax/skills/host_lifecycle.py"
_LLM_SHARED = "intergrax/applications/_shared/llm_resolver.py"

DECLARATIONS: dict[str, tuple[Entry, ...]] = {
    "EX-D1-03": (
        Entry(KIND_METHOD, "respond_to_emergency_revocation", (_ADMIN,), owner="AgentPlatformAdminService"),
        Entry(KIND_SYMBOL, "scan_active_security_revocation_impacts", (_EMERGENCY,)),
    ),
    "EX-D1-05": (
        Entry(KIND_METHOD, "mark_retired", ("intergrax/runtime/registry/agent_registry.py",), owner="AgentRegistry"),
    ),
    "EX-D1-06": (
        Entry(KIND_SYMBOL, "SkillHostLifecycleService", (_LIFECYCLE,)),
        Entry(KIND_METHOD, "disable_skill", (_LIFECYCLE,), owner="SkillHostLifecycleService"),
        Entry(KIND_METHOD, "remove_skill", (_LIFECYCLE,), owner="SkillHostLifecycleService"),
        Entry(KIND_METHOD, "upgrade_skill", (_LIFECYCLE,), owner="SkillHostLifecycleService"),
    ),
    "EX-D2-03": (
        Entry(KIND_SYMBOL, "register_memory_retention_sweep_task", ("intergrax/memory/retention_sweep.py",)),
        Entry(
            KIND_SYMBOL,
            "register_reindex_queue_hook",
            ("intergrax/rag/governance/embedding_version_policy.py", "intergrax/rag/governance/__init__.py"),
        ),
        Entry(
            KIND_KEYWORD,
            "RetrievalService",
            ("intergrax/rag/retrieval/retrieval_service.py",),
            keyword="source_observer",
        ),
    ),
    "EX-D3-02": (
        Entry(KIND_KEYWORD, "resolve_llm_adapter", (_LLM_SHARED,), keyword="required_llm_features"),
        Entry(
            KIND_KEYWORD,
            "resolve_llm_adapter",
            ("intergrax/runtime/wiring/llm_resolver.py", _LLM_SHARED),
            keyword="required_llm_features",
        ),
        Entry(KIND_KEYWORD, "AgentPlatformAdminService", (_ADMIN,), keyword="llm_profile_source"),
    ),
    "EX-D5-02": (
        Entry(
            KIND_SYMBOL,
            "build_eval_run_evidence_report",
            ("intergrax/runtime/evidence/eval_evidence_contracts.py",),
        ),
        Entry(KIND_SYMBOL, "read_eval_run_evidence", ("intergrax/runtime/evidence/eval_evidence_contracts.py",)),
    ),
    "EX-D7-02": (
        Entry(
            KIND_KEYWORD,
            "DocumentStoreTaskWorker",
            ("intergrax/queueing/providers/document_store/colocated_worker.py",),
            keyword="retry_policy",
        ),
    ),
    "EX-D8-02": (
        Entry(KIND_SYMBOL, "ArtifactReferenceResolver", (f"{_ART}/context_reference.py",)),
        Entry(KIND_METHOD, "issue_download_url", (f"{_ART}/governed_access.py",), owner="GovernedArtifactReadPort"),
        Entry(
            KIND_ATTR_ASSIGN,
            "RuntimeContext",
            ("intergrax/runtime/execution/agent_runtime_context.py",),
            keyword="artifact_store",
        ),
        Entry(
            KIND_KEYWORD,
            "RuntimeContext",
            ("intergrax/runtime/execution/agent_runtime_context.py",),
            keyword="artifact_store",
        ),
    ),
}
