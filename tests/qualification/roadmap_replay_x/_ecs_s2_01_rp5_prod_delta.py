# © Artur Czarnecki. All rights reserved.

"""ECS-S2-01-RP5 production delta dispositions: what AFS-W2-08-P46 (#1814) does not row truthfully.

At the fixed base below the gate's own functions (``_row_head_freshness``) were run per path: a path whose P46
row already covers its latest change has no row here (P46 owns it). The rows kept here are the two EC03 paths
(``presets.py``, ``lab_reference_agent_runtime.py``: the EC03 pin stops P46 from rowing them) and ten paths
changed after the P46 rows or never rowed by P46 (#1810 profile-resolution durability and document-store
adapters, #1818 experiment budget, search controller and root execution port). Each row names the causing
change, the semantic change read from the real diff and a witness test file. The two EC03 rows are additive:
they claim the later change only and no EC03 ``witness=PASS`` (see ``REPIN_5.md``).
"""

from __future__ import annotations

from typing import Final

# `development` at `01ba0eda4` (merged into this branch), the fixed base of ECS-S2-01-RP5. It contains the latest
# change of each path below (the causing commits are named per row). Path-exact; not an independent replay.
ECS_S2_01_RP5_QUALIFICATION_HEAD: Final[str] = "01ba0eda4c89f77166d63f49c862324d357a9fbc"

_NT13: Final[str] = "tests/unit/applications/test_nt13_unconsumed_profile_values_refused.py"
_DEPLOY: Final[str] = "tests/unit/runtime/architecture/test_audit_ideal_depth_gate.py"
_RR: Final[str] = "tests/unit/runtime/nexus/test_routing_hooks_through_evidence_wrapper.py"

_P12_DERIVATION: Final[str] = "tests/unit/applications/test_effective_profile_store_durability_derivation.py"
_P12_RESTART: Final[str] = "tests/unit/applications/test_document_store_provider_restart_durability.py"
_P47_BUDGET: Final[str] = "tests/unit/runtime/adaptive/agent_design_search/test_w5_experiment_budget.py"
_XP01_PORT: Final[str] = "tests/unit/runtime/task/test_root_execution_port.py"

_P41: Final[str] = (
    "AFS-W2-08-P41 #1808 (import hygiene of runtime/execution: function-local imports moved to module level, "
    "typing and formatting only)"
)

ECS_S2_01_RP5_PROD_DELTA_BATCHES: Final[tuple[tuple[str, str, str], ...]] = (
    # --- #1788 AFS-W3-23-P4 (9fbd1768d): NT-13 unconsumed profile values, business agent deployment key
    (
        "intergrax/applications/contracts/environment_profile/presets.py",
        "AFS-W3-23-P4 #1788: build_harness_production_defaults sets delegated_invocation_correlation_durability to "
        "DISABLED; build_product_defaults no longer requests REQUIRED durability or tenant_fairness_quotas_enabled "
        "(no production consumer, NT-13) and builds its deployment through _business_agents_deployment(), which "
        "keeps business agent deployment on via BusinessAgentDeployment. Additive row of an EC03 path: it claims "
        "this later change of PR 1788 only and no EC03 witness=PASS for it",
        f"{_NT13}; {_DEPLOY}",
    ),
    # --- #1808 AFS-W2-08-P41: runtime/execution import hygiene (no behaviour change intended)
    (
        "intergrax/runtime/execution/lab_reference_agent_runtime.py",
        f"{_P41}: MODALITY_PROFILE_EXTRA_KEY and RuntimePolicyBundle are imported at module level instead of "
        "inside lab_harness_context_from_modality_tooling. Additive row of an EC03 settled path: it claims this "
        "later change only and no EC03 witness=PASS for it",
        _RR,
    ),
    # --- #1810 AFS-W2-03-P12 (fcc47d376): effective-profile store durability derived from the real backend
    (
        "intergrax/applications/_shared/profile_resolution/activation_store.py",
        "AFS-W2-03-P12 #1810: KvActiveEffectiveProfileRevisionStore.is_durable reports "
        "kv_store_survives_process_restart(kv_store) instead of a constant True; the compare-and-set expected value "
        "expression is only reformatted",
        _P12_DERIVATION,
    ),
    (
        "intergrax/applications/_shared/profile_resolution/persistence.py",
        "AFS-W2-03-P12 #1810: is_durable of the KV revision and KV pinning stores follows "
        "kv_store_survives_process_restart and of the document-store revision and pinning stores follows "
        "document_store_survives_process_restart, instead of a constant True; one error message is joined to one line",
        _P12_DERIVATION,
    ),
    (
        "intergrax/applications/_shared/profile_resolution/wiring.py",
        "AFS-W2-03-P12 #1810: a comment records that the active revision pointer is deliberately not "
        "durability-gated (only the revision and pinning authorities are guarded); a condition is joined to one "
        "line; no behaviour change",
        _P12_DERIVATION,
    ),
    (
        "intergrax/integrations/contracts/document_store_process_durability.py",
        "AFS-W2-03-P12 #1810: document_store_survives_process_restart is true only when the declared "
        "survives_process_restart is exactly True (a truthy non-bool no longer counts)",
        f"{_P12_DERIVATION}; {_P12_RESTART}",
    ),
    (
        "intergrax/integrations/providers/document_store/cassandra/adapter.py",
        "AFS-W2-03-P12 #1810: the Cassandra document store declares survives_process_restart True (rows live in "
        "the external server); Optional annotations become X | None",
        _P12_RESTART,
    ),
    (
        "intergrax/integrations/providers/document_store/mongodb/adapter.py",
        "AFS-W2-03-P12 #1810: the MongoDB document store declares survives_process_restart True (rows live in the "
        "external server); typing and formatting changes only otherwise",
        _P12_RESTART,
    ),
    (
        "applications/local_workspace_application/tests/host/test_lkw_publication_authority_wiring.py",
        "AFS-W2-03-P12 #1810: test file; adds _RestartDurableTestDoubleDocumentStore (an in-memory store that "
        "declares process-restart durability, a test double) so the wiring is exercised offline now that strict "
        "composition refuses a plain InMemoryDocumentStore, and imports EffectiveProfileRevisionError",
        "applications/local_workspace_application/tests/host/test_lkw_publication_authority_wiring.py",
    ),
    # --- #1818 AFS-W2-08-P47 (9a31a80bf): one accounting contract, identity authority for the root port
    (
        "intergrax/runtime/adaptive/agent_design_search/experiment_budget.py",
        "AFS-W2-08-P47 #1818: AdasExperimentLimits and AdasAggregateUsage become aliases of the execution-owned "
        "AccountingLimits and AggregateUsage (one canonical definition); the class method from_aggregate_limits "
        "becomes the function experiment_limits_from_aggregate with the same field mapping",
        _P47_BUDGET,
    ),
    (
        "intergrax/runtime/adaptive/agent_design_search/search_controller.py",
        "AFS-W2-08-P47 #1818: the default owner accounting opens its scope with "
        "experiment_limits_from_aggregate(objective.aggregate_limits) instead of "
        "AdasExperimentLimits.from_aggregate_limits",
        _P47_BUDGET,
    ),
    (
        "intergrax/runtime/task/root_execution_port.py",
        "AFS-W2-08-P47 #1818: the attempt id is minted by default_execution_identity_authority."
        "mint_attempt_identity() instead of mint_attempt_id(); RunnerFactory returns the new RootTaskRunner "
        "protocol (run_task) instead of UnifiedTaskRunner, which is no longer imported",
        _XP01_PORT,
    ),
)
