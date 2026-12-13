# © Artur Czarnecki. All rights reserved.

"""ECS-S2-01-RP6 production delta dispositions: the final re-pin before ECS-S6-01.

At the fixed base below the gate's own functions (``_row_head_freshness``) were run per path: every changed
production path whose latest change is not covered by an existing row head, and every path in the RP4 pending
sets, gets one path-exact row here (head = the base). The causing change of each row is the latest commit that
touched the path since the freshness window base; earlier commits of the window are listed per row at subject
level only. Each description was written from the diff of the causing commit. The witness is a test file that
exists and references the module (usually changed by the causing PR); it was not executed by this record and
is therefore a named witness, not a ``witness=PASS`` claim. Where no test references the module this is stated
in the evidence text. Produced by the implementer of ECS-S2-01-RP6 (see ``REPIN_6.md``); not an independent
verification.
"""

from __future__ import annotations

from typing import Final

# `development` at `20d1d3815` (AFS-W3-22-P9 #1912), the fixed base of ECS-S2-01-RP6.
ECS_S2_01_RP6_QUALIFICATION_HEAD: Final[str] = "20d1d3815909e8fdf940003f31c231f9c7b2f31f"

ECS_S2_01_RP6_PROD_DELTA_BATCHES: Final[tuple[tuple[str, str, str], ...]] = (
    # --- e26ed5b38
    (
        "applications/local_workspace_application/tests/hosting/test_hosted_sync_runtime_drain.py",
        (
            "AFS-W2-03-P20 #1895: test file only: the in-memory InMemoryDocumentStore double is replaced "
            "by the process-restart-durable qualification store "
            "(testing_support.uca6c_process_restart_durable_document_store) because the admission wiring "
            "now refuses a volatile store; imports are tidied. The file is its own witness (a test "
            "change; no product behaviour). Earlier changes inside the freshness window covered by the "
            "same head (read at subject level only): b1d6fa20b ECS-S5-13-A07: LKW sync worker drained at "
            "hosted shutdown; vendor_know."
        ),
        "applications/local_workspace_application/tests/hosting/test_hosted_sync_runtime_drain.py",
    ),
    (
        "applications/local_workspace_application/tests/hosting/test_injected_sync_runtime_ownership.py",
        (
            "AFS-W2-03-P20 #1895: test file only: the in-memory InMemoryDocumentStore double is replaced "
            "by the process-restart-durable qualification store "
            "(testing_support.uca6c_process_restart_durable_document_store) because the admission wiring "
            "now refuses a volatile store; imports are tidied. The file is its own witness (a test "
            "change; no product behaviour). Earlier changes inside the freshness window covered by the "
            "same head (read at subject level only): 204e16d62 ECS-X-PRODV-R1: DSN and LKW corrections "
            "from the independent verdict (."
        ),
        "applications/local_workspace_application/tests/hosting/test_injected_sync_runtime_ownership.py",
    ),
    (
        "applications/local_workspace_application/tests/serving/test_knowledge_query_policy_http.py",
        (
            "AFS-W2-03-P20 #1895: test file only: the in-memory InMemoryDocumentStore double is replaced "
            "by the process-restart-durable qualification store "
            "(testing_support.uca6c_process_restart_durable_document_store) because the admission wiring "
            "now refuses a volatile store; imports are tidied. The file is its own witness (a test "
            "change; no product behaviour)."
        ),
        "applications/local_workspace_application/tests/serving/test_knowledge_query_policy_http.py",
    ),
    (
        "applications/local_workspace_application/tests/serving/test_knowledge_surface_http.py",
        (
            "AFS-W2-03-P20 #1895: test file only: the in-memory InMemoryDocumentStore double is replaced "
            "by the process-restart-durable qualification store "
            "(testing_support.uca6c_process_restart_durable_document_store) because the admission wiring "
            "now refuses a volatile store; imports are tidied. The file is its own witness (a test "
            "change; no product behaviour)."
        ),
        "applications/local_workspace_application/tests/serving/test_knowledge_surface_http.py",
    ),
    (
        "applications/local_workspace_application/tests/serving/test_lkw_intake_execution_identity.py",
        (
            "AFS-W2-03-P20 #1895: test file only: the in-memory InMemoryDocumentStore double is replaced "
            "by the process-restart-durable qualification store "
            "(testing_support.uca6c_process_restart_durable_document_store) because the admission wiring "
            "now refuses a volatile store; imports are tidied. The file is its own witness (a test "
            "change; no product behaviour)."
        ),
        "applications/local_workspace_application/tests/serving/test_lkw_intake_execution_identity.py",
    ),
    (
        "applications/local_workspace_application/tests/serving/test_slack_connected_source_http.py",
        (
            "AFS-W2-03-P20 #1895: test file only: the in-memory InMemoryDocumentStore double is replaced "
            "by the process-restart-durable qualification store "
            "(testing_support.uca6c_process_restart_durable_document_store) because the admission wiring "
            "now refuses a volatile store; imports are tidied. The file is its own witness (a test "
            "change; no product behaviour)."
        ),
        "applications/local_workspace_application/tests/serving/test_slack_connected_source_http.py",
    ),
    (
        "applications/local_workspace_application/tests/serving/test_workspace_setup_snapshot.py",
        (
            "AFS-W2-03-P20 #1895: test file only: the in-memory InMemoryDocumentStore double is replaced "
            "by the process-restart-durable qualification store "
            "(testing_support.uca6c_process_restart_durable_document_store) because the admission wiring "
            "now refuses a volatile store; imports are tidied. The file is its own witness (a test "
            "change; no product behaviour)."
        ),
        "applications/local_workspace_application/tests/serving/test_workspace_setup_snapshot.py",
    ),
    (
        "applications/local_workspace_application/tests/slack_companion/test_source_candidate_intake_integration.py",
        (
            "AFS-W2-03-P20 #1895: test file only: the in-memory InMemoryDocumentStore double is replaced "
            "by the process-restart-durable qualification store "
            "(testing_support.uca6c_process_restart_durable_document_store) because the admission wiring "
            "now refuses a volatile store; imports are tidied. The file is its own witness (a test "
            "change; no product behaviour)."
        ),
        "applications/local_workspace_application/tests/slack_companion/test_source_candidate_intake_integration.py",
    ),
    (
        "applications/local_workspace_application/tests/workspaces/test_background_task_failure.py",
        (
            "AFS-W2-03-P20 #1895: test file only: the in-memory InMemoryDocumentStore double is replaced "
            "by the process-restart-durable qualification store "
            "(testing_support.uca6c_process_restart_durable_document_store) because the admission wiring "
            "now refuses a volatile store; imports are tidied. The file is its own witness (a test "
            "change; no product behaviour)."
        ),
        "applications/local_workspace_application/tests/workspaces/test_background_task_failure.py",
    ),
    (
        "applications/local_workspace_application/tests/workspaces/test_connected_source_recovery.py",
        (
            "AFS-W2-03-P20 #1895: test file only: the in-memory InMemoryDocumentStore double is replaced "
            "by the process-restart-durable qualification store "
            "(testing_support.uca6c_process_restart_durable_document_store) because the admission wiring "
            "now refuses a volatile store; imports are tidied. The file is its own witness (a test "
            "change; no product behaviour)."
        ),
        "applications/local_workspace_application/tests/workspaces/test_connected_source_recovery.py",
    ),
    (
        "applications/local_workspace_application/tests/workspaces/test_managed_file_api.py",
        (
            "AFS-W2-03-P20 #1895: test file only: the in-memory InMemoryDocumentStore double is replaced "
            "by the process-restart-durable qualification store "
            "(testing_support.uca6c_process_restart_durable_document_store) because the admission wiring "
            "now refuses a volatile store; imports are tidied. The file is its own witness (a test "
            "change; no product behaviour)."
        ),
        "applications/local_workspace_application/tests/workspaces/test_managed_file_api.py",
    ),
    (
        "applications/local_workspace_application/tests/workspaces/test_managed_file_intake.py",
        (
            "AFS-W2-03-P20 #1895: test file only: the in-memory InMemoryDocumentStore double is replaced "
            "by the process-restart-durable qualification store "
            "(testing_support.uca6c_process_restart_durable_document_store) because the admission wiring "
            "now refuses a volatile store; imports are tidied. The file is its own witness (a test "
            "change; no product behaviour)."
        ),
        "applications/local_workspace_application/tests/workspaces/test_managed_file_intake.py",
    ),
    (
        "applications/local_workspace_application/tests/workspaces/test_source_candidate_api.py",
        (
            "AFS-W2-03-P20 #1895: test file only: the in-memory InMemoryDocumentStore double is replaced "
            "by the process-restart-durable qualification store "
            "(testing_support.uca6c_process_restart_durable_document_store) because the admission wiring "
            "now refuses a volatile store; imports are tidied. The file is its own witness (a test "
            "change; no product behaviour)."
        ),
        "applications/local_workspace_application/tests/workspaces/test_source_candidate_api.py",
    ),
    (
        "applications/local_workspace_application/tests/workspaces/test_web_url_api.py",
        (
            "AFS-W2-03-P20 #1895: test file only: the in-memory InMemoryDocumentStore double is replaced "
            "by the process-restart-durable qualification store "
            "(testing_support.uca6c_process_restart_durable_document_store) because the admission wiring "
            "now refuses a volatile store; imports are tidied. The file is its own witness (a test "
            "change; no product behaviour)."
        ),
        "applications/local_workspace_application/tests/workspaces/test_web_url_api.py",
    ),
    (
        "applications/local_workspace_application/tests/workspaces/test_web_url_end_to_end.py",
        (
            "AFS-W2-03-P20 #1895: test file only: the in-memory InMemoryDocumentStore double is replaced "
            "by the process-restart-durable qualification store "
            "(testing_support.uca6c_process_restart_durable_document_store) because the admission wiring "
            "now refuses a volatile store; imports are tidied. The file is its own witness (a test "
            "change; no product behaviour)."
        ),
        "applications/local_workspace_application/tests/workspaces/test_web_url_end_to_end.py",
    ),
    # --- 202c4e8b8
    (
        "applications/local_workspace_application/tests/workspaces/test_connected_source_discovery.py",
        (
            "ECS-S5-42-P1 #1861 (with the ruff-only ECS-S5-42-P1-FMT #1860): test file: adds a case that "
            "a non-ASCII opaque-ref signature yields a codec error; #1860 reformats it. Its own witness. "
            "Earlier changes inside the freshness window covered by the same head (read at subject level "
            "only): b6aa1245f ECS-S5-42-P1-FMT: ruff-only cleanup of the signature comparison module."
        ),
        "applications/local_workspace_application/tests/workspaces/test_connected_source_discovery.py",
    ),
    (
        "applications/local_workspace_application/tests/workspaces/test_knowledge_administration_service.py",
        (
            "ECS-S5-42-P1 #1861 (with the ruff-only ECS-S5-42-P1-FMT #1860): test file: adds a case that "
            "a non-ASCII confirmation token is rejected, not raised. Its own witness."
        ),
        "applications/local_workspace_application/tests/workspaces/test_knowledge_administration_service.py",
    ),
    (
        "applications/local_workspace_application/workspaces/connected_source_opaque_ref_codec.py",
        (
            "ECS-S5-42-P1 #1861 (with the ruff-only ECS-S5-42-P1-FMT #1860): the opaque-ref signature is "
            "compared with hmac.compare_digest on utf-8 (surrogatepass) bytes, so a non-ASCII signature "
            "gives a codec error instead of a TypeError; #1860 adds formatting-only changes. Earlier "
            "changes inside the freshness window covered by the same head (read at subject level only): "
            "b6aa1245f ECS-S5-42-P1-FMT: ruff-only cleanup of the signature comparison module."
        ),
        "applications/local_workspace_application/tests/workspaces/test_connected_source_discovery.py",
    ),
    (
        "applications/local_workspace_application/workspaces/knowledge_administration_service.py",
        (
            "ECS-S5-42-P1 #1861 (with the ruff-only ECS-S5-42-P1-FMT #1860): the confirmation token is "
            "compared as utf-8 (surrogatepass) bytes, so a non-ASCII token is refused instead of raising;"
            " #1860 reformats the module without behaviour change. Earlier changes inside the freshness "
            "window covered by the same head (read at subject level only): b6aa1245f ECS-S5-42-P1-FMT: "
            "ruff-only cleanup of the signature comparison module."
        ),
        "applications/local_workspace_application/tests/workspaces/test_knowledge_administration_service.py",
    ),
    (
        "intergrax/applications/_shared/business_outcome_webhook_verifier.py",
        (
            "ECS-S5-42-P1 #1861 (with the ruff-only ECS-S5-42-P1-FMT #1860): the signature is compared as"
            " utf-8 (surrogatepass) bytes: a non-ASCII or surrogate signature compares unequal instead of"
            " raising TypeError. This restores the bytes comparison that the RP4 row (ac91518e1) had "
            "reverted to str, so the RP4 TypeError note for this path is superseded. Earlier changes "
            "inside the freshness window covered by the same head (read at subject level only): ac91518e1"
            " AFS-W2-09-R1 (WIP): drop business outcome webhook and quota wiring of ; 997845b37 "
            "AFS-W2-09: production consumers for two NT-13 values and no default ca."
        ),
        "tests/unit/applications/test_business_outcome_webhook.py",
    ),
    (
        "intergrax/http_auth/harness_auth.py",
        (
            "ECS-S5-42-P1 #1861 (with the ruff-only ECS-S5-42-P1-FMT #1860): the bearer-token comparison "
            "encodes both sides to utf-8 (surrogatepass) bytes before hmac.compare_digest, so a non-ASCII"
            " token is refused instead of raising."
        ),
        "tests/unit/applications/test_harness_auth.py",
    ),
    (
        "intergrax/runtime/external_operations/worker_execution_ownership_revocation_trust.py",
        (
            "ECS-S5-42-P1 #1861 (with the ruff-only ECS-S5-42-P1-FMT #1860): the revocation authorization"
            " MAC is compared as utf-8 (surrogatepass) bytes (non-ASCII MAC is refused, not raised); "
            "#1860 reformats imports and one expression. Earlier changes inside the freshness window "
            "covered by the same head (read at subject level only): b6aa1245f ECS-S5-42-P1-FMT: ruff-only"
            " cleanup of the signature comparison module."
        ),
        "tests/unit/runtime/external_operations/test_revocation_authorization_mac_non_ascii.py",
    ),
    (
        "intergrax/runtime/interactions/verification/slack_signature.py",
        (
            "ECS-S5-42-P1 #1861 (with the ruff-only ECS-S5-42-P1-FMT #1860): the Slack signature header "
            "is compared as utf-8 (surrogatepass) bytes, so a non-ASCII header is a verification failure "
            "instead of TypeError; #1860 formatting only. Earlier changes inside the freshness window "
            "covered by the same head (read at subject level only): b6aa1245f ECS-S5-42-P1-FMT: ruff-only"
            " cleanup of the signature comparison module."
        ),
        "tests/unit/runtime/test_inbound_signature_non_ascii_headers.py",
    ),
    (
        "intergrax/runtime/interactions/verification/teams_signature.py",
        (
            "ECS-S5-42-P1 #1861 (with the ruff-only ECS-S5-42-P1-FMT #1860): the Teams signature header "
            "is compared as utf-8 (surrogatepass) bytes, so a non-ASCII header is a verification failure "
            "instead of TypeError; #1860 formatting only. Earlier changes inside the freshness window "
            "covered by the same head (read at subject level only): b6aa1245f ECS-S5-42-P1-FMT: ruff-only"
            " cleanup of the signature comparison module."
        ),
        "tests/unit/runtime/test_inbound_signature_non_ascii_headers.py",
    ),
    (
        "intergrax/runtime/security/critical_action_signing.py",
        (
            "ECS-S5-42-P1 #1861 (with the ruff-only ECS-S5-42-P1-FMT #1860): the critical-action "
            "signature is compared as utf-8 (surrogatepass) bytes (non-ASCII signature is refused, not "
            "raised); #1860 formatting only. Earlier changes inside the freshness window covered by the "
            "same head (read at subject level only): b6aa1245f ECS-S5-42-P1-FMT: ruff-only cleanup of the"
            " signature comparison module."
        ),
        "tests/unit/runtime/security/test_critical_action_signature_non_ascii.py",
    ),
    # --- e41cc9058
    (
        "intergrax/applications/_shared/uca6c_marketplace_qualified_execution_composition.py",
        (
            "AFS-W2-08-P50 #1824: the composition passes the root cancellation view to the qualified "
            "execution composition and imports are reordered; no other behaviour change."
        ),
        (
            "tests/unit/applications/test_uca6c_marketplace_qualified_execution_composition.py; "
            "tests/unit/runtime/execution/test_p50_ee_final_findings.py"
        ),
    ),
    (
        "intergrax/debug/app.py",
        (
            "AFS-W2-08-P50 #1824: the debug host builds its certified-harness admission through "
            "_certified_admission(workspace_id): with a workspace id it binds the certified harness to "
            "that workspace, without one it keeps the root identity admission; the entry point takes "
            "workspace_id."
        ),
        (
            "tests/integration/debug/test_organization_worker_demo.py; "
            "tests/qualification/pdc_x/d8_repair/test_d8r_runtime_gateway.py"
        ),
    ),
    (
        "intergrax/experiments/workflow.py",
        (
            "AFS-W2-08-P50 #1824: ExperimentSession takes an optional workspace_id and writes it to "
            "task.metadata['workspace_id'], so the certified harness admission has an explicit workspace."
        ),
        (
            "tests/qualification/pdc_x/d5_repair/test_d5r_experiment_session.py; "
            "tests/unit/experiments/test_experiment_workflow.py"
        ),
    ),
    (
        "intergrax/integrations/qualification/scoped_adaptive_integration_execution_intake.py",
        (
            "AFS-W2-08-P50 #1824: the intake takes a required root_cancellation_view and passes it to "
            "ExecutionRuntime instead of building the runtime without one."
        ),
        (
            "tests/unit/autonomous_work/test_aw_7c_cert_scoped_adaptive_integration_execution.py; "
            "tests/unit/runtime/execution/test_p50_ee_final_findings.py"
        ),
    ),
    (
        "intergrax/lab/organization_worker.py",
        (
            "AFS-W2-08-P50 #1824: the organization worker takes workspace_id and admits identity through "
            "bind_certified_internal_harness_workspace(workspace_id) when given, else the root admission."
        ),
        (
            "tests/integration/debug/test_organization_worker_demo.py; "
            "tests/unit/applications/_shared/test_fc1_harness_strict_persistence_wiring.py"
        ),
    ),
    (
        "intergrax/runtime/execution/agent_runtime_context.py",
        (
            "AFS-W2-08-P50 #1824: artifact production refuses a blank request.agent_id with the new "
            "ArtifactProducerIdentityError instead of writing provenance with an empty agent id; earlier "
            "#1808 only moved imports. Earlier changes inside the freshness window covered by the same "
            "head (read at subject level only): 91b1293b2 AFS-W2-08-P41: make runtime/execution import "
            "hygiene and quality gates."
        ),
        (
            "tests/qualification/pdc_x/d8_repair/test_d8r_runtime_gateway.py; "
            "tests/unit/applications/_shared/test_fc1_harness_strict_persistence_wiring.py"
        ),
    ),
    (
        "intergrax/runtime/execution/certified_internal_harness_governance_identity.py",
        (
            "AFS-W2-08-P50 #1824: the certified harness admission no longer invents a workspace "
            "'certified-harness-workspace:<tenant>': a task without an explicit workspace_id is refused "
            "with ValueError, and bind_certified_internal_harness_workspace(workspace_id) supplies a "
            "composition-bound workspace."
        ),
        (
            "tests/qualification/pdc_x/d5_repair/test_d5r_experiment_session.py; "
            "tests/unit/applications/_shared/test_fc1_harness_strict_persistence_wiring.py"
        ),
    ),
    (
        "intergrax/runtime/execution/compensation_side_effect.py",
        (
            "AFS-W2-08-P50 #1824: comment and import reorder only: the compensation runtime deliberately "
            "binds no root cancellation view or deadline authority so a compensation still runs after the"
            " parent was cancelled."
        ),
        "tests/unit/runtime/execution/test_p50_ee_final_findings.py",
    ),
    (
        "intergrax/runtime/execution/qualified_capability_execution_composition.py",
        (
            "AFS-W2-08-P50 #1824: the composition takes a required root_cancellation_view and passes it "
            "to its ExecutionRuntime and to the nested runtime it builds; the checkpoint-materialization "
            "admission hook stays (reformatted); imports reordered."
        ),
        (
            "tests/unit/autonomous_work/test_uca6c_r2_canonical_execution.py; "
            "tests/unit/autonomous_work/test_uca6c_r3_governance_propagation.py"
        ),
    ),
    (
        "intergrax/runtime/execution/runtime.py",
        (
            "AFS-W2-08-P50 #1824: ExecutionRuntime refuses a deadline authority resolver without a root "
            "cancellation view and no longer substitutes StaticCancellationView(cancelled=False); a "
            "deadline-bound root without a view raises ValueError. Earlier changes inside the window are "
            "covered by the same head: #1808 (import hygiene), 059aed979 (AFS-W2-08-P32: a nested root "
            "composes the enclosing admission first) and 3cc163893 (AFS-W2-08-P25). Earlier changes "
            "inside the freshness window covered by the same head (read at subject level only): 91b1293b2"
            " AFS-W2-08-P41: make runtime/execution import hygiene and quality gates; 059aed979 "
            "AFS-W2-08-P32: harness root cancellation admission and nested deadline; 3cc163893 "
            "AFS-W2-08-P25: block provider calls of cancelled tasks without a deadl."
        ),
        (
            "tests/integration/debug/test_organization_worker_demo.py; "
            "tests/qualification/pdc_x/d5_repair/test_d5r_experiment_session.py"
        ),
    ),
    # --- 23de16074
    (
        "intergrax/applications/_shared/integrations/persistence.py",
        (
            "AFS-W2-03-P15 #1868: survives_process_restart is derived from the injected backend "
            "(kv_store_survives_process_restart / document_store_survives_process_restart) instead of "
            "returning True."
        ),
        (
            "tests/integration/applications/test_unified_execution_entry_j3.py; "
            "tests/qualification/state_x/test_state_x_r1_checkpoint_resume_terminal.py"
        ),
    ),
    (
        "intergrax/runtime/execution/attempt_lifecycle/persistence.py",
        (
            "AFS-W2-03-P15 #1868: attempt-lifecycle store durability is derived from the injected KV or "
            "document-store backend instead of a constant; one dict entry reformatted."
        ),
        (
            "tests/integration/applications/test_unified_execution_entry_j3.py; "
            "tests/qualification/state_x/test_state_x_r1_checkpoint_resume_terminal.py"
        ),
    ),
    (
        "intergrax/runtime/execution/delegated_execution/correlation_persistence.py",
        (
            "AFS-W2-03-P15 #1868: the delegated-execution correlation store reports "
            "document_store_survives_process_restart(its store) instead of a constant True."
        ),
        (
            "tests/unit/runtime/execution/test_delegated_execution_subprocess_provider_s2d.py; "
            "tests/unit/runtime/test_injected_backend_store_durability_derivation.py"
        ),
    ),
    (
        "intergrax/runtime/execution/execution_terminal/persistence.py",
        (
            "AFS-W2-03-P15 #1868: terminal persistence derives survives_process_restart from the injected"
            " KV or document-store backend; imports reordered."
        ),
        (
            "tests/integration/applications/test_unified_execution_entry_j3.py; "
            "tests/qualification/state_x/test_state_x_r1_checkpoint_resume_terminal.py"
        ),
    ),
    (
        "intergrax/runtime/execution/lineage/document_store_persistence.py",
        (
            "AFS-W2-03-P15 #1868: lineage document-store persistence derives durability from the injected"
            " document store; one list annotation reformatted."
        ),
        (
            "tests/unit/runtime/background_execution/test_background_execution_identity.py; "
            "tests/unit/runtime/test_injected_backend_store_durability_derivation.py"
        ),
    ),
    (
        "intergrax/runtime/long_running/persistence_contract.py",
        (
            "AFS-W2-03-P15 #1868: adds the ProcessRestartDurableCheckpointStore protocol and "
            "checkpoint_store_survives_process_restart (true only when the store declares exactly True); "
            "typing modernised."
        ),
        (
            "tests/qualification/state_x/test_state_x_r1_checkpoint_resume_terminal.py; "
            "tests/unit/runtime/cancellation/test_p0c5a_explicit_terminal_wiring.py"
        ),
    ),
    (
        "intergrax/runtime/long_running/postgresql_task_checkpoint_store.py",
        (
            "AFS-W2-03-P15 #1868: adds survives_process_restart returning True (declared durability of "
            "the PostgreSQL checkpoint backend)."
        ),
        "tests/unit/runtime/test_injected_backend_store_durability_derivation.py",
    ),
    (
        "intergrax/runtime/long_running/store.py",
        (
            "AFS-W2-03-P15 #1868: the SQLite task checkpoint store declares survives_process_restart = "
            "(db path != ':memory:'); earlier #1755 wraps schema migration in locked_schema_migration. "
            "Earlier changes inside the freshness window covered by the same head (read at subject level "
            "only): ca45bab16 AFS-W2-08-P27: serialize SQLite schema migrations under one write lock."
        ),
        (
            "tests/integration/applications/test_unified_execution_entry_j3.py; "
            "tests/qualification/state_x/test_state_x_r1_checkpoint_resume_terminal.py"
        ),
    ),
    # --- 023321760
    (
        "applications/local_workspace_application/host/factory.py",
        (
            "ECS-S5-39-MRP-F1 #1852: the host passes "
            "policy_bundle=runtime.env_wiring.composition.policy_bundle into the declarative catalog "
            "invoker."
        ),
        (
            "applications/local_workspace_application/tests/host/test_local_workspace_policy_wiring.py; "
            "applications/local_workspace_application/tests/host/test_strict_host_boot.py"
        ),
    ),
    (
        "applications/local_workspace_application/model_runtime_proof/runtime.py",
        (
            "ECS-S5-39-MRP-F1 #1852: the model-runtime proof runtime passes the harness composition "
            "policy bundle to the declarative invoker; earlier #1839 resolves a durable store instead of "
            "the reference in-memory document store. Earlier changes inside the freshness window covered "
            "by the same head (read at subject level only): 5a9f3295c ECS-S5-39-MRP: proof runtime "
            "resolves a durable store; record the stat."
        ),
        (
            "applications/local_workspace_application/tests/host/test_local_workspace_policy_wiring.py; "
            "applications/local_workspace_application/tests/host/test_strict_host_boot.py"
        ),
    ),
    (
        "applications/local_workspace_application/tests/host/test_local_workspace_policy_wiring.py",
        (
            "ECS-S5-39-MRP-F1 #1852: test file: adds the strict-composition check that an unmatched "
            "side-effecting tool (lkw.probe.delete_file) is refused. Its own witness."
        ),
        "applications/local_workspace_application/tests/host/test_local_workspace_policy_wiring.py",
    ),
    (
        "applications/local_workspace_application/tests/host/test_strict_host_boot.py",
        (
            "ECS-S5-39-MRP-F1 #1852: test file: asserts the built invoker carries the host policy bundle "
            "(not not_configured); #1825 adds an admitting trust-admission stub for the reference "
            "launcher. Its own witness. Earlier changes inside the freshness window covered by the same "
            "head (read at subject level only): 5bcf3eadd AFS-W2-08-P49: fix host test reds at their "
            "causes (audit trail evidenc."
        ),
        "applications/local_workspace_application/tests/host/test_strict_host_boot.py",
    ),
    (
        "intergrax/applications/_shared/declarative_tool_wiring.py",
        (
            "ECS-S5-39-MRP-F1 #1852: build_declarative_invoker_for_application_host accepts policy_bundle"
            " and carries it into the invoker only when the side-effect authorization port is composed "
            "(fail closed otherwise)."
        ),
        (
            "tests/unit/applications/shared/test_declarative_tool_wiring.py; "
            "applications/local_workspace_application/tests/host/test_strict_host_boot.py"
        ),
    ),
    (
        "intergrax/applications/_shared/harness_host_runtime.py",
        (
            "ECS-S5-39-MRP-F1 #1852: the harness host runtime passes env_wiring.composition.policy_bundle"
            " to the declarative wiring; #1825 makes the audit trail read the evidence plane itself "
            "instead of the GR-8 governance projection; earlier 74d5e8e7c (AFS-W2-03-P13) adds the "
            "durable security audit trail wiring field. Earlier changes inside the freshness window "
            "covered by the same head (read at subject level only): 5bcf3eadd AFS-W2-08-P49: fix host "
            "test reds at their causes (audit trail evidenc; 74d5e8e7c AFS-W2-03-P13: compose the durable"
            " security audit trail in the product."
        ),
        "applications/local_workspace_application/tests/host/test_strict_host_boot.py",
    ),
    (
        "intergrax/applications/_shared/scenario_runtime_baseline.py",
        (
            "ECS-S5-39-MRP-F1 #1852: the scenario baseline passes env_wiring.composition.policy_bundle to"
            " the declarative wiring."
        ),
        ("NO WITNESS TEST: the causing PR changed no test that references this module; none identified by this record"),
    ),
    # --- fcc47d376
    (
        "applications/local_workspace_application/tests/host/test_lkw_publication_authority_wiring.py",
        "AFS-W2-03-P12 #1810: test file adjusted to the derived durability; its own witness.",
        "applications/local_workspace_application/tests/host/test_lkw_publication_authority_wiring.py",
    ),
    (
        "intergrax/applications/_shared/profile_resolution/activation_store.py",
        (
            "AFS-W2-03-P12 #1810: survives_process_restart is derived from the injected KV backend "
            "(kv_store_survives_process_restart) instead of True; the compare-and-set expected value "
            "expression is reformatted."
        ),
        (
            "applications/local_workspace_application/tests/host/test_lkw_publication_authority_wiring.py;"
            " tests/unit/applications/test_effective_profile_activation.py"
        ),
    ),
    (
        "intergrax/applications/_shared/profile_resolution/persistence.py",
        (
            "AFS-W2-03-P12 #1810: effective-profile store durability is derived from the injected KV or "
            "document-store backend instead of a constant."
        ),
        (
            "applications/local_workspace_application/tests/host/test_lkw_publication_authority_wiring.py;"
            " tests/unit/applications/test_diagnostic_readiness_composition.py"
        ),
    ),
    (
        "intergrax/applications/_shared/profile_resolution/wiring.py",
        (
            "AFS-W2-03-P12 #1810: the guard condition on the revision, pinning and active stores is "
            "joined onto one line and a comment records that the active revision pointer is deliberately "
            "not durability-gated (only revision and pinning authorities are guarded); no behaviour "
            "change."
        ),
        (
            "applications/local_workspace_application/tests/host/test_lkw_publication_authority_wiring.py;"
            " tests/unit/applications/test_diagnostic_readiness_composition.py"
        ),
    ),
    (
        "intergrax/integrations/contracts/document_store_process_durability.py",
        (
            "AFS-W2-03-P12 #1810: document_store_survives_process_restart returns "
            "`survives_process_restart is True` instead of bool(..), so only a declared True counts."
        ),
        "tests/unit/applications/test_document_store_provider_restart_durability.py",
    ),
    (
        "intergrax/integrations/providers/document_store/cassandra/adapter.py",
        (
            "AFS-W2-03-P12 #1810: the Cassandra document store declares survives_process_restart (rows "
            "live in the external server); typing modernised."
        ),
        (
            "tests/unit/applications/test_diagnostic_readiness_composition.py; "
            "tests/unit/applications/test_document_store_provider_restart_durability.py"
        ),
    ),
    (
        "intergrax/integrations/providers/document_store/mongodb/adapter.py",
        ("AFS-W2-03-P12 #1810: the MongoDB document store declares survives_process_restart; typing modernised."),
        (
            "tests/unit/applications/test_diagnostic_readiness_composition.py; "
            "tests/unit/applications/test_document_store_provider_restart_durability.py"
        ),
    ),
    # --- 20d1d3815
    (
        "intergrax/contracts/orchestration_consequential_effect_reliability.py",
        (
            "AFS-W3-22-P9 #1912: run takes legacy_idempotency_keys: keys under which the same effect may "
            "have been recorded before the operation id became the slot action."
        ),
        "tests/unit/runtime/nexus/orchestration/test_p9_graph_slot_enforcement_operation_id.py",
    ),
    (
        "intergrax/contracts/orchestration_graph_slot_mse_operation.py",
        (
            "AFS-W3-22-P9 #1912: new contract: canonical graph-slot MSE action prefix and "
            "legacy_bare_operation_ids (bare operation ids that predate the slot action)."
        ),
        (
            "tests/unit/runtime/nexus/orchestration/test_p9_graph_slot_enforcement_operation_id.py; "
            "tests/unit/runtime/policy/test_p9_legacy_bare_slot_operation_id_continuation.py"
        ),
    ),
    (
        "intergrax/runtime/governance/orchestration_consequential_effect_reliability_boundary.py",
        (
            "AFS-W3-22-P9 #1912: the boundary refuses (fail closed) an effect already recorded under a "
            "legacy idempotency key (_refuse_when_recorded_under_legacy_key)."
        ),
        "tests/unit/runtime/nexus/orchestration/test_p9_graph_slot_enforcement_operation_id.py",
    ),
    (
        "intergrax/runtime/human/governed_continuation_grant.py",
        (
            "AFS-W3-22-P9 #1912: adds grant_belongs_to_same_or_legacy_proposal_scope, which also matches "
            "a grant stored under a legacy bare operation id so that it is recognised as the proposal's "
            "leftover approval (it never authorizes); datetime.UTC modernisation."
        ),
        "tests/unit/runtime/policy/test_p9_legacy_bare_slot_operation_id_continuation.py",
    ),
    (
        "intergrax/runtime/nexus/orchestration/governed_consequential_operation.py",
        "AFS-W3-22-P9 #1912: adds legacy_effect_idempotency_keys for an enforcement request.",
        "tests/unit/runtime/nexus/orchestration/test_p9_graph_slot_enforcement_operation_id.py",
    ),
    (
        "intergrax/runtime/nexus/orchestration/orchestration_graph_meaningful_side_effect.py",
        (
            "AFS-W3-22-P9 #1912: the graph-slot action prefix constant moves to the contract module; the "
            "enforcement operation id is the slot action."
        ),
        "tests/unit/runtime/nexus/orchestration/test_p9_graph_slot_enforcement_operation_id.py",
    ),
    (
        "intergrax/runtime/policy/mse_hitl_effect_gate.py",
        (
            "AFS-W3-22-P9 #1912: the gate recognises a continuation or grant persisted under a legacy "
            "bare operation id (canonical tool id or bare slot operation) through "
            "legacy_bare_operation_ids: a legacy continuation is a pause, never authority, and a grant "
            "under a bare id never authorizes; the operation_id argument becomes required instead of "
            "defaulting to the grant's id; the effect stays blocked until a new per-proposal approval. "
            "Earlier changes inside the freshness window covered by the same head (read at subject level "
            "only): 5e5e4f14e AFS-W3-22-P8: accept the reference root admission allow as a known bun."
        ),
        "tests/unit/runtime/policy/test_p9_legacy_bare_slot_operation_id_continuation.py",
    ),
    # --- 532dd7ae7
    (
        "intergrax/memory/contracts/experience_consent.py",
        (
            "AHS-XP-03 #1891: new Memory-owned consent contract for LAB experience publication: a consent"
            " is bound to a tenant and workspace, revocable and valid only in the LAB environment."
        ),
        "tests/unit/memory/test_experience_consent_registry.py",
    ),
    (
        "intergrax/memory/contracts/trusted_experience.py",
        (
            "AHS-XP-03 #1891: the trusted experience port record gains lab_only: bool = False; earlier "
            "#1793 added the port and 577e62b78 adds ExperiencePublicationConflict (an id is published "
            "once). Earlier changes inside the freshness window covered by the same head (read at subject"
            " level only): 577e62b78 AHS-XP-03: acceptance fixes (republication refusal, LAB composition "
            "ov; 40b235740 AHS-XP-03: Memory-owned trusted experience port (#1793)."
        ),
        "tests/unit/memory/test_experience_consent_registry.py",
    ),
    (
        "intergrax/memory/experience_consent_registry.py",
        "AHS-XP-03 #1891: new in-memory consent registry.",
        "tests/unit/memory/test_experience_consent_registry.py",
    ),
    (
        "intergrax/memory/stores/sqlite_experience_consent_registry.py",
        (
            "AHS-XP-03 #1891: new SQLite consent registry: consents and revocations survive a new "
            "instance; build_experience_consent_registry is the owner factory."
        ),
        "tests/unit/memory/test_experience_consent_registry.py",
    ),
    (
        "intergrax/memory/stores/sqlite_trusted_experience_store.py",
        (
            "AHS-XP-03 #1891: the SQLite experience store takes an injectable clock and environment "
            "(default experience_environment_from_env) and guards its shared connection with one lock; "
            "577e62b78 adds tombstones so a deleted id is not republished. Earlier changes inside the "
            "freshness window covered by the same head (read at subject level only): 577e62b78 AHS-XP-03:"
            " acceptance fixes (republication refusal, LAB composition ov; 40b235740 AHS-XP-03: "
            "Memory-owned trusted experience port (#1793)."
        ),
        "tests/unit/memory/test_experience_consent_registry.py",
    ),
    (
        "intergrax/memory/trusted_experience_service.py",
        (
            "AHS-XP-03 #1891: retrieval selection takes Memory's own environment and clock: a lab_only "
            "record is returned in the LAB environment only and retention expiry no longer depends on the"
            " consumer-supplied reference_time; 577e62b78 refuses republication of an existing or deleted"
            " id. Earlier changes inside the freshness window covered by the same head (read at subject "
            "level only): 577e62b78 AHS-XP-03: acceptance fixes (republication refusal, LAB composition "
            "ov; 40b235740 AHS-XP-03: Memory-owned trusted experience port (#1793)."
        ),
        (
            "tests/unit/memory/test_experience_consent_registry.py; "
            "tests/unit/runtime/adaptive/agent_design_search/test_experience_port_integration.py"
        ),
    ),
    (
        "intergrax/runtime/adaptive/agent_design_search/experience_port_adapter.py",
        (
            "AHS-XP-03 #1891: the ADAS adapter publishes with lab_only=True (published under a LAB "
            "consent; Memory returns it in the LAB environment only); 577e62b78 makes the default "
            "confidence a validated constant. Earlier changes inside the freshness window covered by the "
            "same head (read at subject level only): 577e62b78 AHS-XP-03: acceptance fixes (republication"
            " refusal, LAB composition ov; 40b235740 AHS-XP-03: Memory-owned trusted experience port "
            "(#1793)."
        ),
        "tests/unit/runtime/adaptive/agent_design_search/test_experience_port_integration.py",
    ),
    # --- 5bcf3eadd
    (
        "applications/legal_application/tests/legal_ac3_projection.py",
        (
            "AFS-W2-08-P49 #1825: test support: the legal host skill profile names the skills in "
            "`enabled` only, no longer enabled_bundles (which would enable every legal skill and their "
            "tools). Its own witness."
        ),
        "applications/legal_application/tests/legal_ac3_projection.py",
    ),
    (
        "applications/local_workspace_application/tests/host/test_lkw_background_canonical_execution.py",
        ("AFS-W2-08-P49 #1825: test file: uses the lkw_admitting_trust_admission fixture. Its own witness."),
        "applications/local_workspace_application/tests/host/test_lkw_background_canonical_execution.py",
    ),
    (
        "applications/local_workspace_application/tests/host/test_lkw_ingest_report_retention.py",
        ("AFS-W2-08-P49 #1825: test file: uses the lkw_admitting_trust_admission fixture. Its own witness."),
        "applications/local_workspace_application/tests/host/test_lkw_ingest_report_retention.py",
    ),
    (
        "applications/local_workspace_application/tests/host/test_local_workspace_tool_wiring.py",
        (
            "AFS-W2-08-P49 #1825: test file: the in-memory document store double is replaced by the "
            "durable SqliteFileDocumentStore and the continuation state store is opened explicitly. Its "
            "own witness."
        ),
        "applications/local_workspace_application/tests/host/test_local_workspace_tool_wiring.py",
    ),
    (
        "applications/local_workspace_application/tests/host/test_strict_host_protections.py",
        (
            "AFS-W2-08-P49 #1825: test file: the local trust-admission monkeypatch is removed in favour "
            "of the shared fixture. Its own witness."
        ),
        "applications/local_workspace_application/tests/host/test_strict_host_protections.py",
    ),
    # --- 5e5e4f14e
    (
        "applications/local_workspace_application/tests/lkw_collaborative_governance_seed.py",
        (
            "AFS-W3-22-P8 #1858: new test-only helper that provisions Collaborative Work membership, "
            "grant, workspace policy rule and operation profile for strict LKW ingest proofs (one tenant,"
            " workspace, principal, explicit operations). Its own witness."
        ),
        "applications/local_workspace_application/tests/lkw_collaborative_governance_seed.py",
    ),
    (
        "applications/local_workspace_application/tests/model_runtime/test_model_runtime_proof.py",
        (
            "AFS-W3-22-P8 #1858: test file: provisions the ingest governance seed and offline embedding "
            "before the proof. Its own witness. Earlier changes inside the freshness window covered by "
            "the same head (read at subject level only): 5a9f3295c ECS-S5-39-MRP: proof runtime resolves "
            "a durable store; record the stat; b3b01b9bb ECS-S5-39-MRP: compose trust admission in model "
            "runtime proof tests (#."
        ),
        "applications/local_workspace_application/tests/model_runtime/test_model_runtime_proof.py",
    ),
    (
        "intergrax/applications/_shared/mcp_catalog_side_effect_enforcement.py",
        (
            "AFS-W3-22-P8 #1858: the enforcement operation_id is taken from the built request "
            "(side_effect.action) instead of the bare canonical tool operation id, because the gate "
            "requires request.action == profile.operation_id; the identity guard condition is joined onto"
            " one line."
        ),
        "tests/unit/runtime/nexus/tools/test_p8_tool_invocation_enforcement_operation_id.py",
    ),
    (
        "intergrax/runtime/governance/governance_evidence_persistence.py",
        (
            "AFS-W3-22-P8 #1858: idempotent re-recording compares facts with _equal_except_recorded_at "
            "(recorded_at ignored) instead of ==; adds the canonical production write preparation and "
            "integrity error imports."
        ),
        (
            "tests/unit/runtime/governance/test_p8_governance_evidence_replay_idempotency.py; "
            "tests/unit/runtime/governance/test_production_governance_composition.py"
        ),
    ),
    (
        "intergrax/runtime/nexus/tools/tool_invocation_meaningful_side_effect.py",
        (
            "AFS-W3-22-P8 #1858: the enforcement operation_id is side_effect.action (the per-tool action)"
            " instead of the bare ORCHESTRATION_TOOL_MSE_OPERATION_ID, as the gate requires "
            "request.action == profile.operation_id."
        ),
        (
            "tests/unit/runtime/nexus/tools/test_gr10_r11_r2_runtime_tool_invoker_post_hitl.py; "
            "tests/unit/runtime/nexus/tools/test_gr10_r11_r4_runtime_tool_invoker_exact_correlation.py"
        ),
    ),
    # --- f918ecf85
    (
        "intergrax/agents/authoring/cognitive_step_runtime.py",
        (
            "ECS-S5-42-P12 #1896: the cognitive step marks usage before running (mark_step_usage) and "
            "builds its RuntimeAnswer with build_step_runtime_answer, so the answer carries the step's "
            "ledger difference; stats stay unset (unknown cost) when it cannot be measured. Earlier "
            "changes inside the freshness window covered by the same head (read at subject level only): "
            "649c58171 ECS-S5-42-P7: typed RuntimeAnswer from cognitive step, no fabricated z."
        ),
        "tests/unit/runtime/execution/budget/test_step_usage.py",
    ),
    (
        "intergrax/contracts/execution_budget_ledger_port.py",
        (
            "ECS-S5-42-P12 #1896: adds the runtime_checkable read-only "
            "ExecutionBudgetConsumptionReaderPort (what one execution consumed), separate from the "
            "accounting port."
        ),
        "tests/unit/runtime/execution/budget/test_step_usage.py",
    ),
    (
        "intergrax/runtime/execution/budget/ledger.py",
        (
            "ECS-S5-42-P12 #1896: the ledger adds read_execution_consumed(execution_id) (consumed totals "
            "of one execution, None when unregistered) implementing the consumption reader; the rest of "
            "the diff is formatting."
        ),
        "tests/unit/runtime/execution/budget/test_step_usage.py",
    ),
    (
        "intergrax/runtime/execution/budget/step_usage.py",
        (
            "ECS-S5-42-P12 #1896: new module: per-step usage read back from the active execution budget "
            "ledger twice (before and after a step), reporting the difference; it never accumulates, "
            "caches or constant-fills usage."
        ),
        "tests/unit/runtime/execution/budget/test_step_usage.py",
    ),
    (
        "intergrax/runtime/nexus/agents/acp_uaep_shim.py",
        (
            "ECS-S5-42-P12 #1896: the ACP shim reports step usage on the cognitive answer; earlier #1888 "
            "decouples it from the catalog concrete (CatalogHostPolicyBundleCarrier), #1881 drops the "
            "fabricated zero cost stats and #1852 carries the host policy bundle into the run config. "
            "Earlier changes inside the freshness window covered by the same head (read at subject level "
            "only): 2ca908197 ECS-S5-42-P8: decouple UAEP shim from catalog concrete, anchor trace_x; "
            "649c58171 ECS-S5-42-P7: typed RuntimeAnswer from cognitive step, no fabricated z; 023321760 "
            "ECS-S5-39-MRP-F1: carry the host policy bundle into the declarative ca."
        ),
        "tests/unit/runtime/execution/budget/test_step_usage.py",
    ),
    # --- bd0bc6b37
    (
        "intergrax/applications/_shared/adaptive_wiring.py",
        (
            "AHS-XP-06 #1885: after wiring the executor it runs reconcile_activations() and logs an error"
            " for every report that is not consistent (restart reconciliation of activations left "
            "pending). Earlier changes inside the freshness window covered by the same head (read at "
            "subject level only): 522558f4e AHS-XP-04/05: enforce promotion gates and evidence on the "
            "executor (#1."
        ),
        "tests/unit/runtime/adaptive/test_activation_consistency_governed_path.py",
    ),
    (
        "intergrax/runtime/adaptive/activation_consistency.py",
        (
            "AHS-XP-06 #1885: reconciliation takes atomic_commit: with SQLite the swap and the completion"
            " are one transaction so a pending operation never swapped and is aborted or superseded; "
            "without it the pointer at the recorded new version shows the swap happened (committed). "
            "Earlier changes inside the freshness window covered by the same head (read at subject level "
            "only): 4697957f2 AHS-XP-06: AHI activation consistency integrity (#1877)."
        ),
        (
            "tests/unit/runtime/adaptive/test_activation_consistency.py; "
            "tests/unit/runtime/adaptive/test_activation_consistency_governed_path.py"
        ),
    ),
    (
        "intergrax/runtime/adaptive/adaptation_executor.py",
        (
            "AHS-XP-06 #1885: apply first replays an already committed apply (_replay_committed_apply) "
            "and returns it instead of re-applying; more review fixes of the same PR in the executor. "
            "Earlier changes inside the freshness window covered by the same head (read at subject level "
            "only): 522558f4e AHS-XP-04/05: enforce promotion gates and evidence on the executor (#1; "
            "4697957f2 AHS-XP-06: AHI activation consistency integrity (#1877); 988423ae3 AHS-XP-04: "
            "review fixes (shadow gate recompute, canary artifact type, ; d919674b2 AHS-XP-04: AHI "
            "promotion authority integrity (#1794)."
        ),
        (
            "tests/unit/runtime/adaptive/test_activation_consistency.py; "
            "tests/unit/runtime/adaptive/test_activation_consistency_governed_path.py"
        ),
    ),
    (
        "intergrax/runtime/adaptive/profile_mutation_store.py",
        (
            "AHS-XP-06 #1885: a rollback probe of a recorded operation takes the recorded "
            "target_version_id so a repeated rollback identity is recognised; a module logger is added. "
            "Earlier changes inside the freshness window covered by the same head (read at subject level "
            "only): 4697957f2 AHS-XP-06: AHI activation consistency integrity (#1877)."
        ),
        (
            "tests/unit/runtime/adaptive/test_activation_consistency.py; "
            "tests/unit/runtime/adaptive/test_activation_consistency_governed_path.py"
        ),
    ),
    (
        "intergrax/runtime/architecture/runtime_governance_bridge.py",
        (
            "AHS-XP-06 #1885: apply and rollback derive an operation id "
            "(<tenant>/apply|rollback/<mutation>) and read the recorded activation; an apply already "
            "COMMITTED continues from its recorded expected active version."
        ),
        "tests/unit/runtime/adaptive/test_activation_consistency_governed_path.py",
    ),
    # --- 08ed70af8
    (
        "intergrax/runtime/adaptive/agent_design_search/lab_experience_composition.py",
        (
            "AFS-W2-03-P21 #1907: the composition takes production_mode (default True) and passes it to "
            "the controller unchanged: an unset INTERGRAX_AGGREGATE_ACCOUNTING_DB or a volatile owner is "
            "refused; a LAB caller passes False. Earlier changes inside the freshness window covered by "
            "the same head (read at subject level only): 532dd7ae7 AHS-XP-03: enforce the W7D-7 LAB-only "
            "consent in code (#1891); 577e62b78 AHS-XP-03: acceptance fixes (republication refusal, LAB "
            "composition ov."
        ),
        "tests/unit/runtime/adaptive/agent_design_search/test_experience_port_integration.py",
    ),
    (
        "intergrax/runtime/adaptive/agent_design_search/search_controller.py",
        (
            "AFS-W2-03-P21 #1907: the controller takes production_mode (default True): an injected owner "
            "accounting is checked with ensure_owner_accounting_durable, otherwise the owner is built "
            "from the environment under the same production-mode rule. Earlier changes inside the "
            "freshness window covered by the same head (read at subject level only): 54a7372b6 AHS-XP-02:"
            " product price table v2 with verified vendor prices (#1886); 532dd7ae7 AHS-XP-03: enforce "
            "the W7D-7 LAB-only consent in code (#1891); 9a18c912b AHS-XP-02: measured wall time and "
            "parallel work, pinned product price ; cffbda0a4 AFS-W2-08-P59: make getattr audit, Nexus "
            "import classification and sou; 67b261562 AHS-XP-02: acceptance fixes (canonical "
            "re-derivation, price table, dur; and 3 more."
        ),
        (
            "tests/integration/runtime/adaptive/agent_design_search/test_ahs_xp_02_production_accounting.py;"
            " tests/integration/runtime/adaptive/agent_design_search/test_minimum_adaptive_loop.py"
        ),
    ),
    (
        "intergrax/runtime/execution/budget/aggregate_accounting.py",
        (
            "AFS-W2-03-P21 #1907: the accounting store protocol declares is_durable; the in-memory store "
            "reports False. Earlier changes inside the freshness window covered by the same head (read at"
            " subject level only): 54a7372b6 AHS-XP-02: product price table v2 with verified vendor "
            "prices (#1886); 9a18c912b AHS-XP-02: measured wall time and parallel work, pinned product "
            "price ; 67b261562 AHS-XP-02: acceptance fixes (canonical re-derivation, price table, dur; "
            "b2d31edc1 AHS-XP-02: execution-owned aggregate accounting port, price source and."
        ),
        (
            "tests/integration/runtime/adaptive/agent_design_search/test_ahs_xp_02_production_accounting.py;"
            " tests/unit/runtime/adaptive/agent_design_search/test_search_controller_gaps.py"
        ),
    ),
    (
        "intergrax/runtime/execution/budget/owner_accounting_factory.py",
        (
            "AFS-W2-03-P21 #1907: adds DurableAccountingStoreRequired, "
            "DURABLE_ACCOUNTING_STORE_REQUIRED_MSG and ensure_owner_accounting_durable: a volatile owner "
            "is refused in production mode. Earlier changes inside the freshness window covered by the "
            "same head (read at subject level only): 54a7372b6 AHS-XP-02: product price table v2 with "
            "verified vendor prices (#1886); 9a18c912b AHS-XP-02: measured wall time and parallel work, "
            "pinned product price ; 67b261562 AHS-XP-02: acceptance fixes (canonical re-derivation, price"
            " table, dur."
        ),
        (
            "tests/integration/runtime/adaptive/agent_design_search/test_ahs_xp_02_production_accounting.py;"
            " tests/unit/runtime/adaptive/agent_design_search/test_experience_port_integration.py"
        ),
    ),
    (
        "intergrax/runtime/execution/budget/sqlite_accounting_store.py",
        (
            "AFS-W2-03-P21 #1907: the SQLite accounting store declares is_durable = True and refuses an "
            "empty, ':memory:' or 'file:' path. Earlier changes inside the freshness window covered by "
            "the same head (read at subject level only): 67b261562 AHS-XP-02: acceptance fixes (canonical"
            " re-derivation, price table, dur."
        ),
        "tests/unit/runtime/execution/budget/test_ahs_xp_02_price_table_and_durable_owner.py",
    ),
    # --- 56e8343ea
    (
        "agents/external_contractor_adapter/external_work_adapter.py",
        (
            "ECS-S5-42-P18 #1913: the decision recorded for an authorized operation is "
            "canonical_runtime_policy_decision(enforcement_result) in both places (evidence_decision is "
            "that same decision) instead of the snapshot's own decision overridden by the composition's "
            "runtime policy."
        ),
        (
            "tests/unit/agents/external_contractor_adapter/test_p18_adapter_decision_source.py; "
            "tests/unit/agents/external_contractor_adapter/test_pg_fix_a_side_effect_boundary.py"
        ),
    ),
    (
        "intergrax/runtime/observability/reconstruction/bundleless_policy_decisions.py",
        (
            "ECS-S5-42-P18 #1913: reconstruction knows the collaborative_work.decided_by.<layer> reason "
            "codes (collaborative_authority, workspace_policy, resource_policy, composition, ..) as known"
            " bundle-less decisions. Earlier changes inside the freshness window covered by the same head"
            " (read at subject level only): 7c85053e0 ECS-S5-42-P17: revive enforcement gate tests; "
            "bundle-less inner-enforc; 778bce81d ECS-S5-42-P14: accept bundle-less collaborative-work "
            "profile refusals ; 5e5e4f14e AFS-W3-22-P8: accept the reference root admission allow as a "
            "known bun; 564af5d48 AFS-W2-08-P57: reconstruct known bundle-less policy decisions explicit."
        ),
        "tests/unit/runtime/observability/reconstruction/test_collaborative_layer_decision_reconstruction.py",
    ),
    (
        "intergrax/runtime/observability/reconstruction/policy_provenance_projection.py",
        (
            "ECS-S5-42-P18 #1913: the provenance projection carries the typed decision's reason_code. "
            "Earlier changes inside the freshness window covered by the same head (read at subject level "
            "only): 564af5d48 AFS-W2-08-P57: reconstruct known bundle-less policy decisions explicit."
        ),
        "tests/unit/runtime/observability/reconstruction/test_collaborative_layer_decision_reconstruction.py",
    ),
    (
        "intergrax/runtime/policy/meaningful_side_effect_authorization.py",
        (
            "ECS-S5-42-P18 #1913: adds COLLABORATIVE_DECIDED_BY_PREFIX and governance_evidence_decision: "
            "a refused operation is recorded with the decision of the layer that refused it, never with a"
            " runtime ALLOW; the runtime decision is recorded only when the runtime layer decided or "
            "every layer allowed."
        ),
        (
            "tests/unit/agents/external_contractor_adapter/test_p18_adapter_decision_source.py; "
            "tests/unit/agents/external_contractor_adapter/test_pg_fix_a_side_effect_boundary.py"
        ),
    ),
    # --- 8021c450a
    (
        "applications/local_workspace_application/docs/BUILD_AND_DEPLOY.md",
        (
            "AFS-W2-03-P22 #1909: documentation: the in-memory store option is development/test-only and "
            "the composed host always runs the strict profile and refuses to start with it; no product "
            "code."
        ),
        "applications/local_workspace_application/tests/host/test_lkw_inmemory_store_refused.py",
    ),
    (
        "applications/local_workspace_application/tests/host/test_deployment_operations.py",
        ("AFS-W2-03-P22 #1909: test file: stale deployment-operations doubles repaired. Its own witness."),
        "applications/local_workspace_application/tests/host/test_deployment_operations.py",
    ),
    (
        "applications/local_workspace_application/tests/host/test_lkw_inmemory_store_refused.py",
        (
            "AFS-W2-03-P22 #1909: test file: pins the strict refusal of an in-memory store by the LKW "
            "host. Its own witness."
        ),
        "applications/local_workspace_application/tests/host/test_lkw_inmemory_store_refused.py",
    ),
    (
        "intergrax/runtime/background_execution/admission_wiring.py",
        (
            "AFS-W2-03-P22 #1909: formatting only: one error message string is joined onto one line "
            "(kv_store or document_store, not both); no behaviour change."
        ),
        ("NO WITNESS TEST: the causing PR changed no test that references this module; none identified by this record"),
    ),
    # --- 835dadafe
    (
        "intergrax/contracts/agent_runtime_governance.py",
        (
            "AFS-W2-08-P56 #1831: the agent grant gets allowed_tool_ids and is_tool_allowed(capability, "
            "tool_id): the capability grant or the exact tool id granted per tool; a denied capability "
            "always wins."
        ),
        "tests/unit/applications/test_agent_runtime_governance_tool_grants.py",
    ),
    (
        "intergrax/runtime/agent_governance/capability_resolver.py",
        (
            "AFS-W2-08-P56 #1831: the resolver checks grant.is_tool_allowed(capability, tool_id) instead "
            "of is_capability_allowed(capability)."
        ),
        "tests/unit/applications/test_agent_runtime_governance_tool_grants.py",
    ),
    (
        "intergrax/runtime/registry/agent_registry.py",
        (
            "AFS-W2-08-P56 #1831: the registry records per agent whether a ToolProfile clamped its "
            "allowed_tools at registration and exposes tool_profile_applied(agent_id)."
        ),
        "tests/unit/applications/test_agent_runtime_governance_tool_grants.py",
    ),
    (
        "intergrax/runtime/registry/agent_registry_read_view.py",
        ("AFS-W2-08-P56 #1831: the read view delegates tool_profile_applied; typing modernised (List to list)."),
        "tests/unit/applications/test_agent_runtime_governance_tool_grants.py",
    ),
    # --- 54a7372b6
    (
        "intergrax/llm_adapters/base/usage_log.py",
        (
            "AHS-XP-02 #1886: the usage log records tokens per (provider, model) route and exposes "
            "get_run_route_usage(run_id) (None when no call was recorded; unattributed provider or model "
            "is the empty string and is not priceable). Earlier changes inside the freshness window "
            "covered by the same head (read at subject level only): 67b261562 AHS-XP-02: acceptance fixes"
            " (canonical re-derivation, price table, dur."
        ),
        (
            "tests/integration/runtime/adaptive/agent_design_search/test_ahs_xp_02_production_accounting.py;"
            " tests/unit/runtime/execution/budget/test_ahs_xp_02_price_table_and_durable_owner.py"
        ),
    ),
    (
        "intergrax/runtime/adaptive/agent_design_search/owner_accounting_adapter.py",
        (
            "AHS-XP-02 #1886: wall_seconds and parallel_work default to None (not measured, never 0 or 1)"
            " so the arm stays unknown instead of being booked with a fabricated value. Earlier changes "
            "inside the freshness window covered by the same head (read at subject level only): 9a18c912b"
            " AHS-XP-02: measured wall time and parallel work, pinned product price ; 67b261562 "
            "AHS-XP-02: acceptance fixes (canonical re-derivation, price table, dur; b2d31edc1 AHS-XP-02:"
            " execution-owned aggregate accounting port, price source and."
        ),
        "tests/unit/runtime/adaptive/agent_design_search/test_ahs_xp_02_aggregate_accounting.py",
    ),
    (
        "intergrax/runtime/execution/budget/execution_usage_records.py",
        (
            "AHS-XP-02 #1886: the usage reader works per route: get_run_route_usage replaces "
            "get_run_model_usage and totals are keyed by (provider, model). Earlier changes inside the "
            "freshness window covered by the same head (read at subject level only): 67b261562 AHS-XP-02:"
            " acceptance fixes (canonical re-derivation, price table, dur."
        ),
        "tests/unit/runtime/execution/budget/test_ahs_xp_02_price_table_and_durable_owner.py",
    ),
    (
        "intergrax/runtime/execution/budget/price_table.py",
        (
            "AHS-XP-02 #1886: the price table schemas 2 to 4: a price is looked up by (provider, model "
            "id) through routes, a route never inherits another provider's price and an unknown provider "
            "is unpriced; schema 4 is one entry per route; PRICE_TABLE_SCHEMA_VERSION_NOTED and _ROUTED "
            "added; an unpriced entry needs a note. Earlier changes inside the freshness window covered "
            "by the same head (read at subject level only): 9a18c912b AHS-XP-02: measured wall time and "
            "parallel work, pinned product price ; 67b261562 AHS-XP-02: acceptance fixes (canonical "
            "re-derivation, price table, dur."
        ),
        (
            "tests/integration/runtime/adaptive/agent_design_search/test_ahs_xp_02_production_accounting.py;"
            " tests/unit/runtime/execution/budget/test_ahs_xp_02_price_table_and_durable_owner.py"
        ),
    ),
    # --- 04c392ade
    (
        "intergrax/runtime/execution/root_execution_production_composition.py",
        (
            "AHS-XP-01 #1882: the attested configuration is read through public accessors "
            "(final_response_merge_strategy, graph_executor.max_parallel_nodes) instead of private "
            "attributes, and a non-NexusLoop engine raises TypeError instead of failing an assert. "
            "Earlier changes inside the freshness window covered by the same head (read at subject level "
            "only): 3b6cfd043 AHS-XP-01: bind effective configuration to the canonical execution, ha."
        ),
        "tests/integration/runtime/adaptive/agent_design_search/test_default_production_composition.py",
    ),
    (
        "intergrax/runtime/nexus/nexus_loop.py",
        (
            "AHS-XP-01 #1882: adds the read-only final_response_merge_strategy property. Earlier changes "
            "inside the freshness window covered by the same head (read at subject level only): 3e91b79a0"
            " AFS-W2-03-P17: p6 symmetry test in Campaign B R10; NexusLoop laborator; a75edf37c "
            "AFS-W2-03-P7: refuse unset sandbox manager in strict UAEP posture (EDE; abe5e85af "
            "ECS-X-PRODV-R3: explicit executor posture, child run id decision, resu; a546763ac "
            "ECS-X-PRODV-R2: production posture corrections (#1751); 4d3accabf ECS-S5-27-N2: settle the "
            "remaining EQOA-A4-015 rows (#1734); and 1 more."
        ),
        "tests/integration/runtime/adaptive/agent_design_search/test_default_production_composition.py",
    ),
    (
        "intergrax/runtime/nexus/response/final_response_composer.py",
        "AHS-XP-01 #1882: adds the read-only merge_strategy property.",
        "tests/integration/runtime/adaptive/agent_design_search/test_default_production_composition.py",
    ),
    (
        "intergrax/runtime/task/root_execution_port.py",
        (
            "AHS-XP-01 #1882: production runner registration is closed: the marker accepts only a caller "
            "from PRODUCTION_REGISTRATION_OWNER_MODULE (the Execution-owned production composition) and "
            "refuses any other caller. Earlier changes inside the freshness window covered by the same "
            "head (read at subject level only): cffbda0a4 AFS-W2-08-P59: make getattr audit, Nexus import"
            " classification and sou; 3b6cfd043 AHS-XP-01: bind effective configuration to the canonical "
            "execution, ha; 9a31a80bf AFS-W2-08-P47: root execution port uses the identity authority; one"
            " ac; 78197ad3d AHS-XP-01: Execution-owned root execution port and ADAS adapter (#1792."
        ),
        (
            "tests/integration/runtime/adaptive/agent_design_search/test_ahs_xp_02_production_accounting.py;"
            " "
            "tests/integration/runtime/adaptive/agent_design_search/test_default_production_composition.py"
        ),
    ),
    # --- cffbda0a4
    (
        "intergrax/applications/_shared/agent_runtime_governance_wiring.py",
        (
            "AFS-W2-08-P59 #1841: the getattr probe for tool_profile_applied becomes an isinstance check "
            "against the runtime_checkable protocol _ToolProfileAppliedReader; same fail-closed result. "
            "Earlier changes inside the freshness window covered by the same head (read at subject level "
            "only): 835dadafe AFS-W2-08-P56: grant declared, profile-clamped tools per tool id in st."
        ),
        "tests/unit/applications/test_agent_runtime_governance_tool_grants.py",
    ),
    (
        "intergrax/runtime/execution/deadline_authority/projection.py",
        (
            "AFS-W2-08-P59 #1841: the deadline projection takes the structural WallTimeBudget protocol "
            "(max_wall_time_seconds) instead of RunBudget, removing the TYPE_CHECKING import. Earlier "
            "changes inside the freshness window covered by the same head (read at subject level only): "
            "78197ad3d AHS-XP-01: Execution-owned root execution port and ADAS adapter (#1792."
        ),
        "tests/unit/runtime/execution/deadline_authority/test_harness_02_r1_qualification.py",
    ),
    (
        "intergrax/runtime/nexus/posture_contract.py",
        (
            "AFS-W2-08-P59 #1841: adds the runtime_checkable protocols PostureGapsReporting and "
            "UaepExecutorHolder so posture is read by structure instead of getattr. Earlier changes "
            "inside the freshness window covered by the same head (read at subject level only): 65338a36b"
            " ECS-X-PRODV-R5: graph executor posture covers engine, UAEP executor an; 09cba1adb "
            "AFS-W3-23-P2: fail closed on unset UAEP context assembly in strict pos; abe5e85af "
            "ECS-X-PRODV-R3: explicit executor posture, child run id decision, resu; a546763ac "
            "ECS-X-PRODV-R2: production posture corrections (#1751)."
        ),
        ("NO WITNESS TEST: the causing PR changed no test that references this module; none identified by this record"),
    ),
    # --- 65020b765
    (
        "intergrax/contracts/runtime_cost.py",
        (
            "ECS-S5-42-P9 #1892: the aggregate cost carries unmeasured_executions and reports it in the "
            "llm usage dict (executions of unknown cost are counted, not summed as zero); typing "
            "modernised."
        ),
        "tests/unit/contracts/test_runtime_cost.py",
    ),
    (
        "intergrax/runtime/nexus/orchestration/task_finisher.py",
        ("ECS-S5-42-P9 #1892: the finisher passes execution_metrics.unmeasured_executions into the task cost."),
        "tests/integration/runtime/test_nexus_loop_echo.py",
    ),
    (
        "intergrax/runtime/task/task_contract.py",
        (
            "ECS-S5-42-P9 #1892: the task result contract carries unmeasured_executions: int = 0; the "
            "remaining 60 or so changed lines are Optional to | None and List to list typing and an "
            "import reorder."
        ),
        "tests/integration/runtime/test_nexus_loop_echo.py",
    ),
    # --- 522558f4e
    (
        "intergrax/runtime/adaptive/adaptation_models.py",
        (
            "AHS-XP-04/05 #1883: capability_gate_passed and golden_scenario_gate_passed default to False "
            "(a package no longer passes those gates by default)."
        ),
        (
            "tests/integration/runtime/adaptive/test_adaptive_shadow_run.py; "
            "tests/unit/runtime/adaptive/test_activation_consistency.py"
        ),
    ),
    (
        "intergrax/runtime/adaptive/profile_promotion.py",
        (
            "AHS-XP-04/05 #1883: evidence reference handling: references() yields the non-blank "
            "references per evidence item and the ProfileEvidenceReferenceResolver and "
            "ProfileEvidenceStore protocols are added (no store-backed resolver is shipped; stated in the"
            " source as a residual limit). Earlier changes inside the freshness window covered by the "
            "same head (read at subject level only): 12cadfc31 AHS-XP-05: stage-aware mandatory evidence "
            "for AHI profile promotion (#."
        ),
        (
            "tests/unit/runtime/adaptive/test_ahs_xp_04_05_promotion_enforcement.py; "
            "tests/unit/runtime/adaptive/test_profile_promotion_evidence_xp05.py"
        ),
    ),
    (
        "intergrax/runtime/adaptive/promotion_authority.py",
        (
            "AHS-XP-04/05 #1883: the promotion decision must match the package AHI itself issued and "
            "recorded (IssuedPackageLedger, ProposalStoreIssuedLedger), so a self-built consistent "
            "package is refused; the gate flags default to not passed; a required but unrecorded human "
            "decision fails closed. Earlier changes inside the freshness window covered by the same head "
            "(read at subject level only): d919674b2 AHS-XP-04: AHI promotion authority integrity "
            "(#1794)."
        ),
        (
            "tests/unit/runtime/adaptive/test_ahs_xp_04_05_promotion_enforcement.py; "
            "tests/unit/runtime/adaptive/test_promotion_authority_decision.py"
        ),
    ),
    # --- fc7fda660
    (
        "intergrax/runtime/nexus/execution/graph_executor.py",
        (
            "ECS-S5-42-P10 #1902: adds _CurrentEngineAgentExecutor, the agentic router delegate bound to "
            "the executor's current engine, so posture and execution come from one source. Earlier "
            "changes inside the freshness window covered by the same head (read at subject level only): "
            "04c392ade AHS-XP-01: seal production runner registration and attest via public a; cffbda0a4 "
            "AFS-W2-08-P59: make getattr audit, Nexus import classification and sou; 65338a36b "
            "ECS-X-PRODV-R5: graph executor posture covers engine, UAEP executor an; 09cba1adb "
            "AFS-W3-23-P2: fail closed on unset UAEP context assembly in strict pos; abe5e85af "
            "ECS-X-PRODV-R3: explicit executor posture, child run id decision, resu; and 3 more."
        ),
        "tests/unit/runtime/nexus/test_ecs_x_prodv_r5_executor_posture_coverage.py",
    ),
    (
        "intergrax/skills/handoff_operation_store.py",
        (
            "ECS-S5-42-P10 #1902: new narrow port SkillHandoffOperationStore (contains/record, keys "
            "scoped by host profile) with an in-memory implementation; adds no backend."
        ),
        "tests/unit/skills/test_skill_x_recheck_defects.py",
    ),
    (
        "intergrax/skills/host_lifecycle.py",
        (
            "ECS-S5-42-P10 #1902: the skill host lifecycle takes a handoff_operation_store (default "
            "in-memory) and recognises a replayed handoff operation through "
            "_handoff_seen/_handoff_record, so a restarted service with a durable store recognises it."
        ),
        "tests/unit/skills/test_skill_x_recheck_defects.py",
    ),
    # --- 5a9f3295c
    (
        "applications/local_workspace_application/model_runtime_proof/runner.py",
        (
            "ECS-S5-39-MRP #1839: the model-runtime proof runner no longer builds a reference in-memory "
            "document store at construction: the store starts unset and is resolved with "
            "resolve_lkw_runtime_document_store() when needed."
        ),
        "applications/local_workspace_application/tests/model_runtime/test_model_runtime_proof.py",
    ),
    (
        "applications/local_workspace_application/tests/lkw_test_composition.py",
        (
            "ECS-S5-39-MRP #1839: test composition helper: adds durable_runtime_document_store_resolver()"
            " (a file-backed store per call) and uses it to patch resolve_lkw_runtime_document_store; a "
            "test support file, its own witness. Earlier changes inside the freshness window covered by "
            "the same head (read at subject level only): 5bcf3eadd AFS-W2-08-P49: fix host test reds at "
            "their causes (audit trail evidenc."
        ),
        "applications/local_workspace_application/tests/lkw_test_composition.py",
    ),
    # --- d8dd8affb
    (
        "intergrax/applications/_shared/registry_projection.py",
        (
            "AFS-W3-22-P7 #1850: mostly import reordering and line joins; the snapshot builder and "
            "conflict check are reformatted; no behaviour change read in the diff."
        ),
        "tests/unit/applications/test_registry_projection_tool_profile_clamp.py",
    ),
    (
        "intergrax/applications/_shared/registry_projection_descriptor.py",
        (
            "AFS-W3-22-P7 #1850: the projection descriptor rebuilds its registry with a CapabilityBundle "
            "carrying the pinned tool and skill profiles, so the rebuilt registry is clamped exactly as "
            "in the original build."
        ),
        "tests/unit/applications/test_registry_projection_tool_profile_clamp.py",
    ),
    # --- 71a46fb16
    (
        "intergrax/platform/enterprise_audit/data/changed_since_impact_map.v1.json",
        (
            "ECS-S5-42-P13 #1905: adds exact-file FULL impact entries (for example "
            "intergrax/fastapi_core/execution/adapters/in_flight_adapter.py with its ENT-A-* ids) for 19 "
            "PDC-touched modules; data only. Earlier changes inside the freshness window covered by the "
            "same head (read at subject level only): c7a5253b7 ECS-S1-16-R1: drop six impact entries, "
            "replay-x rows, audit to 2bfbe69; 7a0a44e65 ECS-S1-16: owner, PDC-X mapping, gate audit and "
            "evidence record v2 (#1."
        ),
        "tests/qualification/ent_audit_x/unit/test_changed_since_impact_map.py",
    ),
    (
        "intergrax/platform/enterprise_audit/impact_map.py",
        (
            "ECS-S5-42-P13 #1905: the exact-file list gains the same modules (in_flight_adapter and the "
            "adaptive modules activation_consistency, adaptation_executor, adaptation_models, "
            "policy_learning_approval, profile_promotion, promotion_authority, ..). Earlier changes "
            "inside the freshness window covered by the same head (read at subject level only): c7a5253b7"
            " ECS-S1-16-R1: drop six impact entries, replay-x rows, audit to 2bfbe69; 7a0a44e65 "
            "ECS-S1-16: owner, PDC-X mapping, gate audit and evidence record v2 (#1."
        ),
        "tests/qualification/ent_audit_x/unit/test_changed_since_impact_map.py",
    ),
    # --- a473a6c87
    (
        "intergrax/runtime/governance/contracts/stage_approval.py",
        (
            "AHS-XP-07 #1796: new Governance-owned contract for promotion stage approvals: an approval "
            "reference is an opaque token that grants nothing until verify finds a stored, in-scope, "
            "unexpired, unrevoked record; StageApprovalStage (shadow, canary, ..)."
        ),
        "tests/unit/runtime/governance/test_sqlite_stage_approval_store.py",
    ),
    (
        "intergrax/runtime/governance/sqlite_stage_approval_store.py",
        (
            "AHS-XP-07 #1796: new durable SQLite stage approval store: only a hash of the reference is "
            "stored; a reference without a record, in another scope, past its timeout (default 24 h, "
            "maximum 7 days) or revoked is refused; records survive a new instance."
        ),
        "tests/unit/runtime/governance/test_sqlite_stage_approval_store.py",
    ),
    # --- 69b338d49
    (
        "applications/governed_contractor_application/tests/host/test_env_example_queue_worker_default.py",
        ("ECS-S5-42-P3 #1864: test file added by #1864 as a witness of a REPIN_5 section 5b item; its own witness."),
        "applications/governed_contractor_application/tests/host/test_env_example_queue_worker_default.py",
    ),
    # --- 564af5d48
    (
        "intergrax/contracts/execution_reconstruction_policy_provenance.py",
        "AFS-W2-08-P57 #1830: the provenance record carries policy_bundle_attested: bool = True.",
        "tests/unit/runtime/observability/reconstruction/test_decision_provenance_bundleless.py",
    ),
    # --- 8ce6083d8
    (
        "intergrax/distributed/providers/redis_idempotency_store.py",
        (
            "AFS-W2-09-R2 #1813: the tenant part of the idempotency key is percent-escaped ('%' and ':') "
            "so tenant ids containing a colon cannot collide; the schema-version assertions are "
            "reformatted."
        ),
        "tests/unit/runtime/tools/test_nt10_idempotency_store_tenant_isolation.py",
    ),
    # --- 5c10fa9d4
    (
        "intergrax/integrations/providers/relational_store/postgresql/adapter.py",
        (
            "ECS-S5-34-T1 5c10fa9d4: per-fetch cancel tokens: a _FetchCancelToken per bounded fetch "
            "replaces the single _bounded_fetch_active/_cancel_requested flags, so a cancel reaches every"
            " bounded fetch in progress. Additive to the existing TOOL-LIFE-X row of this path."
        ),
        "tests/unit/integrations/providers/relational_store/test_postgresql_bounded_fetch.py",
    ),
    # --- 3b6cfd043
    (
        "intergrax/runtime/adaptive/agent_design_search/canonical_execution_adapter.py",
        (
            "AHS-XP-01 #1835: the requested configuration omits an unset max_parallel_nodes; the "
            "production port guard uses is_production_root_execution_port(port) instead of "
            "isinstance(CanonicalRootExecutionPort); the effective configuration is the one the runner "
            "attested (applied_configuration), falling back to the request when nothing was applied. "
            "Earlier changes inside the freshness window covered by the same head (read at subject level "
            "only): 78197ad3d AHS-XP-01: Execution-owned root execution port and ADAS adapter (#1792."
        ),
        (
            "tests/integration/runtime/adaptive/agent_design_search/test_default_production_composition.py;"
            " tests/integration/runtime/adaptive/agent_design_search/test_production_execution_path.py"
        ),
    ),
    # --- 2ca908197
    (
        "intergrax/runtime/nexus/agents/catalog_declarative_invoker.py",
        (
            "ECS-S5-42-P8 #1888: adds the runtime_checkable CatalogHostPolicyBundleCarrier protocol "
            "(policy_bundle), kept apart from CatalogHostDeclarativeToolInvoker so that invokers without "
            "a bundle still match it. Earlier changes inside the freshness window covered by the same "
            "head (read at subject level only): 023321760 ECS-S5-39-MRP-F1: carry the host policy bundle "
            "into the declarative ca."
        ),
        "tests/qualification/trace_x/_trace_x_p4_production_composition_registry.py",
    ),
    # --- 9c43199e9
    (
        "intergrax/runtime/nexus/tools/invoker.py",
        (
            "ECS-S5-42-P16 #1906: swapping the idempotency store: the invoker stops admission "
            "(_admission_stopped; new _RuntimeToolInvokerNotAcceptingAttemptsError) and builds the "
            "replacement over its own dependency attempt boundary instead of releasing that ownership "
            "first, so a failed build leaves the old invoker operational. Earlier changes inside the "
            "freshness window covered by the same head (read at subject level only): 202c4e8b8 "
            "ECS-S5-42-P1: refuse non-ASCII signature headers; keep tool boundary o; 02f3d12ac "
            "AFS-W2-03-P6: one terminal classification helper for both invoker bran."
        ),
        "tests/unit/runtime/nexus/tools/test_runtime_tool_invoker_swap_drain_failure.py",
    ),
    # --- 0102b241d
    (
        "intergrax/runtime/nexus/uaep/uaep_executor.py",
        (
            "AFS-W2-03-P16 #1826: adds a module logger and logs a warning when the laboratory posture "
            "skips the sandbox manager (default SandboxSessionManager used) or canonical context assembly"
            " (context_engine or llm_adapter unset). Earlier changes inside the freshness window covered "
            "by the same head (read at subject level only): a75edf37c AFS-W2-03-P7: refuse unset sandbox "
            "manager in strict UAEP posture (EDE; 09cba1adb AFS-W3-23-P2: fail closed on unset UAEP "
            "context assembly in strict pos; 4d3accabf ECS-S5-27-N2: settle the remaining EQOA-A4-015 "
            "rows (#1734)."
        ),
        "tests/unit/agents/test_uaep_executor_laboratory_posture_not_silent.py",
    ),
    # --- 5446be142
    (
        "intergrax/runtime/vendor_knowledge/sync_runtime.py",
        (
            "AFS-W3-22-P10 #1910: the vendor knowledge sync wrapper implements the full "
            "ConditionalDocumentStore contract over the wrapped store; query cursor codec, "
            "process-restart durability and partition atomic batches are derived from it, never asserted "
            "by the wrapper."
        ),
        "tests/unit/runtime/vendor_knowledge/test_sync_runtime_namespaced_store_contract.py",
    ),
)
