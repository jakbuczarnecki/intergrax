# © Artur Czarnecki. All rights reserved.

"""AFS-W7-05-P353 dispositions: product paths of the tenant-isolation change (PR 2357 and PR 2361).

IMPLEMENTED — PENDING VERIFICATION: no evidence file named here was run for these rows, and they are not an
independent replay or audit. Each row states, from the diff of the latest commit of the path, what that commit did
and how its evidence file relates to the module; where no test exercises a path the row says so. The head of a row is
that latest commit.
"""

from __future__ import annotations

from typing import Final

_H_D02F5D3ACC: Final[str] = "d02f5d3acc787ec100abb500af3a0711e544fc44"  # RAG run tenant
_H_7BE44796B8: Final[str] = "7be44796b8647488dabad3e3f72d86a9dae9dbd0"  # RAG wired store, job keys
_H_AB2B225B47: Final[str] = "ab2b225b47e8cd47d18f4bd10cbddc17f37f903e"  # bus, interaction, notify, eval
_H_56FC54FB5C: Final[str] = "56fc54fb5cc91aa0202b7e9ff4344d6507a3d5b1"  # invoker wiring tenant
_H_B3EACB8FCC: Final[str] = "b3eacb8fcc6d480b66cd6ca1d035b12bf987d770"  # store, SQL, graph, document tools
_H_AF309F5FE4: Final[str] = "af309f5fe43ca063da42a8c4c72222385ea517fe"  # Celery by-id
_H_1D22698FF1: Final[str] = "1d22698ff1b845a6ffa7b18d5c2f5c1f3f4e0969"  # one host, one tenant
_H_A1C5CB6D0F: Final[str] = "a1c5cb6d0fe8db467b99e087bb88359035dee6f0"  # gate in the host layer
_H_2FF335EAB4: Final[str] = "2ff335eab4734237d8bc883d5701109ea9330e99"  # worker, app-owned tools, /runs
_H_899F4EC6B6: Final[str] = "899f4ec6b674b5e5d7e9b837d43856b75747d966"  # keyless strict contractor
_H_4998E71681: Final[str] = "4998e71681028fe25dd832d0fe09fdda88f1f625"  # same-instance cloud owner
_H_770A679A04: Final[str] = "770a679a041a1b38879a211e7be4e8c338b3227a"  # fail-closed vector store gate, churn removed
_H_FC9A64F51B: Final[str] = "fc9a64f51bcc9dd8ddb1b2bded3ce0d4b04c5b95"  # vector store health, collections gated

_T_CORE: Final[str] = "tests/unit/tools/core/test_run_tenant_bound_tools.py"
_T_GATES: Final[str] = "tests/unit/tools/core/test_tool_tenant_isolation_gates.py"
_T_RAG: Final[str] = "tests/unit/tools/providers/rag/test_rag_run_tenant_binding.py"
_T_CELERY: Final[str] = "tests/unit/queueing/providers/test_celery_task_queue.py"
_T_DISPUTE: Final[str] = "applications/dispute_sim_application/tests/host/test_dispute_sim_host_smoke.py"
_T_GOVERNED: Final[str] = (
    "applications/governed_contractor_application/tests/host/test_strict_factory_post_run_governance.py"
)
_T_LEGAL: Final[str] = "applications/legal_application/tests/host/test_legal_runs_tenant_binding.py"
_T_LKW: Final[str] = "applications/local_workspace_application/tests/host/test_lkw_host_tenant_gate.py"
_T_RESEARCH: Final[str] = "applications/research_application/tests/host/test_research_host_tenant_gate.py"

_DIRECT: Final[str] = "the evidence file imports the module"
_APP: Final[str] = "the evidence file is the host test of that application"
_HANDLERS: Final[str] = "the evidence file exercises the handlers of the module"
_WIRED: Final[str] = "handlers moved to the run-tenant wired-store base class"
_RUN: Final[str] = "handler moved to the RAG run-tenant base class"

# (path, head, what the commit did, relation of the evidence file, evidence file)
_ENTRIES: Final[tuple[tuple[str, str, str, str, str], ...]] = (
    ("intergrax/tools/providers/rag/handler.py", _H_D02F5D3ACC, _RUN, _HANDLERS, _T_RAG),
    ("intergrax/tools/providers/rag/preview_handler.py", _H_D02F5D3ACC, _RUN, _HANDLERS, _T_RAG),
    ("intergrax/tools/providers/rag/ingest_handler.py", _H_D02F5D3ACC, _RUN, _HANDLERS, _T_RAG),
    ("intergrax/tools/providers/rag/ingest_job_handler.py", _H_D02F5D3ACC, _RUN, _HANDLERS, _T_RAG),
    ("intergrax/tools/providers/rag/graph_maintenance_handler.py", _H_D02F5D3ACC, _RUN, _HANDLERS, _T_RAG),
    (
        "intergrax/tools/providers/rag/ingest_service.py",
        _H_D02F5D3ACC,
        "refuses ingest into a vector store bound to another tenant",
        _DIRECT,
        "tests/unit/tools/providers/rag/test_rag_ingest.py",
    ),
    ("intergrax/tools/providers/rag/index_lifecycle_handler.py", _H_7BE44796B8, _WIRED, _HANDLERS, _T_RAG),
    ("intergrax/tools/providers/rag/lifecycle_handler.py", _H_7BE44796B8, _WIRED, _HANDLERS, _T_RAG),
    ("intergrax/tools/providers/rag/list_collections_handler.py", _H_7BE44796B8, _WIRED, _HANDLERS, _T_RAG),
    (
        "intergrax/tools/providers/rag/graph_maintenance_service.py",
        _H_7BE44796B8,
        "bound an explicit job idempotency key to the tenant",
        _DIRECT,
        "tests/unit/tools/providers/rag/test_graph_maintenance_job.py",
    ),
    (
        "intergrax/tools/providers/rag/ingest_job_service.py",
        _H_7BE44796B8,
        "bound an explicit job idempotency key to the tenant",
        _DIRECT,
        "tests/unit/tools/providers/rag/test_rag_schedule_ingest_job.py",
    ),
    (
        "intergrax/tools/providers/rag/USAGE.md",
        _H_7BE44796B8,
        "documented the run-tenant rules of the RAG tools",
        "documentation; no test exercises this file, the evidence file covers the rules it describes",
        _T_RAG,
    ),
    (
        "intergrax/tools/providers/rag/run_tenant.py",
        _H_770A679A04,
        "moved the run-tenant check to the shared core handler",
        _DIRECT,
        _T_RAG,
    ),
    (
        "intergrax/tools/core/run_tenant_handler.py",
        _H_AB2B225B47,
        "added the shared run-tenant tool handler and refusal",
        _DIRECT,
        _T_CORE,
    ),
    (
        "intergrax/tools/providers/eval/handlers.py",
        _H_AB2B225B47,
        "bound the trajectory handler to the run tenant",
        _HANDLERS,
        _T_CORE,
    ),
    (
        "intergrax/tools/providers/interaction/handlers.py",
        _H_AB2B225B47,
        "bound the interaction handlers to the run tenant",
        _HANDLERS,
        _T_CORE,
    ),
    (
        "intergrax/tools/providers/message_bus/handlers.py",
        _H_AB2B225B47,
        "bound the message bus handlers to the run tenant",
        _HANDLERS,
        _T_CORE,
    ),
    (
        "intergrax/tools/providers/notify/handlers.py",
        _H_AB2B225B47,
        "bound the notify handlers to the run tenant",
        _HANDLERS,
        _T_CORE,
    ),
    (
        "intergrax/runtime/nexus/errors/tool_scope_violation_error.py",
        _H_56FC54FB5C,
        "added the host tenant violation error and its reason codes",
        _DIRECT,
        _T_GATES,
    ),
    (
        "intergrax/runtime/nexus/tools/invoker.py",
        _H_2FF335EAB4,
        "uses the wiring tenant of application-owned registrations",
        _DIRECT,
        _T_GATES,
    ),
    (
        "intergrax/tools/providers/codecraft/service.py",
        _H_B3EACB8FCC,
        "the ephemeral tool listing always checks session ownership",
        _DIRECT,
        _T_GATES,
    ),
    (
        "intergrax/tools/providers/database/handlers.py",
        _H_B3EACB8FCC,
        "raw SQL runs only on a configured port, never on the platform profile store",
        _HANDLERS,
        _T_GATES,
    ),
    (
        "intergrax/tools/providers/document/handlers.py",
        _H_B3EACB8FCC,
        "bound the document parse handlers to an allowlisted source",
        _HANDLERS,
        _T_GATES,
    ),
    (
        "intergrax/tools/providers/graph/handlers.py",
        _H_B3EACB8FCC,
        "refuses raw graph queries on the store shared with graph RAG and foreign-tenant nodes",
        _HANDLERS,
        _T_GATES,
    ),
    (
        "intergrax/tools/providers/records/handlers.py",
        _H_770A679A04,
        "record partitions reached are those of the run tenant",
        _HANDLERS,
        _T_GATES,
    ),
    (
        "intergrax/tools/providers/vector_store/handlers.py",
        _H_FC9A64F51B,
        "the wired store serves the run tenant only",
        _HANDLERS,
        _T_GATES,
    ),
    (
        "intergrax/integrations/_shared/cloud_task_queue.py",
        _H_4998E71681,
        "serves same-instance tasks from the in-memory owner record when no store is composed",
        _DIRECT,
        _T_CORE,
    ),
    (
        "intergrax/queueing/providers/celery/celery_task_queue.py",
        _H_770A679A04,
        "bound by-id status, result and cancel to the tenant task index",
        _DIRECT,
        _T_CELERY,
    ),
    ("intergrax/queueing/task_index.py", _H_AF309F5FE4, "added the tenant index lookup", _DIRECT, _T_CELERY),
    (
        "intergrax/applications/_shared/queue_worker_wiring.py",
        _H_AF309F5FE4,
        "passes the key-value store to the Celery task queue",
        _DIRECT,
        "tests/unit/applications/test_queue_worker_active_work_wiring.py",
    ),
    (
        "intergrax/runtime/task/host_tenant_gate.py",
        _H_2FF335EAB4,
        "moved the host tenant gate to the runtime task layer",
        _DIRECT,
        _T_LKW,
    ),
    (
        "intergrax/runtime/execution/host_task.py",
        _H_A1C5CB6D0F,
        "removed the tenant binding from the execution core; the module equals its revalidated state",
        "the evidence file exercises the host execution subclass outside the module",
        _T_LKW,
    ),
    (
        "intergrax/applications/_shared/harness_host_runtime.py",
        _H_2FF335EAB4,
        "imports the gate from the runtime task layer",
        "the evidence file exercises it through the governed contractor factory",
        _T_GOVERNED,
    ),
    (
        "applications/research_application/serving/fastapi_router.py",
        _H_2FF335EAB4,
        "imports the gate from the runtime task layer",
        _APP,
        _T_RESEARCH,
    ),
    (
        "intergrax/applications/_shared/host_tenant_refusal.py",
        _H_2FF335EAB4,
        "added the run service that refuses a foreign tenant at admission",
        "the legal host registers it; whether a node of the evidence file reaches it was not established",
        _T_LEGAL,
    ),
    (
        "applications/lab_application/host/run_tenant_gate.py",
        _H_2FF335EAB4,
        "imports the gate from the runtime task layer",
        "the evidence file exercises the lab run tenant gate",
        "tests/unit/applications/test_afs_w7_10_lab_run_tenant.py",
    ),
    (
        "applications/dispute_sim_application/host/factory.py",
        _H_2FF335EAB4,
        "run admission refuses a foreign tenant",
        _APP,
        _T_DISPUTE,
    ),
    (
        "applications/dispute_sim_application/serving/fastapi_router.py",
        _H_2FF335EAB4,
        "imports the gate from the runtime task layer",
        _APP,
        _T_DISPUTE,
    ),
    (
        "applications/dispute_sim_application/tests/host/conftest.py",
        _H_1D22698FF1,
        "test key names the host tenant",
        "fixture support of the evidence file",
        _T_DISPUTE,
    ),
    (_T_DISPUTE, _H_1D22698FF1, "added the foreign-tenant refusal node", "the row is the test itself", _T_DISPUTE),
    (
        "applications/governed_contractor_application/host/factory.py",
        _H_899F4EC6B6,
        "gates a host without strict binding on its key tenant, else its composed tenant",
        _APP,
        _T_GOVERNED,
    ),
    (
        _T_GOVERNED,
        _H_899F4EC6B6,
        "pins the run tenant without a strict binding and the refusal of several key tenants",
        "the row is the test itself",
        _T_GOVERNED,
    ),
    (
        "applications/legal_application/host/factory.py",
        _H_2FF335EAB4,
        "run admission refuses a foreign tenant",
        _APP,
        _T_LEGAL,
    ),
    (
        _T_LEGAL,
        _H_2FF335EAB4,
        "pins the 403 of a foreign run at admission",
        "the row is the test itself",
        _T_LEGAL,
    ),
    (
        "applications/legal_application/tests/host/test_legal_host_app.py",
        _H_A1C5CB6D0F,
        "the test key and request name the host tenant",
        "the row is the test itself",
        "applications/legal_application/tests/host/test_legal_host_app.py",
    ),
    (
        "applications/local_workspace_application/host/factory.py",
        _H_1D22698FF1,
        "registered the host tenant refusal",
        _APP,
        _T_LKW,
    ),
    (
        "applications/local_workspace_application/serving/tenant_authority.py",
        _H_1D22698FF1,
        "request authority refuses a principal of another tenant",
        _APP,
        _T_LKW,
    ),
    (
        _T_LKW,
        _H_2FF335EAB4,
        "imports the gate from the runtime task layer",
        "the row is the test itself",
        _T_LKW,
    ),
    (
        "applications/research_application/host/factory.py",
        _H_1D22698FF1,
        "registered the host tenant refusal",
        _APP,
        _T_RESEARCH,
    ),
    (_T_RESEARCH, _H_1D22698FF1, "added the Research host tenant gate test", "the row is the test itself", _T_RESEARCH),
    (
        "intergrax/applications/_shared/application_owned_tool_conformance.py",
        _H_770A679A04,
        "carries the wiring tenant into registrations",
        _DIRECT,
        "tests/unit/applications/test_application_owned_tool_conformance.py",
    ),
    (
        "intergrax/applications/_shared/application_owned_tool_wiring.py",
        _H_2FF335EAB4,
        "passes the wiring context tenant to application-owned registrations",
        "whether a node of the evidence file reaches the changed line was not established",
        "tests/unit/applications/test_application_owned_tool_conformance.py",
    ),
    (
        "intergrax/applications/_shared/mcp_server_engine.py",
        _H_2FF335EAB4,
        "keeps the registration wiring tenant when filtering tools",
        "no node is known to exercise the changed line",
        "tests/unit/tools/core/test_tool_tenant_isolation_gates.py",
    ),
    (
        "intergrax/runtime/task/nexus_worker_execution.py",
        _H_2FF335EAB4,
        "binds the self-composed worker execution to the host tenant",
        "the evidence file exercises the self-composed worker",
        "tests/unit/runtime/task/test_nexus_worker_governance_admission.py",
    ),
    (
        "intergrax/runtime/task/worker_bootstrap.py",
        _H_2FF335EAB4,
        "requires the host tenant for a self-composed worker",
        "the evidence file exercises the self-composed worker",
        "tests/unit/runtime/task/test_nexus_worker_governance_admission.py",
    ),
    (
        "intergrax/tools/registry/runtime.py",
        _H_770A679A04,
        "added the registration wiring tenant",
        "the evidence file exercises the registry through the invoker",
        "tests/unit/tools/core/test_tool_tenant_isolation_gates.py",
    ),
)

AFS_W7_P353_PROD_DELTA_ROWS: Final[tuple[tuple[str, str, str, str], ...]] = tuple(
    (
        head,
        path,
        f"AFS-W7-05-P353 (PENDING VERIFICATION, evidence not run): {change}; {relation}.",
        evidence,
    )
    for path, head, change, relation, evidence in _ENTRIES
)

AFS_W7_P353_QUALIFICATION_HEADS: Final[frozenset[str]] = frozenset(head for _, head, _, _, _ in _ENTRIES)
