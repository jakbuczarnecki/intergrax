# © Artur Czarnecki. All rights reserved.

"""Every store the factory writes to, and what deletion can prove about each one.

A module that writes anywhere must be named here; ``tests/intake/test_stores.py`` fails otherwise.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

Disposition = Literal["ERASE", "NO_CUSTOMER_CONTENT", "NOT_PERSISTED", "NOT_PROVEN"]


@dataclass(frozen=True, slots=True)
class DataStore:
    store_id: str
    owner: str
    disposition: Disposition
    detail: str
    #: Factory modules that write to this store.
    writers: tuple[str, ...] = ()


DATA_STORES: tuple[DataStore, ...] = (
    DataStore(
        "sfx.source_content",
        "SFX intake, on the platform Collaborative Work content store",
        "ERASE",
        "released source bytes, one object per processing, erased by digest and read back",
        ("intake/holding_content.py", "intake/service.py"),
    ),
    DataStore(
        "sfx.artifact_records",
        "SFX persistence",
        "NO_CUSTOMER_CONTENT",
        "the data plane writes digests and declared metadata; no factory path builds a record from customer data",
        (
            "autonomy/service.py",
            "backtest/service.py",
            "candidates/service.py",
            "catalog/family_assets.py",
            "catalog/instantiation.py",
            "catalog/reuse.py",
            "catalog/service.py",
            "customer_model/service.py",
            "customer/closing.py",
            "customer/opening.py",
            "customer/records.py",
            "deployment/incident.py",
            "deployment/service.py",
            "discovery/root_cause.py",
            "dossier/assembler.py",
            "evaluation/service.py",
            "execution/connection_qualification.py",
            "execution/recorded.py",
            "execution/write_path.py",
            "intake/dataplane.py",
            "handover/operations.py",
            "handover/publish.py",
            "handover/receive.py",
            "handover/store.py",
            "jobs/service.py",
            "links/graph_record.py",
            "links/service.py",
            "takeover/operations.py",
            "measurement/service.py",
            "mission/driver.py",
            "mission/engineering_adapter.py",
            "model_configuration/service.py",
            "model_configuration/store.py",
            "monitoring/plan.py",
            "monitoring/service.py",
            "persistence/artifacts.py",
            "persistence/lifecycle.py",
            "persistence/missions.py",
            "persistence/sessions.py",
            "regeneration/service.py",
            "register/approval.py",
            "register/owners.py",
            "register/reuse.py",
            "resolution/strategy.py",
            "resolution/strategy_decision.py",
            "safety/recorded.py",
            "scheduling/service.py",
            "services/certification.py",
            "services/delivery.py",
            "services/discovery_records.py",
            "services/lifecycle.py",
            "services/mission_run.py",
            "services/operations.py",
            "services/product.py",
            "value/opportunity.py",
            "value/service.py",
        ),
    ),
    DataStore(
        "sfx.diagnostic_findings",
        "SFX discovery, on SFX persistence",
        "NOT_PROVEN",
        "record keys, recomputed amounts and masked statements of findings; append-only records, not erased",
        (
            "customer_map/rediagnosis.py",
            "discovery/finding_service.py",
            "portfolio/service.py",
        ),
    ),
    DataStore(
        "sfx.proposal_packages",
        "SFX proposal, on SFX persistence",
        "NOT_PROVEN",
        "masked copies of finding statements and record texts; append-only records, not erased",
        ("proposal/service.py", "proposal/export.py"),
    ),
    DataStore(
        "sfx.deployment_starts",
        "SFX deployment, on the platform conditional document store and task queue",
        "NO_CUSTOMER_CONTENT",
        "start keys (event, request and occurrence identifiers), times and digests; no event body is taken",
        ("deployment/ledger.py", "scheduling/guard.py"),
    ),
    DataStore(
        "sfx.suspension_state",
        "SFX deployment, on the platform conditional document store",
        "NO_CUSTOMER_CONTENT",
        "suspension state, run and write markers: identifiers, codes and digests only",
        ("deployment/journal.py", "deployment/suspension.py"),
    ),
    DataStore(
        "sfx.intake_datasets",
        "SFX intake",
        "NOT_PERSISTED",
        "imported tables stay in the memory of the caller; the data plane keeps none",
    ),
    DataStore(
        "sfx.pdf_work_files",
        "SFX intake",
        "NOT_PERSISTED",
        "the PDF reader of the platform takes a path; the copy lies in a temporary folder removed after reading",
        ("intake/read_pdf.py",),
    ),
    DataStore(
        "sfx.engineering_files",
        "SFX engineering and safety",
        "NO_CUSTOMER_CONTENT",
        "generated code and gate snapshots; no run path takes customer data",
        (
            "engineering/agentic/ledger.py",
            "engineering/scaffold.py",
            "safety/dependencies.py",
            "safety/sast.py",
            "safety/snapshot.py",
        ),
    ),
    DataStore(
        "sfx.report_packages",
        "SFX reporting",
        "NO_CUSTOMER_CONTENT",
        "only runs of the LAB class are reported and packaged",
        ("reporting/bundle.py",),
    ),
    DataStore(
        "sfx.takeover_files",
        "SFX takeover",
        "NO_CUSTOMER_CONTENT",
        "repository takeover takes synthetic sources only",
        ("takeover/repository.py", "takeover/scenario_list.py"),
    ),
    DataStore(
        "sfx.job_state",
        "SFX jobs",
        "NO_CUSTOMER_CONTENT",
        "progress and run state of jobs",
        ("jobs/progress.py", "jobs/sandbox_run.py", "persistence/checkpoints.py"),
    ),
    DataStore(
        "sfx.schema_files",
        "SFX contracts",
        "NO_CUSTOMER_CONTENT",
        "exported JSON schemas",
        ("contracts/schema_export.py",),
    ),
    DataStore(
        "sfx.typed_text",
        "SFX discovery",
        "NOT_PROVEN",
        "text a person types may repeat customer data; these records are append-only and are not erased",
    ),
    DataStore("platform.logs", "platform operator", "NOT_PROVEN", "no erasure or search contract for logs"),
    DataStore(
        "platform.backups",
        "storage operator",
        "NOT_PROVEN",
        "backups and object versions of the storage backend cannot be reached",
    ),
    DataStore(
        "sfx.audit_export",
        "SFX audit export, manifest on the platform Collaborative Work content store",
        "NO_CUSTOMER_CONTENT",
        "the manifest holds paths and digests; written files are the caller's copy, masked by the bound masker",
        ("audit_export/service.py",),
    ),
    DataStore("platform.event_store", "platform runtime", "NOT_PROVEN", "no erasure contract for runtime events"),
    DataStore(
        "external.sub_processors",
        "sub-processors named in the processing record",
        "NOT_PROVEN",
        "a model provider or other sub-processor keeps its own copies; ask it for its own confirmation",
    ),
)

MISSING_PLATFORM: tuple[str, ...] = (
    "no platform owner of the customer data plane (finding E-6, decision OD-P-03)",
    "ArtifactContentStore has no delete; content is erased directly in the object storage",
    "no erasure contract for logs, backups or the runtime event store",
)
