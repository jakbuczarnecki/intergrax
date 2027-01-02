# © Artur Czarnecki. All rights reserved.

"""``StudioResources`` of a started LAB host, built from existing platform implementations.

One data directory holds the durable local stores; the integration profile selects object
and document storage, and a profile without object storage gets the platform filesystem
provider rooted in that directory. A profile without document storage gets the platform
PostgreSQL document store when the environment names a server; the platform registers no
integration provider for it, so its own composition function is called. What has no platform
implementation here stays unbound and is named in ``HostResources.unbound``. There is no
in-memory fallback.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from agents.scenario_factory.contracts import ScenarioTestPlan, TestCase
from agents.scenario_factory.customer import CustomerAccess
from agents.scenario_factory.intake.erasure import ObjectStorageContentEraser
from agents.scenario_factory.services.decisions import PlatformApprovalDecisions, approval_payload_codecs
from agents.scenario_factory.takeover.scenario_list import LIST_FILE, ScenarioList, load_list
from agents.scenario_factory.testplan import CaseInput, TenantRuntimeRequests
from intergrax.applications.contracts.environment_profile import ApplicationEnvironmentProfile
from intergrax.capability_catalog.adapters.skill import SkillBundleCatalogSource
from intergrax.capability_catalog.adapters.tool import ToolBundleCatalogSource
from intergrax.capability_catalog.federation import FederatedCapabilityCatalog
from intergrax.collaborative_work.authority import CollaborativeWorkAuthorityResolver
from intergrax.collaborative_work.content_storage import ObjectStorageArtifactContentStore
from intergrax.collaborative_work.enforcement_gate import CollaborativeWorkEnforcementGate
from intergrax.collaborative_work.persistence import (
    CollaborativeWorkRepositoriesWithArtifacts,
    open_sqlite_collaborative_work_repositories,
)
from intergrax.collaborative_work.policy_source import CollaborativePolicyEvaluator
from intergrax.contracts.runtime_policy_bundle import ImmutableRuntimePolicyBundle
from intergrax.integrations.contracts.base import IntegrationCategory
from intergrax.integrations.contracts.binding import IntegrationBinding
from intergrax.integrations.contracts.document_store import ConditionalDocumentStore
from intergrax.integrations.contracts.object_storage import ConditionalObjectStorage
from intergrax.integrations.providers.document_store.postgresql import create_postgresql_document_store
from intergrax.integrations.providers.object_storage.filesystem.manifest import (
    MANIFEST as FILESYSTEM_OBJECT_STORAGE,
)
from intergrax.integrations.providers.relational_store.postgresql.config import (
    ENV_POSTGRESQL_DSN,
    ENV_POSTGRESQL_HOST,
    PostgreSQLIntegrationConfig,
)
from intergrax.integrations.registry.factory import resolve
from intergrax.integrations.registry.profile import IntegrationProfile
from intergrax.queueing.worker.retry_policy import RetryPolicy
from intergrax.runtime.events.evidence_persistence_adapter import RuntimeEventPersistenceEvidenceAdapter
from intergrax.runtime.events.stores.sqlite_runtime_event_store import SQLiteRuntimeEventStore
from intergrax.runtime.execution.agent_runtime_io import RuntimeRequest
from intergrax.runtime.execution.decision_finalization_composition import (
    require_strict_decision_finalization_persistence,
    resolve_decision_finalization_db_path,
)
from intergrax.runtime.execution.sqlite_decision_finalization_persistence import (
    SQLiteDecisionFinalizationPersistence,
)
from intergrax.runtime.human.store import SQLiteHumanDecisionStore
from intergrax.runtime.long_running.store import SQLiteTaskCheckpointStore
from intergrax.runtime.nexus.session.session_manager import SessionManager
from intergrax.runtime.nexus.session.sqlite_session_storage import SQLiteSessionStorage
from intergrax.runtime.policy.runtime_policy_bundle_evaluator import RuntimePolicyBundleEvaluator
from intergrax.runtime.replay.metrics import ExecutionMetricsEngine
from intergrax.runtime.tools.sqlite_idempotency_store import SQLiteIdempotencyStore
from intergrax.skills.registry.bootstrap import register_default_skills
from intergrax.tools.registry.bootstrap import register_default_tools

from scenario_studio_application.host.composition import (
    RUN_RECORDER_PRINCIPAL_ID,
    CollaborativeWorkResources,
    JobResources,
    SandboxResources,
    StudioResources,
)
from scenario_studio_application.host.platform_sandbox import profile_sandbox_host, select_sandbox_runtime
from scenario_studio_application.host.sandbox import SandboxEvidence
from scenario_studio_application.host.settings import ScenarioStudioApplicationSettings
from scenario_studio_application.operation.worker import RUNTIME_DIR

COLLABORATIVE_WORK_DB = "collaborative_work.sqlite"
HUMAN_DECISIONS_DB = "human_decisions.sqlite"
#: Root of the filesystem object storage, below the data directory.
OBJECT_STORAGE_DIR = "objects"
WRITE_LEDGER_DB = "write_ledger.sqlite"
#: Where a closing delivers the export of a customer, below the data directory.
CUSTOMER_EXPORT_DIR = "customer_exports"
#: PostgreSQL schema of the job records, unless ``INTERGRAX_POSTGRESQL_SCHEMA`` names another.
POSTGRESQL_SCHEMA = "scenario_studio"


@dataclass(frozen=True)
class HostResources:
    resources: StudioResources
    #: One line per capability this host cannot serve, with the reason.
    unbound: tuple[str, ...]
    close: Callable[[], None]


def collaborative_work_db(data_dir: str) -> Path:
    return Path(data_dir).resolve() / COLLABORATIVE_WORK_DB


def build_host_resources(
    settings: ScenarioStudioApplicationSettings,
    environment: ApplicationEnvironmentProfile,
    *,
    object_storage: ConditionalObjectStorage | None = None,
) -> HostResources:
    """``object_storage`` overrides the profile's provider (composition seam)."""
    if settings.data_dir is None:
        return HostResources(
            StudioResources(),
            ("every stored operation: SCENARIO_STUDIO_DATA_DIR is not set",),
            lambda: None,
        )
    data = Path(settings.data_dir).resolve()
    data.mkdir(parents=True, exist_ok=True)
    profile = _with_object_storage(environment.integration_profile, data)
    unbound = ["business measurements: no source"]
    if settings.measurement_repo_root is None:
        unbound.append("sandbox runs: SCENARIO_STUDIO_MEASUREMENT_REPO_ROOT is not set")
    runtime_events = SQLiteRuntimeEventStore(db_path=data / "runtime_events.sqlite")
    repositories = open_sqlite_collaborative_work_repositories(str(collaborative_work_db(str(data))))
    content = object_storage or _conditional_object_storage(profile)
    work = None
    if content is None:
        unbound.append(
            "scenario records and every operation on them: the object storage of the integration profile "
            "does not implement ConditionalObjectStorage"
        )
    else:
        work = _collaborative_work(repositories, ObjectStorageArtifactContentStore(content))
    jobs = None
    if profile.document_store is None:
        documents = _postgresql_document_store()
    else:
        documents = _conditional_document_store(profile)
    if documents is None:
        unbound.append(
            "engineering jobs: no durable ConditionalDocumentStore; the integration profile names none and "
            f"neither {ENV_POSTGRESQL_DSN} nor {ENV_POSTGRESQL_HOST} is set"
        )
    else:
        jobs = JobResources(
            documents=documents,
            checkpoints=SQLiteTaskCheckpointStore(db_path=data / "checkpoints.sqlite"),
            assignments=repositories.shared_work.assignment,
            execution_links=repositories.shared_work.execution_link,
            retry_policy=RetryPolicy(
                max_retries=0,
                initial_backoff_seconds=0.0,
                backoff_multiplier=1.0,
                max_backoff_seconds=None,
                jitter=False,
                retry_on_lock_conflict=False,
                retry_on_handler_exception=False,
            ),
        )
    # The catalog sources read the process registries, which stay empty until the shipped bundles
    # are registered; an empty catalog resolves no requirement, so no blueprint can be composed.
    register_default_tools()
    register_default_skills()
    resources = StudioResources(
        collaborative_work=work,
        memberships=repositories.core.membership,
        # The SQLite session storage is bound to its creating thread, so each operation opens its own.
        session_manager=lambda: SessionManager(SQLiteSessionStorage(str(data / "sessions.sqlite"))),
        jobs=jobs,
        run_events=RuntimeEventPersistenceEvidenceAdapter(runtime_events),
        sandbox=_sandbox_resources(runtime_events, data, profile),
        capability_catalog=FederatedCapabilityCatalog((ToolBundleCatalogSource(), SkillBundleCatalogSource())),
        decisions=_approval_decisions(data),
        scenario_list=_scenario_list(),
        content_eraser=None if content is None else ObjectStorageContentEraser(content),
        customer_access=CustomerAccess(
            memberships=repositories.core.membership,
            authority=repositories.core.principal_authority,
            profiles=repositories.core.operation_profile,
            policies=repositories.core.policy,
        ),
        # Durable: a write with an unknown outcome must still be known after a restart.
        write_ledger=SQLiteIdempotencyStore(str(data / WRITE_LEDGER_DB)),
        runtime_root=data / RUNTIME_DIR,
        export_root=data / CUSTOMER_EXPORT_DIR,
    )
    return HostResources(resources, tuple(unbound), repositories.close)


def _sandbox_resources(events: SQLiteRuntimeEventStore, data: Path, profile: IntegrationProfile) -> SandboxResources:
    """Scaffold packages run in a child process, every other one in an attested platform sandbox.

    Composed only with a measurement source.
    """
    evidence = SandboxEvidence(events=events, replay_db=data / "replay.sqlite")
    host = profile_sandbox_host(profile)
    return SandboxResources(
        runtimes=lambda tenant_id, delivered: select_sandbox_runtime(tenant_id, delivered, evidence, host),
        requests=_HostRequests(),
        replay=evidence.replay,
        metrics=ExecutionMetricsEngine(),
    )


class _HostRequests:
    """One platform request per case of the plan's tenant; the runner has checked the scope."""

    def build(self, plan: ScenarioTestPlan, case: TestCase, case_input: CaseInput | None = None) -> RuntimeRequest:
        requests = TenantRuntimeRequests(
            tenant_id=plan.tenant_id, agent_id=RUN_RECORDER_PRINCIPAL_ID, user_id=RUN_RECORDER_PRINCIPAL_ID
        )
        return requests.build(plan, case, case_input)


def _approval_decisions(data: Path) -> PlatformApprovalDecisions:
    """The platform human record and durable finalization, both in the data directory."""
    finalizations = require_strict_decision_finalization_persistence(
        production_mode=True,
        explicit=SQLiteDecisionFinalizationPersistence(
            db_path=resolve_decision_finalization_db_path(data / "checkpoints.sqlite"),
            payload_codecs=approval_payload_codecs(),
        ),
    )
    assert finalizations is not None, "an explicit durable store is returned unchanged"
    return PlatformApprovalDecisions(
        human_records=SQLiteHumanDecisionStore(db_path=data / HUMAN_DECISIONS_DB),
        finalizations=finalizations,
    )


def _collaborative_work(
    repositories: CollaborativeWorkRepositoriesWithArtifacts,
    content: ObjectStorageArtifactContentStore,
) -> CollaborativeWorkResources:
    core = repositories.core
    gate = CollaborativeWorkEnforcementGate(
        profile_repository=core.operation_profile,
        authority_resolver=CollaborativeWorkAuthorityResolver(
            membership_repository=core.membership,
            delegation_repository=core.delegation,
            principal_authority_repository=core.principal_authority,
        ),
        policy_evaluator=CollaborativePolicyEvaluator(core.policy),
        # A bundle without rules allows nothing: no runtime policy is authored for this host.
        runtime_policy_evaluator=RuntimePolicyBundleEvaluator(
            ImmutableRuntimePolicyBundle(
                bundle_id="scenario_studio.lab.no_rules",
                version="1",
                issued_at=datetime(2026, 1, 1, tzinfo=UTC),
            )
        ),
    )
    return CollaborativeWorkResources(
        work_items=repositories.shared_work.work_item,
        artifacts=repositories.artifacts.artifact,
        versions=repositories.artifacts.version,
        publication=repositories.artifacts.publication,
        content=content,
        decision_bindings=repositories.shared_work.decision_binding,
        enforcement_gate=gate,
        memberships=core.membership,
    )


def _without_path_limit(path: Path) -> str:
    """``path`` for the object storage; on Windows in the extended form, free of the 260 character limit.

    An object key takes about 200 characters, so below a usual data directory no record could be
    written. The extended form names the same files, so stored data stays readable.
    """
    text = str(path)
    if os.name != "nt" or text.startswith("\\\\?\\"):
        return text
    if text.startswith("\\\\"):
        return "\\\\?\\UNC\\" + text[2:]
    return "\\\\?\\" + text


def long_path(path: Path) -> Path:
    """``path`` resolved and usable beyond the 260 character limit of Windows."""
    return Path(_without_path_limit(path.resolve()))


def _with_object_storage(profile: IntegrationProfile | None, data: Path) -> IntegrationProfile:
    """``profile`` unchanged when it names object storage, else with the filesystem provider."""
    base = profile or IntegrationProfile()
    if base.object_storage is not None:
        return base
    options = {"root_dir": _without_path_limit(data / OBJECT_STORAGE_DIR), "prefix": ""}
    return base.model_copy(
        update={
            "object_storage": IntegrationBinding.from_manifest(FILESYSTEM_OBJECT_STORAGE),
            "options": {**base.options, FILESYSTEM_OBJECT_STORAGE.slug: options},
        }
    )


def _conditional_object_storage(profile: IntegrationProfile) -> ConditionalObjectStorage | None:
    if profile.object_storage is None:
        return None
    provider = resolve(IntegrationCategory.OBJECT_STORAGE, profile=profile)
    return provider if isinstance(provider, ConditionalObjectStorage) else None


def _postgresql_document_store() -> ConditionalDocumentStore | None:
    """``None`` without a named server: the platform default address is never assumed.

    A configured server that cannot be used stops the start. The driver's message and the
    validation error can quote the connection string, so neither is passed on.
    """
    if not any(os.environ.get(name, "").strip() for name in (ENV_POSTGRESQL_DSN, ENV_POSTGRESQL_HOST)):
        return None
    try:
        schema = PostgreSQLIntegrationConfig.from_env().tenant_schema or POSTGRESQL_SCHEMA
        return create_postgresql_document_store(tenant_schema=schema)
    except Exception as error:
        raise RuntimeError(
            f"the configured PostgreSQL document store cannot be used ({type(error).__name__})"
        ) from None


def _conditional_document_store(profile: IntegrationProfile) -> ConditionalDocumentStore | None:
    if profile.document_store is None:
        return None
    provider = resolve(IntegrationCategory.DOCUMENT_STORE, profile=profile)
    return provider if isinstance(provider, ConditionalDocumentStore) else None


def _scenario_list() -> ScenarioList | None:
    """The committed list of the checkout this host runs from; ``None`` where the code has no checkout."""
    listed = Path(__file__).resolve().parents[3] / LIST_FILE
    return load_list(listed) if listed.is_file() else None
