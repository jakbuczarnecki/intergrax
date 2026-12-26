# © Artur Czarnecki. All rights reserved.

"""Test composition of one LAB W2 chain: durable experience service, journal and composed controller."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from intergrax.memory.contracts.trusted_experience import ExperiencePermission
from intergrax.memory.stores.sqlite_trusted_experience_store import SQLiteTrustedExperienceService
from intergrax.runtime.adaptive.agent_design_search.archive import InMemoryAgentDesignArchive
from intergrax.runtime.adaptive.agent_design_search.contracts import W2AgentDesignObjective
from intergrax.runtime.adaptive.agent_design_search.experiment_bridge import AdasExperimentBridge
from intergrax.runtime.adaptive.agent_design_search.lab_experience_composition import (
    LabExperienceComposition,
    build_lab_experience_service,
    compose_lab_experience,
    compose_lab_w2_search_controller,
)
from intergrax.runtime.adaptive.agent_design_search.sqlite_aggregate_accounting import (
    SQLiteAdasAggregateAccounting,
)
from intergrax.runtime.adaptive.agent_design_search.sqlite_experience_usage_journal import (
    SQLiteExperienceUsageJournal,
)
from intergrax.runtime.adaptive.agent_design_search.static_gate import AgentStaticGate
from intergrax.runtime.adaptive.agent_design_search.w2_search import W2DesignSearchController
from intergrax.runtime.adaptive.agent_design_search.w2_settings import W2SearchSettings
from intergrax.runtime.adaptive.agent_design_search.w2_store import InMemoryW2Store, W2SearchResult
from intergrax.runtime.adaptive.profile_version_store import InMemoryProfileVersionStore

from .cost_bound import fixture_cost_bound
from .lab_eval import LAB_DATASET_DIGEST, LAB_TASK_INPUT, lab_admission, lab_evaluator
from .test_experience import _IDENTITY as IDENTITY
from .test_experience_port_integration import _CONSENT, _SCOPE, _lab, _registry
from .test_search_controller import AdasLabBudgetLedger
from .test_static_gate import w2_objective
from .test_w2_search import _Port
from .w2_settings_fixture import lab_w2_settings

__all__ = ["FEEDBACK_CALLER", "IDENTITY", "W2Run", "W2World", "compose", "run_w2", "run_w2_async"]

FEEDBACK_CALLER = "experience-feedback"


@dataclass
class W2World:
    archive: InMemoryAgentDesignArchive
    port: SQLiteTrustedExperienceService
    journal: SQLiteExperienceUsageJournal
    experience: LabExperienceComposition


@dataclass
class W2Run:
    controller: W2DesignSearchController
    objective: W2AgentDesignObjective
    settings: W2SearchSettings
    store: InMemoryW2Store
    result: W2SearchResult


def compose(tmp_path: Path, *, publish: bool = False, world: W2World | None = None) -> W2World:
    """A new composition; with ``world`` it shares that world's archive, service and journal."""
    if world is None:
        archive = InMemoryAgentDesignArchive()
        port = build_lab_experience_service(str(tmp_path / "experience.db"), archive=archive, environment=_lab)
        port.grant_publisher(_SCOPE, str(IDENTITY.user_id))
        # The composition grants nothing: search reads, feedback reads and administers.
        port.grant(_SCOPE, str(IDENTITY.user_id), ExperiencePermission.READ)
        port.grant(_SCOPE, FEEDBACK_CALLER, ExperiencePermission.READ)
        port.grant(_SCOPE, FEEDBACK_CALLER, ExperiencePermission.ADMINISTER)
        journal = SQLiteExperienceUsageJournal(tmp_path / "usage.db")
    else:
        archive, port, journal = world.archive, world.port, world.journal
    experience = compose_lab_experience(
        port=port,
        archive=archive,
        identity=IDENTITY,
        feedback_caller_id=FEEDBACK_CALLER,
        journal=journal,
        publication_consent=_CONSENT if publish else None,
        consent_registry=_registry() if publish else None,
    )
    return W2World(archive, port, journal, experience)


async def run_w2_async(
    tmp_path: Path,
    world: W2World,
    *,
    retrieval: bool = False,
    port: Any = None,
    store: InMemoryW2Store | None = None,
    name: str = "w2",
    export: dict[str, Any] | None = None,
) -> W2Run:
    """One search of the composed W2 controller; ``name`` separates the stores of several searches.

    ``export`` holds the composition arguments of the evidence export; without it none are passed.
    """
    directory = tmp_path / name
    directory.mkdir()
    profiles = InMemoryProfileVersionStore()
    base = w2_objective(profiles).model_dump()
    base["dataset_content_digest"] = LAB_DATASET_DIGEST
    objective = W2AgentDesignObjective.model_validate(base)
    settings = lab_w2_settings(directory, retrieval=retrieval)
    store = store or InMemoryW2Store()
    controller = compose_lab_w2_search_controller(
        settings=settings,
        experience=world.experience,
        archive=world.archive,
        store=store,
        static_gate=AgentStaticGate(profiles),
        evaluator=lab_evaluator(),
        ledger=AdasLabBudgetLedger(),
        accounting=SQLiteAdasAggregateAccounting(directory / "accounting.db"),
        cost_bound=fixture_cost_bound(),
        task_input=LAB_TASK_INPUT,
        admission_context=lab_admission(),
        # The composite regresses by default: a single change wins, and only a single change is experience.
        experiment_bridge=AdasExperimentBridge(port or _Port(regress_composite=True)),
        **(export or {}),
    )
    return W2Run(controller, objective, settings, store, await controller.run(objective))


def run_w2(tmp_path: Path, world: W2World, **options: Any) -> W2Run:
    return asyncio.run(run_w2_async(tmp_path, world, **options))
