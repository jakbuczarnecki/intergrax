# © Artur Czarnecki. All rights reserved.

"""Which model a discovery turn asks: the workspace's assignment, else the model the host was started with."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from intergrax.llm_adapters.contracts.llm_adapter import LLMAdapter

from ..contracts import DataClassification
from ..contracts.intent import ModelFailure
from ..model_configuration.platform import KeySources, failure_of
from ..model_configuration.service import ModelConfigurationService
from ..model_configuration.store import ModelConfigurationStore
from ..persistence import SfxScope
from .ports import SfxPorts, bound


@dataclass(frozen=True)
class TurnModel:
    adapter: LLMAdapter
    #: ``None``: the host's own setting, not a recorded configuration.
    configuration_version: int | None = None
    max_output_tokens: int | None = None
    classify: Callable[[Exception], ModelFailure] | None = None


def model_service(ports: SfxPorts) -> ModelConfigurationService:
    return ModelConfigurationService(
        ModelConfigurationStore(bound(ports.records, "records")),
        KeySources(ports.model_environment, ports.secrets_store),
        ports.model_factory,
    )


def turn_model(ports: SfxPorts, scope: SfxScope, data_class: DataClassification) -> TurnModel | None:
    if ports.records is not None:
        resolved = model_service(ports).resolve(scope, "DISCOVERY", data_class)
        if resolved is not None:
            return TurnModel(resolved.adapter, resolved.configuration_version, resolved.max_output_tokens, failure_of)
    return None if ports.discovery_model is None else TurnModel(ports.discovery_model)


def assigned_model(ports: SfxPorts, scope: SfxScope) -> tuple[str, str, int] | None:
    """``(provider, model, version)`` of the first model assigned to discovery; nothing is built."""
    if ports.records is None:
        return None
    record = ModelConfigurationStore(ports.records).current(scope)
    assignment = None if record is None else record.assignment("DISCOVERY")
    if record is None or assignment is None:
        return None
    first = assignment.choices[0]
    connection = record.connection(first.connection_id)
    return None if connection is None else (connection.provider, first.model, record.version)
