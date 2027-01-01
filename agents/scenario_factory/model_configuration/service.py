# © Artur Czarnecki. All rights reserved.

"""Changes of a workspace's model choices, their test, and the adapter a run really uses."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from intergrax.llm_adapters.contracts.llm_adapter import LLMAdapter

from ..contracts import DataClassification, PrincipalRef
from ..persistence import SfxScope
from .contracts import (
    MAX_CONNECTIONS,
    ChangeKind,
    ModelChoice,
    ModelConfigurationRecord,
    ModelConnection,
    Purpose,
    PurposeAssignment,
)
from .errors import ModelConfigurationError
from .platform import (
    ADVICE,
    AdapterFactory,
    ConnectionTest,
    KeySources,
    build_chain,
    platform_adapter,
    test_connection,
)
from .rules import check_connection, require_data_class, require_storable_classes
from .store import ModelConfigurationStore


@dataclass(frozen=True)
class Change:
    """Who changes which version, and when."""

    scope: SfxScope
    actor: PrincipalRef
    at: datetime
    expected_version: int


@dataclass(frozen=True)
class ResolvedModel:
    adapter: LLMAdapter
    configuration_version: int
    max_output_tokens: int


class ModelConfigurationService:
    def __init__(
        self, store: ModelConfigurationStore, keys: KeySources, factory: AdapterFactory = platform_adapter
    ) -> None:
        self.store = store
        self._keys = keys
        self._factory = factory

    def set_connection(self, change: Change, connection: ModelConnection) -> ModelConfigurationRecord:
        check_connection(connection, self._keys.environment)
        require_storable_classes(connection, self._keys.environment)
        connections, assignments = self._parts(change.scope)
        kept = tuple(item for item in connections if item.connection_id != connection.connection_id)
        if len(kept) >= MAX_CONNECTIONS:
            raise ModelConfigurationError("sfx.model.too_many_connections", "remove a provider that is not used")
        return self._append(change, (*kept, connection), assignments, "CONNECTION_SET", connection.connection_id)

    def remove_connection(self, change: Change, connection_id: str) -> ModelConfigurationRecord:
        connections, assignments = self._parts(change.scope)
        self._known(connections, connection_id)
        if any(choice.connection_id == connection_id for item in assignments for choice in item.choices):
            raise ModelConfigurationError(
                "sfx.model.connection_in_use", "a purpose uses this provider; assign another model first"
            )
        kept = tuple(item for item in connections if item.connection_id != connection_id)
        return self._append(change, kept, assignments, "CONNECTION_REMOVED", connection_id)

    def assign(self, change: Change, purpose: Purpose, choices: tuple[ModelChoice, ...]) -> ModelConfigurationRecord:
        """Every model of the order answers a test before it is stored."""
        connections, assignments = self._parts(change.scope)
        if len(set((item.connection_id, item.model) for item in choices)) != len(choices):
            raise ModelConfigurationError("sfx.model.choice_repeated", "name each model of the order once")
        for choice in choices:
            connection = self._known(connections, choice.connection_id)
            result = test_connection(connection, choice.model, self._keys, self._factory)
            if result.cause is not None:
                raise ModelConfigurationError(
                    "sfx.model.test_failed",
                    f"{connection.provider} model {choice.model} was not assigned: {result.cause}; "
                    f"{ADVICE[result.cause]}",
                )
        kept = tuple(item for item in assignments if item.purpose != purpose)
        assigned = (*kept, PurposeAssignment(purpose=purpose, choices=choices))
        return self._append(change, connections, assigned, "PURPOSE_ASSIGNED", purpose)

    def unassign(self, change: Change, purpose: Purpose) -> ModelConfigurationRecord:
        connections, assignments = self._parts(change.scope)
        kept = tuple(item for item in assignments if item.purpose != purpose)
        if len(kept) == len(assignments):
            raise ModelConfigurationError("sfx.model.purpose_not_assigned", "no model is assigned to this purpose")
        return self._append(change, connections, kept, "PURPOSE_UNASSIGNED", purpose)

    def test(self, scope: SfxScope, connection_id: str, model: str) -> ConnectionTest:
        connections, _ = self._parts(scope)
        return test_connection(self._known(connections, connection_id), model, self._keys, self._factory)

    def resolve(self, scope: SfxScope, purpose: Purpose, data_class: DataClassification) -> ResolvedModel | None:
        """The assigned model for text of this class; ``None`` when the purpose has no assignment.

        Every model of the order must be allowed the class before any of them is built or asked.
        """
        record = self.store.current(scope)
        assignment = None if record is None else record.assignment(purpose)
        if record is None or assignment is None:
            return None
        chain = [(self._known(record.connections, item.connection_id), item.model) for item in assignment.choices]
        for connection, model in chain:
            require_data_class(connection, model, data_class, self._keys.environment)
        return ResolvedModel(
            build_chain(chain, self._keys, self._factory), record.version, chain[0][0].max_output_tokens
        )

    def _parts(self, scope: SfxScope) -> tuple[tuple[ModelConnection, ...], tuple[PurposeAssignment, ...]]:
        record = self.store.current(scope)
        return ((), ()) if record is None else (record.connections, record.assignments)

    def _known(self, connections: tuple[ModelConnection, ...], connection_id: str) -> ModelConnection:
        found = next((item for item in connections if item.connection_id == connection_id), None)
        if found is None:
            raise ModelConfigurationError("sfx.model.connection_unknown", "no provider of this name is configured")
        return found

    def _append(
        self,
        change: Change,
        connections: tuple[ModelConnection, ...],
        assignments: tuple[PurposeAssignment, ...],
        kind: ChangeKind,
        target: str,
    ) -> ModelConfigurationRecord:
        return self.store.append(
            change.scope,
            expected_version=change.expected_version,
            connections=connections,
            assignments=assignments,
            change=kind,
            target=target,
            actor=change.actor,
            at=change.at,
        )
