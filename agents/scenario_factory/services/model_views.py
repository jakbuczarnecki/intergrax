# © Artur Czarnecki. All rights reserved.

"""What a person sees of the model configuration: stored choices, effective models and their history."""

from __future__ import annotations

from typing import Literal, get_args

from intergrax.llm_adapters.contracts.llm_provider import llm_provider_slug
from intergrax.llm_adapters.registry.model_catalog import get_model_catalog
from intergrax.llm_adapters.registry.secrets import api_key_env_for_provider

from ..contracts import DataClassification, PrincipalRef, SfxContractModel
from ..contracts.base import ArrayOf, Identifier, NonNegativeInt, PositiveInt, Timestamp
from ..model_configuration.contracts import (
    ChangeKind,
    ModelConfigurationRecord,
    ModelConnection,
    Purpose,
    PurposeAssignment,
)
from ..model_configuration.rules import LOCAL_PROVIDERS, catalog_providers, is_local
from .ports import SfxPorts

EffectiveSource = Literal["CONFIGURATION", "HOST_ENVIRONMENT", "NONE"]
MAX_KNOWN_MODELS = 30


class ModelProviderView(SfxContractModel):
    """One provider of the platform catalog."""

    provider: str
    #: The operator runs it; it takes a server address and may keep data on this machine.
    local: bool
    #: The variable read when no key reference is given; ``None``: the platform names none.
    default_key_reference: str | None
    known_models: ArrayOf[str]


class EffectiveModelView(SfxContractModel):
    #: ``None``: the model comes from the host settings, not from a configured provider.
    connection_id: str | None
    provider: str
    model: str
    #: ``None``: not known for a model of the host settings.
    local: bool | None
    key_reference: str | None
    data_classes: ArrayOf[DataClassification]


class EffectivePurposeView(SfxContractModel):
    purpose: Purpose
    source: EffectiveSource
    #: In the order of replacement; empty when no model is asked.
    models: ArrayOf[EffectiveModelView]


class ModelChangeView(SfxContractModel):
    version: PositiveInt
    changed_at: Timestamp
    changed_by: PrincipalRef
    change: ChangeKind
    changed_target: str


class ModelConfigurationView(SfxContractModel):
    workspace_id: Identifier
    #: ``0``: nothing has been configured; a change names the version it was made against.
    version: NonNegativeInt
    connections: ArrayOf[ModelConnection]
    assignments: ArrayOf[PurposeAssignment]
    effective: ArrayOf[EffectivePurposeView]
    #: Newest first.
    history: ArrayOf[ModelChangeView]
    providers: ArrayOf[ModelProviderView]
    purposes: ArrayOf[Purpose]
    data_classes: ArrayOf[DataClassification]
    #: The caller holds the workspace role that may change and test.
    can_change: bool
    #: Money is not measured by the platform for this use; no cost limit exists.
    cost: Literal["NOT_MEASURED"] = "NOT_MEASURED"


def provider_views() -> tuple[ModelProviderView, ...]:
    catalog = get_model_catalog().models
    return tuple(
        ModelProviderView(
            provider=provider,
            local=provider in LOCAL_PROVIDERS,
            default_key_reference=api_key_env_for_provider(provider),
            known_models=tuple(sorted(item.model_id for item in catalog if provider in item.provider_hints))[
                :MAX_KNOWN_MODELS
            ],
        )
        for provider in sorted(catalog_providers())
    )


def effective_view(ports: SfxPorts, record: ModelConfigurationRecord | None, purpose: Purpose) -> EffectivePurposeView:
    assignment = None if record is None else record.assignment(purpose)
    if record is not None and assignment is not None:
        models: list[EffectiveModelView] = []
        for choice in assignment.choices:
            connection = record.connection(choice.connection_id)
            if connection is not None:
                models.append(
                    EffectiveModelView(
                        connection_id=connection.connection_id,
                        provider=connection.provider,
                        model=choice.model,
                        local=is_local(connection, choice.model, ports.model_environment),
                        key_reference=connection.key_reference or api_key_env_for_provider(connection.provider),
                        data_classes=connection.data_classes,
                    )
                )
        return EffectivePurposeView(purpose=purpose, source="CONFIGURATION", models=tuple(models))
    host = ports.discovery_model
    if host is None:
        return EffectivePurposeView(purpose=purpose, source="NONE", models=())
    model = EffectiveModelView(
        connection_id=None,
        provider=llm_provider_slug(host.provider),
        model=host.model,
        local=None,
        key_reference=None,
        data_classes=(),
    )
    return EffectivePurposeView(purpose=purpose, source="HOST_ENVIRONMENT", models=(model,))


def history_views(history: tuple[ModelConfigurationRecord, ...]) -> tuple[ModelChangeView, ...]:
    return tuple(
        ModelChangeView(
            version=item.version,
            changed_at=item.created_at,
            changed_by=item.created_by,
            change=item.change,
            changed_target=item.changed_target,
        )
        for item in reversed(history)
    )


def all_data_classes() -> tuple[DataClassification, ...]:
    return get_args(DataClassification)


def all_purposes() -> tuple[Purpose, ...]:
    return get_args(Purpose)
