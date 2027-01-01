# © Artur Czarnecki. All rights reserved.

"""Map chain step inputs from user query and prior step outputs (TOOL-ENG-20)."""

from __future__ import annotations

from collections.abc import Sequence

from pydantic import BaseModel

from intergrax.runtime.nexus.tools.tool_chain_spec import (
    USER_QUERY_SOURCE,
    ChainInputSource,
    ChainStep,
    FieldRef,
    ToolChainSpec,
)
from intergrax.tools.core.contracts import ToolContract
from intergrax.tools.registry.read import ToolRegistryRead


def resolve_mapping_value(
    source: ChainInputSource,
    *,
    user_query: str,
    prior_outputs: Sequence[BaseModel],
) -> object:
    if isinstance(source, FieldRef):
        if source.step >= len(prior_outputs):
            raise ValueError(f"FieldRef step {source.step} out of range (have {len(prior_outputs)} outputs)")
        payload = prior_outputs[source.step].model_dump()
        if source.field not in payload:
            raise KeyError(f"Field '{source.field}' missing from step {source.step} output")
        return payload[source.field]
    if source == USER_QUERY_SOURCE:
        return user_query
    return source


def build_chain_step_input(
    step: ChainStep,
    *,
    contract: ToolContract,
    user_query: str,
    prior_outputs: Sequence[BaseModel],
) -> BaseModel:
    if not step.input_mappings:
        from intergrax.runtime.nexus.tools.tool_input_defaults import default_tool_input

        default = default_tool_input(contract, user_query)
        if default is None:
            raise ValueError(f"Chain step {step.tool_id} has no input_mappings and no default input")
        return default

    kwargs: dict[str, object] = {}
    for field_name, source in step.input_mappings.items():
        kwargs[field_name] = resolve_mapping_value(
            source,
            user_query=user_query,
            prior_outputs=prior_outputs,
        )
    return contract.input_schema.model_validate(kwargs)


def step_dependencies(step: ChainStep) -> tuple[int, ...]:
    """Indexes of the earlier steps whose validated output this step consumes."""
    return tuple(sorted({s.step for s in step.input_mappings.values() if isinstance(s, FieldRef)}))


def validate_chain(chain: ToolChainSpec, *, registry: ToolRegistryRead, user_query: str) -> None:
    """
    Refuse a chain that cannot be wired, before any of its steps runs.

    Checks tool existence, target and source field names, required inputs, and fully
    validates the input of every step that depends on no other step. Values taken from a
    predecessor are validated against the target schema when that step is built.
    """
    contracts: list[ToolContract] = []
    for index, step in enumerate(chain.steps):
        try:
            contract = registry.get(step.tool_id).contract
        except KeyError as exc:
            raise ValueError(f"Chain step {index} names an unknown tool: {step.tool_id}") from exc
        contracts.append(contract)
        _validate_step_wiring(index, step, contract=contract, predecessors=contracts)
        if not step_dependencies(step):
            build_chain_step_input(step, contract=contract, user_query=user_query, prior_outputs=())


def _validate_step_wiring(
    index: int,
    step: ChainStep,
    *,
    contract: ToolContract,
    predecessors: Sequence[ToolContract],
) -> None:
    if not step.input_mappings:
        return
    fields = contract.input_schema.model_fields
    unknown = sorted(set(step.input_mappings) - set(fields))
    if unknown:
        raise ValueError(f"Chain step {index} maps unknown input fields: {', '.join(unknown)}")
    missing = sorted(n for n, f in fields.items() if f.is_required() and n not in step.input_mappings)
    if missing:
        raise ValueError(f"Chain step {index} is missing required inputs: {', '.join(missing)}")
    for source in step.input_mappings.values():
        if not isinstance(source, FieldRef):
            continue
        output_schema = predecessors[source.step].output_schema
        if output_schema.model_config.get("extra") == "allow":
            continue
        if source.field not in output_schema.model_fields and source.field not in output_schema.model_computed_fields:
            raise ValueError(
                f"Chain step {index} reads field '{source.field}' that step {source.step} does not declare"
            )
