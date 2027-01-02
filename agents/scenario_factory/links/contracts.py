# © Artur Czarnecki. All rights reserved.

"""``ScenarioLinkDeclaration`` (CON-P-22): what one scenario uses from and offers to the others.

A link carries a result or an event and its meaning, never an approval, a right or a credential:
these records have no field for one and refuse unknown fields.
"""

from __future__ import annotations

from typing import Annotated, ClassVar, Literal, Self

from pydantic import model_validator

from ..contracts.base import (
    ArrayOf,
    ArtifactVersionRef,
    Identifier,
    SfxArtifactRecord,
    SfxContractModel,
    bounded,
    sorted_set,
)

PortKind = Literal["RESULT", "EVENT"]
Meaning = Annotated[str, bounded(1000)]


class OfferedPort(SfxContractModel):
    """A declared output: a result of the specification or an event other scenarios may use."""

    output_id: Identifier
    kind: PortKind
    meaning: Meaning


class ScenarioLink(SfxContractModel):
    """One use of a declared output of another scenario, with the meaning relied on."""

    source_scenario_id: Identifier
    output_id: Identifier
    kind: PortKind
    meaning: Meaning
    #: The specification input a result feeds; an event feeds none.
    input_id: Identifier | None

    @model_validator(mode="after")
    def _a_result_feeds_an_input(self) -> Self:
        if (self.kind == "RESULT") != (self.input_id is not None):
            raise ValueError("a result names the input it feeds; an event names none")
        return self


class UsedOutput(SfxContractModel):
    """One output as its users confirmed it, and every scenario a change of it would affect."""

    output_id: Identifier
    kind: PortKind
    meaning: Meaning
    affected: Annotated[ArrayOf[Identifier], sorted_set()]


class LinkEdge(SfxContractModel):
    scenario_id: Identifier
    sources: Annotated[ArrayOf[Identifier], sorted_set()]


class LinkGraph(SfxArtifactRecord):
    """The confirmed links of one customer; every confirmation publishes the next version."""

    SCHEMA_ID: ClassVar[str] = "sfx.link_graph.v1"

    schema_version: Literal["sfx.link_graph.v1"]
    edges: Annotated[ArrayOf[LinkEdge], sorted_set("scenario_id")]


class ScenarioLinkDeclaration(SfxArtifactRecord):
    """CON-P-22. Confirmed by a person for one specification version."""

    SCHEMA_ID: ClassVar[str] = "sfx.scenario_link_declaration.v1"

    schema_version: Literal["sfx.scenario_link_declaration.v1"]
    specification_ref: ArtifactVersionRef
    offers: Annotated[ArrayOf[OfferedPort], sorted_set("output_id")]
    uses: Annotated[ArrayOf[ScenarioLink], sorted_set("source_scenario_id", "output_id")]
    #: The explicit statement that the scenario uses nothing of another one.
    states_no_links: bool

    @model_validator(mode="after")
    def _confirmed_and_complete(self) -> Self:
        if self.created_by.actor_kind != "HUMAN":
            raise ValueError("a person confirms the links")
        if self.states_no_links == bool(self.uses):
            raise ValueError("declare the links used, or state that there are none; not both")
        if any(link.source_scenario_id == self.scenario_id for link in self.uses):
            raise ValueError("a scenario does not link to itself")
        return self
