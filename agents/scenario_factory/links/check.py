# © Artur Czarnecki. All rights reserved.

"""Whether offers and uses hold against the specification and the customer's other scenarios."""

from __future__ import annotations

from collections.abc import Sequence

from ..contracts import BusinessScenarioSpecification
from ..persistence import SfxArtifactStore, SfxScope
from .contracts import OfferedPort, ScenarioLink
from .errors import LinkRefused
from .graph import Edges, closes_circle
from .sources import current_declaration, declarations_of, edges_of, offered_by


def check_links(
    records: SfxArtifactStore,
    scope: SfxScope,
    specification: BusinessScenarioSpecification,
    offers: Sequence[OfferedPort],
    uses: Sequence[ScenarioLink],
    *,
    others: tuple[str, ...],
    confirmed: Edges | None = None,
) -> None:
    """``others`` are the live scenarios of the same customer, without this one.

    ``confirmed`` are the edges of the link graph, which may be ahead of the stored declarations.
    """
    outputs = {item.output_id for item in specification.outputs}
    inputs = {item.input_id for item in specification.inputs}
    for port in offers:
        if port.kind == "RESULT" and port.output_id not in outputs:
            raise LinkRefused(
                "sfx.links.unknown_output",
                f"offers/{port.output_id}: the specification has no such output; add it or offer another",
            )
    for link in uses:
        place = f"uses/{link.source_scenario_id}/{link.output_id}"
        if link.input_id is not None and link.input_id not in inputs:
            raise LinkRefused("sfx.links.unknown_input", f"{place}: the specification has no input {link.input_id}")
        if link.source_scenario_id not in others:
            raise LinkRefused(
                "sfx.links.unknown_source",
                f"{place}: this customer has no such live scenario; take a proposal of the register",
            )
        declared = current_declaration(records, scope, link.source_scenario_id)
        port = offered_by(records, scope, link.source_scenario_id, declared).get(link.output_id)
        if port is None:
            raise LinkRefused("sfx.links.output_not_offered", f"{place}: the scenario does not offer this output")
        if (port.kind, port.meaning) != (link.kind, link.meaning):
            raise LinkRefused(
                "sfx.links.meaning_differs",
                f"{place}: the output is a {port.kind} meaning '{port.meaning}'; declare the link with that",
            )
    edges = dict(edges_of(declarations_of(records, scope, others)))
    for node, targets in (confirmed or {}).items():
        if node in others:
            edges[node] = edges.get(node, frozenset()) | targets
    sources = {link.source_scenario_id for link in uses}
    if closes_circle(edges, specification.scenario_id, sources):
        raise LinkRefused(
            "sfx.links.circle", "uses: these links close a circle of scenarios; remove one link of the circle"
        )
