# © Artur Czarnecki. All rights reserved.

"""The link graph of one customer, published by compare-and-set (SFP-S16-02).

A confirmation reads a version, checks against it and publishes the next one before it stores its
declaration. Of two confirmations that run at once the second either reads the first one's links or
loses the publication, so they cannot close a circle together.
"""

from __future__ import annotations

from datetime import datetime

from ..contracts import PrincipalRef
from ..persistence import SfxArtifactStore, SfxConflict, SfxScope, sfx_artifact_id
from ..persistence.scope import LINK_GRAPH_KIND, LINK_GRAPH_WORK_ITEM
from .contracts import LinkEdge, LinkGraph
from .errors import LinkRefused
from .graph import Edges

_ARTIFACT = sfx_artifact_id(LINK_GRAPH_WORK_ITEM, LINK_GRAPH_KIND)


def read_graph(records: SfxArtifactStore, scope: SfxScope) -> tuple[int, Edges]:
    """The version read and its edges; version 0 when no confirmation was published yet."""
    version = records.current_version_number(scope, _ARTIFACT)
    if version == 0:
        return 0, {}
    graph = records.get(scope, _ARTIFACT, version, LinkGraph)
    if graph is None:
        raise LinkRefused("sfx.links.source_unreadable", "the link graph cannot be read; restore it first")
    return version, {edge.scenario_id: frozenset(edge.sources) for edge in graph.edges}


def publish_graph(
    records: SfxArtifactStore,
    scope: SfxScope,
    edges: Edges,
    *,
    read_version: int,
    author: PrincipalRef,
    at: datetime,
) -> None:
    graph = LinkGraph.sealed(
        tenant_id=scope.tenant_id,
        workspace_id=scope.workspace_id,
        work_item_id=LINK_GRAPH_WORK_ITEM,
        scenario_id=LINK_GRAPH_WORK_ITEM,
        artifact_id=_ARTIFACT,
        version=read_version + 1,
        created_at=at.isoformat(),
        created_by=author,
        edges=tuple(LinkEdge(scenario_id=node, sources=tuple(sources)) for node, sources in edges.items()),
    )
    try:
        try:
            records.open_scenario(scope, work_item_id=LINK_GRAPH_WORK_ITEM, principal_id=author.principal_id, at=at)
        except SfxConflict:
            records.require_work_item(scope, LINK_GRAPH_WORK_ITEM)
        records.append_envelope(scope, graph)
    except SfxConflict as error:
        raise LinkRefused(
            "sfx.links.concurrent", "another confirmation ran at the same time; confirm these links again"
        ) from error
