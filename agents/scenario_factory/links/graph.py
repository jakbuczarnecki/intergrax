# © Artur Czarnecki. All rights reserved.

"""The graph of declared links: a scenario points at the scenarios it uses. No store, no recursion."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping

Edges = Mapping[str, frozenset[str]]


def reachable(edges: Edges, starts: Iterable[str]) -> frozenset[str]:
    """``starts`` and everything reachable from them; safe on a graph that already holds a circle."""
    seen: set[str] = set()
    pending = list(starts)
    while pending:
        node = pending.pop()
        if node not in seen:
            seen.add(node)
            pending.extend(edges.get(node, frozenset()))
    return frozenset(seen)


def closes_circle(edges: Edges, scenario_id: str, sources: Iterable[str]) -> bool:
    """Whether ``scenario_id`` using ``sources`` would reach itself."""
    others = {node: targets for node, targets in edges.items() if node != scenario_id}
    return scenario_id in reachable(others, sources)


def with_dependents(edges: Edges, direct: Iterable[str]) -> tuple[str, ...]:
    """``direct`` and every scenario that uses one of them, directly or indirectly."""
    users: dict[str, set[str]] = defaultdict(set)
    for node, sources in edges.items():
        for source in sources:
            users[source].add(node)
    return tuple(sorted(reachable({node: frozenset(items) for node, items in users.items()}, direct)))
