# © Artur Czarnecki. All rights reserved.

"""Declared links between the scenarios of one customer (SFP-S16-02)."""

from .contracts import OfferedPort, ScenarioLink, ScenarioLinkDeclaration
from .dependents import dependents_of
from .errors import LinkRefused
from .gate import require_link_declaration
from .service import broken_by, confirm_links, propose_links

__all__ = [
    "LinkRefused",
    "OfferedPort",
    "ScenarioLink",
    "ScenarioLinkDeclaration",
    "broken_by",
    "confirm_links",
    "dependents_of",
    "propose_links",
    "require_link_declaration",
]
