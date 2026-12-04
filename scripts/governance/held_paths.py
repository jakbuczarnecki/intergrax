# © Artur Czarnecki. All rights reserved.

"""The one V6.3 held-path definition (MEP-AF2 Appendix V6.3). No I/O, standard library only."""

from __future__ import annotations

HELD_PREFIXES: tuple[str, ...] = ()
HELD_FILES: tuple[str, ...] = ()


def is_held(path: str) -> bool:
    """Return True when the repository-relative POSIX ``path`` is held."""
    return False
