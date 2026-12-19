# © Artur Czarnecki. All rights reserved.

"""The one V6.3 held-path definition (MEP-AF2 Appendix V6.3). No I/O, standard library only."""

from __future__ import annotations

HELD_PREFIXES: tuple[str, ...] = (
    "intergrax/",
    "agents/",
    "applications/",
    "scripts/",
    ".github/",
)
# IIAC material governance paths are listed one by one, also where a prefix already covers them.
HELD_FILES: tuple[str, ...] = (
    "pyproject.toml",
    "uv.lock",
    "docs/project/maintainers/qualification/INTEGRAX_INTERNAL_INDEPENDENT_AGENT_CERTIFICATION_PROTOCOL.md",
    "scripts/governance/verify_iiac_policy_activation.py",
    "scripts/governance/iiac_activation_gate.py",
    "scripts/governance/iiac_common.py",
    "scripts/governance/verify_iiac_audit_manifest.py",
    "scripts/governance/verify_iiac_role_separation.py",
    "scripts/governance/iiac_verifier_common.py",
    "scripts/governance/verify_iiac_manifest_corpus.py",
    "scripts/governance/verify_iiac_manifest_artifacts.py",
    "scripts/governance/iiac_known_draft_manifests.v1.json",
)


def is_held(path: str) -> bool:
    """Return True when the repository-relative POSIX ``path`` is held."""
    return path in HELD_FILES or path.startswith(HELD_PREFIXES)
