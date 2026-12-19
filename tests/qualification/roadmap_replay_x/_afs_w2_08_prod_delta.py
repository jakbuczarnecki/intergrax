# © Artur Czarnecki. All rights reserved.

"""AFS-W2-08 production delta disposition (scaffold generators emit valid, self-consistent output)."""

from __future__ import annotations

from typing import Final

# Commit of the AFS-W2-08 branch at which the regression evidence below was run green (offline).
# Path-exact; not an independent replay.
AFS_W2_08_QUALIFICATION_HEAD: Final[str] = "5952dab14928f7c3abcf2f28a057a4404bec00fe"

AFS_W2_08_PROD_DELTA_BATCHES: Final[tuple[tuple[str, ...], ...]] = (
    (
        "intergrax/scaffold/new_application.py",
        "AFS-W2-08: generated lab manifest.py imports lab_stack; generated README links the emitted docs/adr/README.md",
        "tests/unit/scaffold/test_npsc2_canonical_scaffold_execution.py",
    ),
    (
        "intergrax/scaffold/new_application_product.py",
        "AFS-W2-08: generated product integration_wiring.py import block indented consistently (valid Python)",
        "tests/unit/scaffold/test_npsc2_canonical_scaffold_execution.py",
    ),
    (
        "intergrax/scaffold/new_context_bundle.py",
        "AFS-W2-08: generated context provider exposes descriptor (ContextSourceProvider protocol, origin plugin)",
        "tests/unit/scaffold/test_new_context_bundle.py",
    ),
    (
        "intergrax/scaffold/adr_templates.py",
        "AFS-W2-08: harness ADR scaffold writes to the consolidated docs/project/technical/adr; no content change",
        "tests/unit/scaffold/test_adr_scaffold.py",
    ),
    (
        "intergrax/scaffold/doc_templates.py",
        "AFS-W2-08: generated agent docs reference the emitted per-agent docs/adr/ location",
        "tests/unit/scaffold/test_agent_layout_scaffold.py",
    ),
    (
        "intergrax/scaffold/new_agent.py",
        "AFS-W2-08: generated agent README links the emitted docs/adr/README.md",
        "tests/unit/scaffold/test_agent_layout_scaffold.py",
    ),
)
