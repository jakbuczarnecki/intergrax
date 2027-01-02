# © Artur Czarnecki. All rights reserved.

"""Root README product-first landing contract tests."""

from __future__ import annotations

import re
import struct
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import NamedTuple

import pytest

pytestmark = [pytest.mark.unit, pytest.mark.gate]

REPO_ROOT = Path(__file__).resolve().parents[3]
README_PATH = REPO_ROOT / "README.md"
PUBLIC_ARCHITECTURE_PATH = (
    REPO_ROOT / "docs" / "project" / "maintainers" / "public-adoption" / "PUBLIC_DOCUMENTATION_ARCHITECTURE.md"
)
README_STRATEGIC_ASSETS_DIR = REPO_ROOT / "docs" / "project" / "assets" / "public" / "readme"
_FULL_SIZE_LINK_LABEL = "View full-size diagram"
_MIN_STRATEGIC_PNG_WIDTH = 800
_MIN_STRATEGIC_PNG_HEIGHT = 400
_MAX_STRATEGIC_ASPECT_RATIO = 6.0
_MIN_STRATEGIC_ASPECT_RATIO = 1.0 / _MAX_STRATEGIC_ASPECT_RATIO
_README_STRATEGIC_PNG_STEM = re.compile(r"docs/project/assets/public/readme/([a-z0-9-]+)-(?:light|dark)\.png")


def _repo_relative_path(path: Path) -> str:
    return path.relative_to(REPO_ROOT).as_posix()


class StrategicReadmeVisual(NamedTuple):
    logical_name: str
    light_path: Path
    dark_path: Path
    fullsize_path: str | None
    section_start_marker: str | None = None
    section_end_marker: str | None = None
    requires_view_full_size_label: bool = True
    in_readme: bool = True


_STRATEGIC_README_VISUALS: tuple[StrategicReadmeVisual, ...] = (
    StrategicReadmeVisual(
        logical_name="intergrax-ecosystem-hero",
        light_path=README_STRATEGIC_ASSETS_DIR / "intergrax-ecosystem-hero-light.png",
        dark_path=README_STRATEGIC_ASSETS_DIR / "intergrax-ecosystem-hero-dark.png",
        fullsize_path="docs/project/assets/public/readme/fullsize/intergrax-ecosystem-hero.md",
        section_start_marker="## Where Intergrax stands today",
        section_end_marker='<a id="explore-and-evaluate">',
    ),
    StrategicReadmeVisual(
        logical_name="intergrax-why",
        light_path=README_STRATEGIC_ASSETS_DIR / "intergrax-why-light.png",
        dark_path=README_STRATEGIC_ASSETS_DIR / "intergrax-why-dark.png",
        fullsize_path="docs/project/assets/public/readme/fullsize/intergrax-why.md",
        section_start_marker="## Why Intergrax",
        section_end_marker='<a id="the-approach">',
    ),
    StrategicReadmeVisual(
        logical_name="intergrax-three-entry-points",
        light_path=README_STRATEGIC_ASSETS_DIR / "intergrax-three-entry-points-light.png",
        dark_path=README_STRATEGIC_ASSETS_DIR / "intergrax-three-entry-points-dark.png",
        fullsize_path="docs/project/assets/public/readme/fullsize/intergrax-three-entry-points.md",
        section_start_marker="**Choose your path**",
        section_end_marker="**[Explore Proof Library]",
    ),
    StrategicReadmeVisual(
        logical_name="intergrax-scenarios-overview",
        light_path=README_STRATEGIC_ASSETS_DIR / "intergrax-scenarios-overview-light.png",
        dark_path=README_STRATEGIC_ASSETS_DIR / "intergrax-scenarios-overview-dark.png",
        fullsize_path="docs/project/assets/public/readme/fullsize/intergrax-scenarios-overview.md",
        section_start_marker="## Scenario Proofs",
        section_end_marker="### Featured scenario in development",
    ),
    StrategicReadmeVisual(
        logical_name="scenario-ai-incident-investigation",
        light_path=README_STRATEGIC_ASSETS_DIR / "scenario-ai-incident-investigation-light.png",
        dark_path=README_STRATEGIC_ASSETS_DIR / "scenario-ai-incident-investigation-dark.png",
        fullsize_path="docs/project/assets/public/readme/fullsize/scenario-ai-incident-investigation.md",
        section_start_marker="### Featured scenario in development",
        section_end_marker="### Planned product: Scenario Factory",
    ),
    StrategicReadmeVisual(
        logical_name="intergrax-platform-map",
        light_path=README_STRATEGIC_ASSETS_DIR / "intergrax-platform-map-light.png",
        dark_path=README_STRATEGIC_ASSETS_DIR / "intergrax-platform-map-dark.png",
        fullsize_path="docs/project/assets/public/readme/fullsize/intergrax-platform-map.md",
        section_start_marker="## Explore the Intergrax Platform",
        section_end_marker="| Platform area |",
    ),
    StrategicReadmeVisual(
        logical_name="intergrax-decision-system",
        light_path=README_STRATEGIC_ASSETS_DIR / "intergrax-decision-system-light.png",
        dark_path=README_STRATEGIC_ASSETS_DIR / "intergrax-decision-system-dark.png",
        fullsize_path="docs/project/assets/public/readme/fullsize/intergrax-decision-system.md",
        section_start_marker="## Decision quality before execution",
        section_end_marker="## AI execution should not be a black box",
    ),
    StrategicReadmeVisual(
        logical_name="intergrax-governed-execution",
        light_path=README_STRATEGIC_ASSETS_DIR / "intergrax-governed-execution-light.png",
        dark_path=README_STRATEGIC_ASSETS_DIR / "intergrax-governed-execution-dark.png",
        fullsize_path="docs/project/assets/public/readme/fullsize/intergrax-governed-execution.md",
        section_start_marker="## AI execution should not be a black box",
        section_end_marker="A governed run can leave correlated runtime events",
    ),
)

_STRATEGIC_VISUAL_BY_NAME = {visual.logical_name: visual for visual in _STRATEGIC_README_VISUALS}
ECOSYSTEM_HERO_LIGHT_PATH = _STRATEGIC_VISUAL_BY_NAME["intergrax-ecosystem-hero"].light_path
ECOSYSTEM_HERO_DARK_PATH = _STRATEGIC_VISUAL_BY_NAME["intergrax-ecosystem-hero"].dark_path
_README_VISUAL_NAMES = frozenset(visual.logical_name for visual in _STRATEGIC_README_VISUALS if visual.in_readme)
PLATFORM_MAP_LIGHT_PATH = _STRATEGIC_VISUAL_BY_NAME["intergrax-platform-map"].light_path
PLATFORM_MAP_DARK_PATH = _STRATEGIC_VISUAL_BY_NAME["intergrax-platform-map"].dark_path
WHY_LIGHT_PATH = _STRATEGIC_VISUAL_BY_NAME["intergrax-why"].light_path
WHY_DARK_PATH = _STRATEGIC_VISUAL_BY_NAME["intergrax-why"].dark_path
GOVERNED_EXECUTION_LIGHT_PATH = _STRATEGIC_VISUAL_BY_NAME["intergrax-governed-execution"].light_path
GOVERNED_EXECUTION_DARK_PATH = _STRATEGIC_VISUAL_BY_NAME["intergrax-governed-execution"].dark_path
THREE_ENTRY_POINTS_LIGHT_PATH = _STRATEGIC_VISUAL_BY_NAME["intergrax-three-entry-points"].light_path
THREE_ENTRY_POINTS_DARK_PATH = _STRATEGIC_VISUAL_BY_NAME["intergrax-three-entry-points"].dark_path
SCENARIOS_OVERVIEW_LIGHT_PATH = _STRATEGIC_VISUAL_BY_NAME["intergrax-scenarios-overview"].light_path
SCENARIOS_OVERVIEW_DARK_PATH = _STRATEGIC_VISUAL_BY_NAME["intergrax-scenarios-overview"].dark_path
SCENARIO_INCIDENT_LIGHT_PATH = _STRATEGIC_VISUAL_BY_NAME["scenario-ai-incident-investigation"].light_path
SCENARIO_INCIDENT_DARK_PATH = _STRATEGIC_VISUAL_BY_NAME["scenario-ai-incident-investigation"].dark_path
DECISION_SYSTEM_LIGHT_PATH = _STRATEGIC_VISUAL_BY_NAME["intergrax-decision-system"].light_path
DECISION_SYSTEM_DARK_PATH = _STRATEGIC_VISUAL_BY_NAME["intergrax-decision-system"].dark_path
_STRATEGIC_FULL_SIZE_LINKS = tuple(
    (
        visual.section_start_marker,
        visual.section_end_marker,
        visual.fullsize_path,
        _repo_relative_path(visual.light_path),
    )
    for visual in _STRATEGIC_README_VISUALS
    if (
        visual.in_readme
        and visual.fullsize_path is not None
        and visual.section_start_marker is not None
        and visual.section_end_marker is not None
        and visual.requires_view_full_size_label
    )
)
_STRATEGIC_PNG_PAIRS = tuple((visual.light_path, visual.dark_path) for visual in _STRATEGIC_README_VISUALS)
HERO_LIGHT_PATH = REPO_ROOT / "docs" / "project" / "assets" / "public" / "intergrax-hero-light.svg"
HERO_DARK_PATH = REPO_ROOT / "docs" / "project" / "assets" / "public" / "intergrax-hero-dark.svg"
LKW_ASSETS_PREFIX = "applications/local_workspace_application/docs/assets/"
README_STRATEGIC_PREFIX = "docs/project/assets/public/readme/"
README_SCENARIO_FACTORY_PREFIX = "docs/project/assets/public/scenario-factory/"
README_AUTONOMOUS_ORGANIZATION_PREFIX = "docs/project/assets/public/autonomous-organization/"
README_UEA_PLATFORM_CORE_PREFIX = "docs/project/architecture/assets/unified-execution-platform-core-"
_README_VISUAL_OWNERSHIP_ROOTS = (
    REPO_ROOT / "docs" / "project" / "assets" / "public" / "readme",
    REPO_ROOT / "docs" / "project" / "assets" / "public" / "scenario-factory",
    REPO_ROOT / "docs" / "project" / "assets" / "public" / "autonomous-organization",
    REPO_ROOT / "applications" / "local_workspace_application" / "docs" / "assets",
)
_MIN_README_PICTURES = 12  # R3 landing page keeps all twelve theme-aware visuals
LKW_LIGHT_PATH = (
    REPO_ROOT
    / "applications"
    / "local_workspace_application"
    / "docs"
    / "assets"
    / "lkw-governed-evidence-gate-light.png"
)
LKW_DARK_PATH = (
    REPO_ROOT
    / "applications"
    / "local_workspace_application"
    / "docs"
    / "assets"
    / "lkw-governed-evidence-gate-dark.png"
)

# Mission-first reading order (BV public documentation pass): mission -> business problems ->
# differentiation -> maturity -> read-only evaluation -> Scenario Proofs -> architecture ->
# reference application -> strategic evolution and North Star -> collaboration -> full licence.
_SECTION_HEADINGS_ORDER = (
    "## Mission and direction",
    "## Business problems Intergrax is working on",
    "## Why Intergrax",
    "## Where Intergrax stands today",
    "## Explore and evaluate",
    "## Scenario Proofs",
    "## Explore the Intergrax Platform",
    "## One execution model across the platform",
    "## Decision quality before execution",
    "## AI execution should not be a black box",
    "## Responsibility model",
    "## Platform capabilities",
    "## Local Knowledge Workspace (LKW)",
    "## Try LKW",
    "## Strategic evolution and North Star",
    "## Bring a real enterprise AI challenge",
    "## License and collaboration",
)

# The first screen ends where the mission section starts; it stays text-first.
_OPENING_END_MARKER = '<a id="what-intergrax-is-working-toward">'

# Phrases that overstated the featured scenario's maturity before the BV pass.
_FORBIDDEN_SCENARIO_MATURITY_CLAIMS = (
    "implemented and executable",
    "executable scenario",
    "runnable proof",
    "real problems. executable evidence.",
)

# Every picture on the landing page, in reading order (light fallback path).
_README_PICTURE_ORDER = (
    "docs/project/assets/public/readme/intergrax-why-light.png",
    "docs/project/assets/public/readme/intergrax-ecosystem-hero-light.png",
    "docs/project/assets/public/readme/intergrax-three-entry-points-light.png",
    "docs/project/assets/public/readme/intergrax-scenarios-overview-light.png",
    "docs/project/assets/public/readme/scenario-ai-incident-investigation-light.png",
    "docs/project/assets/public/scenario-factory/scenario-factory-hero-light.png",
    "docs/project/assets/public/readme/intergrax-platform-map-light.png",
    "docs/project/architecture/assets/unified-execution-platform-core-light.svg",
    "docs/project/assets/public/readme/intergrax-decision-system-light.png",
    "docs/project/assets/public/readme/intergrax-governed-execution-light.png",
    "applications/local_workspace_application/docs/assets/lkw-governed-evidence-gate-light.png",
    "docs/project/assets/public/autonomous-organization/autonomous-organization-hero-light.png",
)
_NORTH_STAR_FULLSIZE = "docs/project/assets/public/autonomous-organization/fullsize/autonomous-organization-hero.md"

_REMOVED_STANDALONE_CAPABILITY_HEADINGS = (
    "## Token Optimization",
    "## Multiplayer AI",
    "## Platform Extensibility",
    "## Agent Marketplace \u2014 future ecosystem concept",
)

_REQUIRED_PUBLIC_LINKS = (
    "applications/local_workspace_application/docs/proof/LKW_PLATFORM_PROOF.md",
    "applications/local_workspace_application/docs/proof/GOVERNED_HYBRID_KNOWLEDGE_PROOF.md",
    "docs/project/architecture/GOVERNED_EXECUTION.md",
    "docs/project/capabilities/token_optimization/README.md",
    "docs/project/proofs/PROOF_LIBRARY.md",
    "PROOFS.md",
    "docs/project/community/PUBLIC_DOCUMENTATION_MAP.md",
    "WHY_INTERGRAX.md",
    "ARCHITECTURE_OVERVIEW.md",
    "LKW_PRODUCT_TOUR.md",
    "applications/local_workspace_application/docs/product/QUICKSTART.md",
    "PARTNERS.md",
    "LICENSE",
)

_COMPATIBILITY_ANCHORS = (
    "start-here",
    "try-lkw",
    "explore-the-intergrax-platform",
    "local-knowledge-workspace-lkw",
    "platform-capabilities",
    "future-strategic-directions",
    "quick-evaluation",
    "what-intergrax-is-working-toward",
    "the-problem",
    "the-approach",
    "where-intergrax-stands-today",
    "explore-and-evaluate",
    "strategic-evolution-and-north-star",
    "north-star-autonomous-organization",
    "bring-a-real-enterprise-ai-challenge",
)

_FORBIDDEN_SAVINGS_PHRASES = (
    "production-proven savings",
    "universal token reduction",
    "guaranteed token savings",
)

_STALE_INCIDENT_SCENARIO_LOGISTICS_MARKERS = (
    "warehouse overload",
    "warehouse",
    "parcel",
    "sorter",
    "logistics operator",
    "heavy parcel",
)

_FORBIDDEN_SAVINGS_PATTERN = re.compile(r"reduces token usage by\s*\d+\s*%", re.IGNORECASE)
_PERCENT_PATTERN = re.compile(r"\d+\s*%")

_MERMAID_FENCE = re.compile(r"```mermaid\s*\n(.*?)```", re.DOTALL)
_MD_LINK = re.compile(r"\[([^\]]*)\]\(([^)]+)\)")
_PICTURE_BLOCK = re.compile(r"<picture>(.*?)</picture>", re.DOTALL | re.IGNORECASE)
_SOURCE_TAG = re.compile(r"<source\b([^>]*)>", re.IGNORECASE)
_IMG_TAG = re.compile(r"<img\b([^>]*)>", re.IGNORECASE)
_ATTR_VALUE = re.compile(r'(\w+)="([^"]*)"')
_LKW_GOVERNED_HERO_LIGHT = "applications/local_workspace_application/docs/assets/lkw-governed-evidence-gate-light.png"
_ECOSYSTEM_HERO_LIGHT = "docs/project/assets/public/readme/intergrax-ecosystem-hero-light.png"
_QUICKSTART_SCRIPT_PATTERN = re.compile(r"run-lkw-product-quickstart-(windows|linux|macos)\.(bat|sh)")


@pytest.fixture(scope="module")
def readme_text() -> str:
    return README_PATH.read_text(encoding="utf-8")


def test_canonical_positioning(readme_text: str) -> None:
    """First screen: governed foundation for AI that acts; policy, authority and evidence decide."""
    assert "Local Knowledge Workspace" in readme_text
    opening = _norm(readme_text[: readme_text.index(_OPENING_END_MARKER)])
    assert "beyond ai agents" in opening
    assert "governed foundation for ai that acts" in opening
    assert "policy, authority, and evidence" in opening
    assert "not the model alone" in opening
    assert "may proceed" in opening
    normalized = _norm(readme_text)
    assert "reus" in normalized  # reusing foundations is the design direction
    assert "evidence" in normalized
    assert 'id="try-lkw"' in readme_text


def test_opening_architecture_differentiator(readme_text: str) -> None:
    """Opening states the policy/evidence/admissibility differentiator; overclaims stay banned everywhere."""
    opening = _norm(readme_text[: readme_text.index(_OPENING_END_MARKER)])
    assert "polic" in opening
    assert "evidence" in opening
    assert "may proceed" in opening
    normalized = _norm(readme_text)
    assert "allowed to proceed" in normalized
    assert "governed execution boundary" in normalized
    forbidden = (
        "guaranteed correctness",
        "hallucination prevention",
        "production ready",
        "complete governance everywhere",
        "complete hybrid ask",
    )
    for phrase in forbidden:
        assert phrase not in normalized, f"Forbidden README claim: {phrase}"


def test_opening_positioning_against_agent_platforms(readme_text: str) -> None:
    """POS-1: positioning answers the skeptical question without feature-count or superiority framing."""
    stands = _norm(_section_slice(readme_text, "## Why Intergrax", '<a id="the-approach">'))
    assert "agent framework" in stands
    assert "not trying to win by having more agent-framework features" in stands
    assert "shared operating boundaries" in stands
    for boundary in ("policy", "authority", "evidence", "recovery"):
        assert boundary in stands
    assert "not yet established" in stands
    assert "validation goal" in stands
    whole = _norm(readme_text)
    assert "product owns meaning, platform owns enforcement" in whole
    assert "design direction, not a measured result" in whole
    superiority_claims = (
        "better than langgraph",
        "superior to crewai",
        "outperforms",
        "more mature than",
        "safer than",
    )
    for phrase in superiority_claims:
        assert phrase not in whole, f"Forbidden superiority claim: {phrase!r}"


def test_mission_first_screen_without_unqualified_command(readme_text: str) -> None:
    """First screen: mission, navigation and licence notice; no unqualified run command anywhere in the README."""
    lines = readme_text.splitlines()
    heading_line = next(i for i, line in enumerate(lines, 1) if line.strip() == "## Mission and direction")
    notice_line = next(i for i, line in enumerate(lines, 1) if "NO GENERAL LICENSE GRANTED" in line)
    assert heading_line <= 40, f"Mission heading displaced (line {heading_line}, max 40)"
    assert notice_line < heading_line
    opening = readme_text[: readme_text.index(_OPENING_END_MARKER)]
    assert "<picture>" not in opening, "First screen must stay text-first"
    assert "Beyond AI agents. Toward governed autonomous organizations." in opening
    for anchor in (
        "(#the-problem)",
        "(#explore-and-evaluate)",
        "(#north-star-autonomous-organization)",
        "(#license-and-collaboration)",
    ):
        assert anchor in opening, f"First-screen navigation lost: {anchor}"
    for command in ("git clone ", "run-intergrax-proof-suite", "uv sync"):
        assert command not in readme_text, f"Unqualified run command back in README: {command!r}"


def test_section_order(readme_text: str) -> None:
    """The R3 H2 outline is protected exactly: order, presence and no duplicates."""
    h2 = tuple(line.rstrip() for line in readme_text.splitlines() if line.startswith("## "))
    assert h2 == _SECTION_HEADINGS_ORDER, f"README H2 outline drifted: {h2}"
    capabilities_idx = readme_text.index("## Platform capabilities")
    future_idx = readme_text.index("### Future strategic directions")
    north_star_idx = readme_text.index("### North Star: Autonomous Organization")
    licence_idx = readme_text.index("## License and collaboration")
    assert capabilities_idx < future_idx < north_star_idx < licence_idx


def test_featured_incident_scenario_no_stale_logistics_framing(readme_text: str) -> None:
    """AI Incident Investigation scenario prose must not regress to logistics fixture wording."""
    featured = _section_slice(readme_text, "## Scenario Proofs", "### Planned product: Scenario Factory")
    normalized = _norm(featured)
    for marker in _STALE_INCIDENT_SCENARIO_LOGISTICS_MARKERS:
        assert marker not in normalized, f"Stale logistics framing in incident scenario: {marker!r}"
    assert "ai incident investigation" in normalized
    assert "confident false diagnosis" in normalized
    assert "independent verification" in normalized
    problems = _section_slice(readme_text, "## Business problems Intergrax is working on", "## Why Intergrax")
    assert "root cause" in _norm(problems)
    assert "scenario-ai-incident-investigation-light.png" in featured


def test_scenario_public_positioning(readme_text: str) -> None:
    """Scenario Proof Library is first-class, distinct from products, and statuses stay honest."""
    assert (
        readme_text.index("## Business problems Intergrax is working on")
        < readme_text.index('<a id="start-here">')
        < readme_text.index("## Scenario Proofs")
    )
    scenario_section = _section_slice(readme_text, "## Scenario Proofs", '<a id="explore-the-intergrax-platform">')
    normalized = _norm(scenario_section)
    assert "proof library" in normalized
    assert "full-1" in normalized
    assert "full-2" in normalized
    assert "no verified execution" in normalized
    assert "scenario proof is not yet accepted or published" in normalized
    assert "not a marketing demo" in normalized
    assert "planned - not yet implemented" in _claim_norm(scenario_section)
    assert "not a scenario proof" in normalized
    assert "not available today" in normalized
    whole = _norm(readme_text)
    assert "not yet an accepted scenario proof" in whole
    assert "real-model proof not independently verified" in whole
    assert "implementation initialized; not executable as a proof yet" in whole
    for overclaim in _FORBIDDEN_SCENARIO_MATURITY_CLAIMS:
        assert overclaim not in whole, f"Scenario maturity overclaim: {overclaim!r}"
    for stale in (
        "unresolved path pending",
        "pending full-2",
        "no executable proof yet",
        "no executable evidence or report yet",
    ):
        assert stale not in whole
    for scenario in (
        "ai_incident_investigation",
        "indirect_prompt_injection",
        "enterprise_payment_uncertainty_recovery",
    ):
        assert f"platform_proofs/scenarios/{scenario}/README.md" in readme_text
    route_section = _section_slice(readme_text, "**Choose your path**", "**[Explore Proof Library]")
    for route in (
        "docs/project/builders/BUILDER_QUICKSTART.md",
        "docs/project/architecture/ARCHITECTURE_OVERVIEW.md",
        "platform_proofs/scenarios/ai_incident_investigation/README.md",
        "docs/project/proofs/PROOF_LIBRARY.md",
        "docs/project/proofs/PROOFS.md",
        "docs/project/community/PARTNERS.md",
    ):
        assert route in route_section, f"Missing route: {route}"
    assert readme_text.count("## Scenario Proofs\n") == 1


def test_scenario_visual_contract(readme_text: str) -> None:
    """Three new scenario entry-point visuals use theme-aware pairs and preview routes."""
    for light_path, dark_path in (
        (THREE_ENTRY_POINTS_LIGHT_PATH, THREE_ENTRY_POINTS_DARK_PATH),
        (SCENARIOS_OVERVIEW_LIGHT_PATH, SCENARIOS_OVERVIEW_DARK_PATH),
        (SCENARIO_INCIDENT_LIGHT_PATH, SCENARIO_INCIDENT_DARK_PATH),
    ):
        assert light_path.is_file(), f"Missing scenario visual: {light_path.name}"
        assert dark_path.is_file(), f"Missing scenario visual: {dark_path.name}"
        violations = _validate_light_dark_pair(light_path, dark_path)
        assert not violations, f"{light_path.stem}: {violations}"
    for preview_ref in (
        "docs/project/assets/public/readme/fullsize/intergrax-three-entry-points.md",
        "docs/project/assets/public/readme/fullsize/intergrax-scenarios-overview.md",
        "docs/project/assets/public/readme/fullsize/scenario-ai-incident-investigation.md",
    ):
        assert (REPO_ROOT / preview_ref).is_file(), f"Missing fullsize preview: {preview_ref}"


def test_top_cta_proof_library(readme_text: str) -> None:
    """The public Proof Library gateway is routed before the platform exploration."""
    top_block = readme_text[: readme_text.index("## Explore the Intergrax Platform")]
    assert "Proof Library" in top_block
    assert "docs/project/proofs/PROOF_LIBRARY.md" in top_block


def test_governed_evidence_first_contact_projection(readme_text: str) -> None:
    """Governed Evidence wording matches controlled-live canonical semantics."""
    governed_section = _section_slice(readme_text, "#### B. Governed Evidence Decision Proof", "## Try LKW")
    normalized = _norm(governed_section)
    assert "governed evidence decision proof" in normalized
    assert "controlled live providers" in normalized
    assert "not external saas validation" in normalized
    assert "bounded proof" in normalized
    assert "four live organizational sources" not in normalized
    assert "outside this proof's scope" in normalized


def test_lkw_routes_governed_evidence_proof(readme_text: str) -> None:
    routes_section = _section_slice(readme_text, "### LKW routes", "\n---\n")
    assert "Governed Evidence Decision Proof" in routes_section
    assert "applications/local_workspace_application/docs/proof/GOVERNED_HYBRID_KNOWLEDGE_PROOF.md" in routes_section
    assert "applications/local_workspace_application/docs/product/LKW_PRODUCT_TOUR.md" in readme_text
    quick_start_idx = routes_section.index("Quick Start")
    governed_idx = routes_section.index("Governed Evidence Decision Proof")
    core_idx = routes_section.index("Core Platform Proof")
    assert quick_start_idx < governed_idx < core_idx


def test_lkw_product_positioning(readme_text: str) -> None:
    """LKW is the earlier reference application with bounded maturity, never the primary product."""
    normalized = _norm(readme_text)
    assert "primary product" not in normalized
    assert "reference product application" not in normalized
    assert "local knowledge workspace (lkw)" in normalized
    lkw = _norm(_section_slice(readme_text, "## Local Knowledge Workspace (LKW)", "## Try LKW"))
    assert "earlier reference application" in lkw
    assert "not an active direction" in lkw
    assert "accepted bounded proof paths" in lkw
    assert "backend product alpha / mvp" in lkw
    status = _norm(_section_slice(readme_text, "## Where Intergrax stands today", '<a id="explore-and-evaluate">'))
    assert "earlier reference application" in status
    assert "backend product alpha / mvp" in status
    assert "not an active direction" in status


def test_try_lkw_compressed(readme_text: str) -> None:
    """Try LKW: bounded, permission-gated, per-OS launchers exist, details delegated to QUICKSTART.md."""
    try_section = _section_slice(readme_text, "## Try LKW", "\n---\n")
    assert "AURORA-17" in try_section
    assert "applications/local_workspace_application/docs/product/QUICKSTART.md" in try_section
    assert "written permission" in try_section
    for platform in ("Windows", "Linux", "macOS"):
        assert platform in try_section
    assert "```" not in try_section, "LKW commands live in QUICKSTART.md, not in the README"
    scripts_dir = REPO_ROOT / "applications" / "local_workspace_application" / "scripts"
    for launcher in (
        "run-lkw-product-quickstart-windows.bat",
        "run-lkw-product-quickstart-linux.sh",
        "run-lkw-product-quickstart-macos.sh",
    ):
        assert (scripts_dir / launcher).is_file(), f"Missing launcher: {launcher}"
    explore = _section_slice(readme_text, "## Explore and evaluate", "\n---\n")
    assert "```" not in explore, "The evaluation path is read-only; no command block in the README"


def test_what_exists_today_removed(readme_text: str) -> None:
    assert "## What exists today" not in readme_text


def test_docs_taxonomy_compressed(readme_text: str) -> None:
    assert "### How documentation is organized" not in readme_text
    assert "docs/project/architecture/<DOMAIN>.md" not in readme_text
    assert "docs/project/capabilities/architecture/<FEATURE>.md" not in readme_text
    assert "24 architecture" not in readme_text.lower()
    assert "architecture ↔ plan pairs" not in readme_text
    assert "docs/project/technical/DOCUMENTATION_MAP.md" in readme_text
    for route in (
        "Builder Quick Start",
        "Architecture Overview",
        "PROOFS",
        "Public Documentation Map",
        "Technical Documentation Map",
    ):
        assert route in readme_text, f"Missing compact docs route: {route}"


def test_platform_capabilities_table_contract(readme_text: str) -> None:
    assert "## Platform capabilities" in readme_text
    assert "### Future strategic directions" in readme_text
    current_section = _section_slice(readme_text, "## Platform capabilities", "### Future strategic directions")
    future_section = _section_slice(
        readme_text, "### Future strategic directions", "### North Star: Autonomous Organization"
    )
    for capability in (
        "Governed Execution",
        "Observability & Auditability",
        "Token Optimization",
    ):
        assert capability in current_section, f"Missing current capability row: {capability}"
    for direction in (
        "Multiplayer AI",
        "Autonomous Work / Virtual Workforce",
        "Platform Extensibility",
        "Agent Marketplace",
        "Capability Catalog & Discovery",
        "Scenario Factory",
        "Autonomous Organization",
    ):
        assert direction in future_section, f"Missing future direction row: {direction}"
        assert direction not in current_section, f"Future direction leaked into current table: {direction}"
    for heading in _REMOVED_STANDALONE_CAPABILITY_HEADINGS:
        assert heading not in readme_text, f"Duplicated standalone section returned: {heading}"


def test_platform_capability_claim_boundaries(readme_text: str) -> None:
    normalized = _claim_norm(readme_text)
    for phrase in (
        "implemented core - coverage / qualification ongoing",
        "complete platform-wide governance and production qualification not established",
        "implemented core + bounded proof",
        "universal every-path production observability not claimed",
        "partial - bounded",
        "universal savings and production-proven savings not established",
        "enterprise core mp-1...mp-7 implemented/closed in certified scopes",
        "full product-facing multiplayer capability e2e including mp-8 / mp-9 not established",
        "architecture frozen",
        "third-party install-to-runtime e2e proof not yet established",
        "future product - not shipped today",
        "worker runtime, control plane, reference application, and end-to-end proof not implemented",
        "planned - not yet implemented",
        "not a scenario proof",
        "strategic initiative / north star - not an implemented autonomous organization runtime",
    ):
        assert phrase in normalized, f"Missing platform capability boundary: {phrase}"


def test_required_public_links(readme_text: str) -> None:
    for link in _REQUIRED_PUBLIC_LINKS:
        assert link in readme_text, f"Missing required public link: {link}"


def _normalize_light_dark_stem(filename: str) -> str | None:
    for suffix in ("-light.svg", "-dark.svg", "-light.png", "-dark.png"):
        if filename.endswith(suffix):
            return filename[: -len(suffix)]
    return None


def _png_dimensions(path: Path) -> tuple[int, int]:
    with path.open("rb") as handle:
        signature = handle.read(8)
        if signature != b"\x89PNG\r\n\x1a\n":
            raise ValueError(f"not a PNG: {path}")
        length = struct.unpack(">I", handle.read(4))[0]
        chunk_type = handle.read(4)
        if chunk_type != b"IHDR":
            raise ValueError(f"missing IHDR: {path}")
        data = handle.read(length)
    width, height = struct.unpack(">II", data[:8])
    return width, height


def _validate_light_dark_pair(light_path: Path, dark_path: Path) -> list[str]:
    violations: list[str] = []
    if not light_path.is_file():
        violations.append(f"missing light variant: {light_path.name}")
    if not dark_path.is_file():
        violations.append(f"missing dark variant: {dark_path.name}")
    if light_path.is_file() and dark_path.is_file():
        light_stem = _normalize_light_dark_stem(light_path.name)
        dark_stem = _normalize_light_dark_stem(dark_path.name)
        if light_stem is None or dark_stem is None:
            violations.append("pair must use *-light.* / *-dark.* naming")
        elif light_stem != dark_stem:
            violations.append("light/dark stem mismatch")
        elif light_path.suffix != dark_path.suffix:
            violations.append("light/dark extension mismatch")
        else:
            light_w, light_h = _png_dimensions(light_path)
            dark_w, dark_h = _png_dimensions(dark_path)
            if light_w != dark_w or light_h != dark_h:
                violations.append("light/dark dimension mismatch")
    return violations


def _validate_strategic_png_quality(light_path: Path, dark_path: Path) -> list[str]:
    violations = _validate_light_dark_pair(light_path, dark_path)
    if violations:
        return violations

    width, height = _png_dimensions(light_path)
    if width <= 0 or height <= 0:
        violations.append("non-positive dimensions")
    if width < _MIN_STRATEGIC_PNG_WIDTH:
        violations.append(f"width below minimum {_MIN_STRATEGIC_PNG_WIDTH}px")
    if height < _MIN_STRATEGIC_PNG_HEIGHT:
        violations.append(f"height below minimum {_MIN_STRATEGIC_PNG_HEIGHT}px")

    aspect_ratio = width / height if height else 0.0
    if aspect_ratio > _MAX_STRATEGIC_ASPECT_RATIO or aspect_ratio < _MIN_STRATEGIC_ASPECT_RATIO:
        violations.append(f"absurd aspect ratio {aspect_ratio:.2f}")
    return violations


def _strategic_png_stem(path: Path) -> str:
    stem = _normalize_light_dark_stem(path.name)
    if stem is None:
        raise ValueError(f"not a light/dark strategic PNG filename: {path.name}")
    return stem


def _collect_readme_strategic_png_stems(readme_text: str) -> set[str]:
    return {match.group(1) for match in _README_STRATEGIC_PNG_STEM.finditer(readme_text)}


def _registered_strategic_png_stems() -> set[str]:
    return {_strategic_png_stem(visual.light_path) for visual in _STRATEGIC_README_VISUALS}


def _visual_readme_section(readme_text: str, visual: StrategicReadmeVisual) -> str:
    if visual.section_start_marker is not None and visual.section_end_marker is not None:
        return _section_slice(
            readme_text,
            visual.section_start_marker,
            visual.section_end_marker,
        )
    return readme_text[: readme_text.index(_OPENING_END_MARKER)]


def _assert_readme_picture_contract(readme_text: str, visual: StrategicReadmeVisual) -> None:
    light_ref = _repo_relative_path(visual.light_path)
    dark_ref = _repo_relative_path(visual.dark_path)
    matching_blocks = [block for block in _extract_picture_blocks(readme_text) if light_ref in block]
    assert len(matching_blocks) == 1, (
        f"{visual.logical_name} must appear in exactly one <picture> block; found {len(matching_blocks)}"
    )
    parsed = _parse_picture_block(matching_blocks[0])
    assert parsed["light"] == light_ref, f"{visual.logical_name} light source mismatch"
    assert parsed["dark"] == dark_ref, f"{visual.logical_name} dark source mismatch"
    assert parsed["img_src"] == light_ref, f"{visual.logical_name} <img src> must match light fallback"
    assert parsed["img_alt"], f"{visual.logical_name} picture block missing non-empty alt text"


def _assert_fullsize_wrapper(readme_text: str, visual: StrategicReadmeVisual) -> None:
    assert visual.fullsize_path is not None
    section = _visual_readme_section(readme_text, visual)
    light_ref = _repo_relative_path(visual.light_path)
    anchor = f'<a href="{visual.fullsize_path}">'

    assert anchor in section, f"Missing full-size anchor wrapper for {visual.logical_name}"
    assert light_ref in section, f"Missing README reference to {visual.logical_name} light PNG"
    assert (REPO_ROOT / visual.fullsize_path).is_file(), (
        f"Missing full-size preview for {visual.logical_name}: {visual.fullsize_path}"
    )

    if visual.requires_view_full_size_label:
        _assert_full_size_link_after_picture(section, visual.fullsize_path)
    else:
        assert _FULL_SIZE_LINK_LABEL not in section, (
            f"{visual.logical_name} must not expose a View full-size diagram label"
        )


def _light_dark_pair_paths(stem: str, directory: Path, extension: str) -> tuple[Path, Path]:
    return (
        directory / f"{stem}-light{extension}",
        directory / f"{stem}-dark{extension}",
    )


def _normalize_visual_path(path_str: str) -> str:
    return path_str.replace("\\", "/")


def _resolve_approved_readme_visual(path_str: str) -> Path:
    """Resolve a README visual path and ensure it stays within approved ownership roots."""
    if Path(path_str).is_absolute():
        raise ValueError(f"README visual must be repo-relative: {path_str}")

    repo_root = REPO_ROOT.resolve()
    resolved = (repo_root / path_str).resolve()
    try:
        resolved.relative_to(repo_root)
    except ValueError as exc:
        raise ValueError(f"README visual resolves outside repository: {path_str}") from exc

    for ownership_root in _README_VISUAL_OWNERSHIP_ROOTS:
        try:
            resolved.relative_to(ownership_root.resolve())
            return resolved
        except ValueError:
            continue

    normalized = path_str.replace("\\", "/")
    if normalized.startswith(README_UEA_PLATFORM_CORE_PREFIX) and normalized.endswith(".svg"):
        return resolved

    raise ValueError(
        "README visual outside approved ownership roots: "
        f"{path_str!r} (allowed: {README_STRATEGIC_PREFIX!r}, "
        f"{README_SCENARIO_FACTORY_PREFIX!r}, {README_AUTONOMOUS_ORGANIZATION_PREFIX!r}, {LKW_ASSETS_PREFIX!r})"
    )


def _tag_attributes(tag_body: str) -> dict[str, str]:
    return {match.group(1).lower(): match.group(2) for match in _ATTR_VALUE.finditer(tag_body)}


def _parse_picture_block(block: str) -> dict[str, str]:
    light_src = dark_src = img_src = img_alt = ""
    for source_match in _SOURCE_TAG.finditer(block):
        attrs = _tag_attributes(source_match.group(1))
        srcset = attrs.get("srcset", "").strip()
        media = attrs.get("media", "").lower()
        if "prefers-color-scheme: dark" in media:
            dark_src = srcset
        elif "prefers-color-scheme: light" in media:
            light_src = srcset
    for img_match in _IMG_TAG.finditer(block):
        attrs = _tag_attributes(img_match.group(1))
        img_src = attrs.get("src", "").strip()
        img_alt = attrs.get("alt", "").strip()
    return {
        "light": light_src,
        "dark": dark_src,
        "img_src": img_src,
        "img_alt": img_alt,
    }


def _extract_picture_blocks(readme_text: str) -> list[str]:
    return _PICTURE_BLOCK.findall(readme_text)


def _section_slice(readme_text: str, start_marker: str, end_marker: str) -> str:
    start = readme_text.index(start_marker)
    end = readme_text.index(end_marker, start + len(start_marker))
    return readme_text[start:end]


def _full_size_link_markdown(preview_ref: str) -> str:
    return f"[{_FULL_SIZE_LINK_LABEL}]({preview_ref})"


def _assert_full_size_link_after_picture(section: str, preview_ref: str) -> None:
    link = _full_size_link_markdown(preview_ref)
    assert link in section, f"Missing full-size link to {preview_ref}"
    picture_end = section.index("</picture>")
    link_idx = section.index(link)
    assert picture_end < link_idx, f"Full-size link must immediately follow <picture> block for {preview_ref}"


def _assert_pictures_clickable(readme_text: str) -> None:
    """Every <picture> follows the clickable-picture convention: wrapped in <a href=full-size preview>."""
    for match in _PICTURE_BLOCK.finditer(readme_text):
        before = readme_text[: match.start()].rstrip()
        after = readme_text[match.end() :].lstrip()
        anchor_start = before.rfind("<a ")
        assert anchor_start != -1 and before[anchor_start:].count("\n") <= 1, "picture block is not wrapped in <a>"
        assert re.fullmatch(r'<a href="[^"]+\.md">', before[anchor_start:]), "picture anchor must target a preview"
        assert after.startswith("</a>"), "picture block must be closed by </a>"
        href = re.search(r'href="([^"]+)"', before[anchor_start:]).group(1)
        assert (REPO_ROOT / href).is_file(), f"Missing full-size preview: {href}"


def _assert_visual_absent(readme_text: str, *logical_names: str) -> None:
    for name in logical_names:
        stem = f"docs/project/assets/public/readme/{name}-"
        assert stem not in readme_text, f"README references visual not in the current landing page: {name}"
        assert f"fullsize/{name}.md" not in readme_text, f"README references full-size preview for {name}"


def _norm(text: str) -> str:
    return " ".join(re.sub(r"[*_`]", "", text).lower().split())


def _claim_norm(text: str) -> str:
    """Markdown-, case- and dash-agnostic form for claim-boundary checks (semantics, not notation)."""
    return _norm(text).replace("\u2014", "-").replace("\u2013", "-").replace("\u2026", "...")


def _github_heading_slug(heading: str) -> str:
    slug = re.sub(r"[^\w\- ]", "", heading.strip().lower())
    return slug.replace(" ", "-")


def _readme_anchor_targets(readme_text: str) -> set[str]:
    targets = set(re.findall(r'<a id="([^"]+)"', readme_text))
    in_fence = False
    for line in readme_text.splitlines():
        if line.lstrip().startswith("```"):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        heading = re.match(r"#{1,6} (.+)$", line)
        if heading:
            targets.add(_github_heading_slug(heading.group(1)))
    return targets


def test_product_visual_order(readme_text: str) -> None:
    """All twelve landing-page visuals keep their reading order and the clickable-picture convention."""
    pictures = _extract_picture_blocks(readme_text)
    lights = tuple(_parse_picture_block(block)["light"] for block in pictures)
    assert lights == _README_PICTURE_ORDER, f"README visual order drifted: {lights}"
    for light_ref in _README_PICTURE_ORDER:
        assert (REPO_ROOT / light_ref).is_file(), f"Missing README visual: {light_ref}"
    _assert_pictures_clickable(readme_text)


def test_north_star_section_contract(readme_text: str) -> None:
    """North Star keeps its clickable full-size hero, sequence, maturity callout and initiative link."""
    start = readme_text.index("### North Star: Autonomous Organization")
    end = readme_text.index("\n## ", start)
    section = readme_text[start:end]
    wrapper = f'<a href="{_NORTH_STAR_FULLSIZE}">'
    assert wrapper in section, "North Star hero must link to its full-size view"
    assert section[section.index(wrapper) + len(wrapper) :].lstrip().startswith("<picture>")
    assert (REPO_ROOT / _NORTH_STAR_FULLSIZE).is_file(), f"Missing full-size view: {_NORTH_STAR_FULLSIZE}"
    for marker in (
        "docs/project/overview/AUTONOMOUS_ORGANIZATION.md",
        "Mission → Capabilities → Responsibilities → Organization → Execution → Learning → Reorganization",
        "not an implemented autonomous organization runtime",
    ):
        assert marker in section, f"North Star section missing: {marker!r}"


def test_ecosystem_hero_contract(readme_text: str) -> None:
    """Ecosystem hero sits in the current-state section, framed as the earlier portfolio view."""
    assert readme_text.startswith("# Intergrax")
    assert ECOSYSTEM_HERO_LIGHT_PATH.is_file(), "Ecosystem hero light PNG is missing"
    assert ECOSYSTEM_HERO_DARK_PATH.is_file(), "Ecosystem hero dark PNG is missing"
    pair_violations = _validate_light_dark_pair(ECOSYSTEM_HERO_LIGHT_PATH, ECOSYSTEM_HERO_DARK_PATH)
    assert not pair_violations, f"Ecosystem hero light/dark pair: {pair_violations}"
    stands = _section_slice(readme_text, "## Where Intergrax stands today", '<a id="explore-and-evaluate">')
    assert _ECOSYSTEM_HERO_LIGHT in stands
    assert "earlier product-portfolio framing" in stands
    assert stands.index("earlier product-portfolio framing") < stands.index(_ECOSYSTEM_HERO_LIGHT)
    assert "not implemented" in _norm(stands)
    _assert_pictures_clickable(readme_text)


def test_platform_map_visual_contract(readme_text: str) -> None:
    section_idx = readme_text.index("## Explore the Intergrax Platform")
    table_marker = "| Platform area | What it provides | Explore |"
    table_idx = readme_text.index(table_marker, section_idx)
    light_ref = "docs/project/assets/public/readme/intergrax-platform-map-light.png"
    dark_ref = "docs/project/assets/public/readme/intergrax-platform-map-dark.png"
    assert section_idx < readme_text.index(light_ref) < table_idx
    assert section_idx < readme_text.index(dark_ref) < table_idx
    assert PLATFORM_MAP_LIGHT_PATH.is_file()
    assert PLATFORM_MAP_DARK_PATH.is_file()
    pair_violations = _validate_light_dark_pair(PLATFORM_MAP_LIGHT_PATH, PLATFORM_MAP_DARK_PATH)
    assert not pair_violations, f"Platform map light/dark pair: {pair_violations}"
    assert "Intergrax platform architecture map showing execution core" in readme_text
    assert '<a href="docs/project/assets/public/readme/fullsize/intergrax-platform-map.md">' in readme_text


def test_why_visual_contract(readme_text: str) -> None:
    """The Why visual stays inside Why Intergrax with the Virtual Worker maturity boundary."""
    assert WHY_LIGHT_PATH.is_file()
    assert WHY_DARK_PATH.is_file()
    pair_violations = _validate_light_dark_pair(WHY_LIGHT_PATH, WHY_DARK_PATH)
    assert not pair_violations, f"Why Intergrax light/dark pair: {pair_violations}"
    why_section = _section_slice(readme_text, "## Why Intergrax", "\n---\n")
    assert "docs/project/assets/public/readme/intergrax-why-light.png" in why_section
    assert "not implemented yet" in _norm(why_section)
    assert "product owns meaning, platform owns enforcement" in readme_text


def test_strategic_diagram_full_size_links(readme_text: str) -> None:
    """Strategic diagrams expose a theme-aware full-size link within their section."""
    assert len(_STRATEGIC_FULL_SIZE_LINKS) == 8
    for start_marker, end_marker, preview_ref, light_png_ref in _STRATEGIC_FULL_SIZE_LINKS:
        section = _section_slice(readme_text, start_marker, end_marker)
        _assert_full_size_link_after_picture(section, preview_ref)
        assert (REPO_ROOT / preview_ref).is_file(), f"Missing full-size preview: {preview_ref}"
        assert (REPO_ROOT / light_png_ref).is_file(), f"Missing full-size PNG: {light_png_ref}"

    opening = readme_text[: readme_text.index(_OPENING_END_MARKER)]
    assert _FULL_SIZE_LINK_LABEL not in opening, "Opening must not include a full-size diagram link"

    lkw_section = _section_slice(readme_text, "## Local Knowledge Workspace (LKW)", "## Try LKW")
    assert _FULL_SIZE_LINK_LABEL not in lkw_section, "Evidence section must not include full-size diagram links"


def test_governed_execution_visual_contract(readme_text: str) -> None:
    """Decision and governed-execution visuals stay in their sections with their maturity boundaries."""
    assert GOVERNED_EXECUTION_LIGHT_PATH.is_file()
    assert GOVERNED_EXECUTION_DARK_PATH.is_file()
    pair_violations = _validate_light_dark_pair(GOVERNED_EXECUTION_LIGHT_PATH, GOVERNED_EXECUTION_DARK_PATH)
    assert not pair_violations, f"Governed execution light/dark pair: {pair_violations}"
    black_box = _section_slice(readme_text, "## AI execution should not be a black box", "## Responsibility model")
    assert "intergrax-governed-execution-light.png" in black_box
    assert "universal every-path production observability is not claimed" in _norm(black_box)
    decision = _section_slice(
        readme_text, "## Decision quality before execution", "## AI execution should not be a black box"
    )
    assert "intergrax-decision-system-light.png" in decision
    assert "critic docs are historical only" in _norm(decision)
    assert "docs/project/architecture/GOVERNED_EXECUTION.md" in readme_text
    assert "request → context → agent / plan / decision → policy / approval" not in readme_text


def test_lkw_visual_contract(readme_text: str) -> None:
    """The LKW governed-evidence-gate visual belongs to the bounded Governed Evidence Decision Proof."""
    governed = _section_slice(readme_text, "#### B. Governed Evidence Decision Proof", "## Try LKW")
    assert _LKW_GOVERNED_HERO_LIGHT in governed
    assert (
        '<a href="applications/local_workspace_application/docs/assets/fullsize/lkw-governed-evidence-gate.md">'
        in governed
    )
    assert "lkw-grounded-result" not in readme_text
    assert LKW_LIGHT_PATH.is_file(), "LKW governed evidence gate light PNG is missing"
    assert LKW_DARK_PATH.is_file(), "LKW governed evidence gate dark PNG is missing"
    pair_violations = _validate_light_dark_pair(LKW_LIGHT_PATH, LKW_DARK_PATH)
    assert not pair_violations, f"LKW light/dark pair: {pair_violations}"


def test_readme_controlled_multi_visual_contract(readme_text: str) -> None:
    """Root README may host multiple strategic visuals under controlled ownership."""
    picture_blocks = _extract_picture_blocks(readme_text)
    assert len(picture_blocks) >= _MIN_README_PICTURES, (
        f"README must contain at least {_MIN_README_PICTURES} controlled <picture> block(s); "
        f"found {len(picture_blocks)}"
    )

    referenced_svgs: set[Path] = set()
    referenced_pngs: set[Path] = set()
    for block in picture_blocks:
        parsed = _parse_picture_block(block)
        assert parsed["light"], "picture block missing light <source>"
        assert parsed["dark"], "picture block missing dark <source>"
        assert parsed["img_src"], "picture block missing <img src>"
        assert parsed["img_alt"], "picture block missing non-empty <img alt>"

        light_path = _normalize_visual_path(parsed["light"])
        img_path = _normalize_visual_path(parsed["img_src"])
        assert light_path == img_path, (
            "picture <img src> fallback must match light <source srcset> exactly: "
            f"light={parsed['light']!r}, img={parsed['img_src']!r}"
        )

        for path_str in (parsed["light"], parsed["dark"], parsed["img_src"]):
            normalized = _normalize_visual_path(path_str)
            assert normalized.endswith((".svg", ".png")), f"README visual must be local SVG or PNG: {path_str}"
            resolved = _resolve_approved_readme_visual(normalized)
            if normalized.endswith(".svg"):
                referenced_svgs.add(resolved)
            else:
                referenced_pngs.add(resolved)

        light_stem = _normalize_light_dark_stem(Path(parsed["light"]).name)
        dark_stem = _normalize_light_dark_stem(Path(parsed["dark"]).name)
        assert light_stem and dark_stem and light_stem == dark_stem, (
            "picture block light/dark srcset must share the same *-light/*-dark stem"
        )

    for png_path in referenced_pngs:
        assert png_path.is_file(), f"Referenced README PNG is missing: {png_path}"

    for svg_path in referenced_svgs:
        assert svg_path.is_file(), f"Referenced README SVG is missing: {svg_path}"
        violations = _collect_svg_violations(_parse_svg(svg_path))
        assert not violations, f"{svg_path.name}: {violations}"


def test_strategic_visual_regression_guard(readme_text: str) -> None:
    """Canonical registry protects strategic visual assets; README presence matches the registry."""
    for visual in _STRATEGIC_README_VISUALS:
        assert visual.light_path.is_file(), f"Missing strategic light PNG: {visual.light_path.name}"
        assert visual.dark_path.is_file(), f"Missing strategic dark PNG: {visual.dark_path.name}"
        violations = _validate_strategic_png_quality(visual.light_path, visual.dark_path)
        assert not violations, f"{visual.logical_name}: {violations}"
        if visual.in_readme:
            _assert_readme_picture_contract(readme_text, visual)
            if visual.fullsize_path is not None:
                _assert_fullsize_wrapper(readme_text, visual)
        else:
            _assert_visual_absent(readme_text, visual.logical_name)
    assert _README_VISUAL_NAMES == {visual.logical_name for visual in _STRATEGIC_README_VISUALS}


def test_strategic_readme_png_registry_completeness(readme_text: str) -> None:
    """Every strategic PNG referenced in root README must be registered; registered in-README ones must be used."""
    referenced = _collect_readme_strategic_png_stems(readme_text)
    registered = _registered_strategic_png_stems()
    unregistered = referenced - registered
    assert not unregistered, f"README uses strategic PNGs outside the canonical registry: {sorted(unregistered)}"
    expected_in_readme = {
        _strategic_png_stem(visual.light_path) for visual in _STRATEGIC_README_VISUALS if visual.in_readme
    }
    assert referenced == expected_in_readme, (
        f"README strategic PNGs {sorted(referenced)} differ from registry expectation {sorted(expected_in_readme)}"
    )


def test_strategic_light_dark_pair_convention() -> None:
    """Reusable pair validation for strategic PNG families and module-owned SVG families."""
    for light_path, dark_path in _STRATEGIC_PNG_PAIRS:
        violations = _validate_strategic_png_quality(light_path, dark_path)
        assert not violations, f"{light_path.parent.name}/{light_path.stem}: {violations}"
        assert light_path.suffix == ".png"
        assert dark_path.suffix == ".png"

    for light_path, dark_path in ((LKW_LIGHT_PATH, LKW_DARK_PATH),):
        violations = _validate_light_dark_pair(light_path, dark_path)
        assert not violations, f"{light_path.parent.name}/{light_path.stem}: {violations}"


def _parse_svg(path: Path) -> ET.Element:
    return ET.parse(path).getroot()


def _collect_svg_violations(root: ET.Element) -> list[str]:
    violations: list[str] = []
    tag = root.tag.rsplit("}", 1)[-1] if "}" in root.tag else root.tag
    if tag == "script":
        violations.append("script element")
    if tag == "foreignObject":
        violations.append("foreignObject element")

    for elem in root.iter():
        local_tag = elem.tag.rsplit("}", 1)[-1] if "}" in elem.tag else elem.tag
        if local_tag in {"script", "foreignObject"}:
            violations.append(f"{local_tag} element")
        for attr_name, attr_value in elem.attrib.items():
            local_attr = attr_name.rsplit("}", 1)[-1] if "}" in attr_name else attr_name
            if local_attr.lower().startswith("on"):
                violations.append(f"event handler attribute: {local_attr}")
            if isinstance(attr_value, str):
                if re.search(r"https?://", attr_value):
                    violations.append(f"external URL in attribute {local_attr}")
                if "data:" in attr_value and "base64" in attr_value:
                    violations.append("base64 data URI")

    if root.get("viewBox") is None:
        violations.append("missing viewBox")
    if root.find(".//{*}title") is None and root.find("title") is None:
        violations.append("missing title")
    if root.find(".//{*}desc") is None and root.find("desc") is None:
        violations.append("missing desc")

    return violations


def test_visual_contract(readme_text: str) -> None:
    """Strategic root README visuals use controlled PNG pairs; Mermaid is not a substitute."""
    blocks = _MERMAID_FENCE.findall(readme_text)
    assert not blocks, "README should route conceptual architecture to its owner"


def test_public_maturity_boundary(readme_text: str) -> None:
    normalized = _norm(readme_text)
    for phrase in (
        "proprietary",
        "no general license granted",
        "active r&d",
        "backend product alpha",
        "real-user validation",
        "commercial validation",
    ):
        assert phrase in normalized, f"Missing maturity boundary phrase: {phrase}"
    assert "incomplete" in normalized
    assert "source-available" not in normalized, "README must stay consistent with the proprietary LICENSE"


def test_governed_execution_claim_boundary(readme_text: str) -> None:
    """G1B closeout: implemented core exists; coverage/qualification remain open."""
    assert "Governed Execution" in readme_text
    normalized = _claim_norm(readme_text)
    assert "implemented core - coverage / qualification ongoing" in normalized
    assert "complete platform-wide governance and production qualification not established" in normalized
    lower = readme_text.lower()
    assert "production ready" not in lower
    assert "fully implemented" not in lower


def test_token_optimization_claim_boundary(readme_text: str) -> None:
    for phrase in (
        "PARTIAL",
        "production-proven savings",
    ):
        assert phrase in readme_text, f"Missing Token Optimization boundary: {phrase}"

    lower = readme_text.lower()
    claim = _claim_norm(readme_text)
    assert "universal savings and production-proven savings not established" in claim

    for phrase in _FORBIDDEN_SAVINGS_PHRASES:
        if phrase in lower:
            idx = lower.index(phrase)
            context = lower[max(0, idx - 160) : idx + len(phrase) + 40]
            assert (
                "not claimed" in context
                or "not complete" in context
                or "not established" in context
                or "not currently" in context
                or "incomplete" in context
            ), f"Forbidden phrase {phrase!r} used positively"

    assert not _FORBIDDEN_SAVINGS_PATTERN.search(readme_text)
    assert not _PERCENT_PATTERN.search(readme_text), "Numeric savings percentage found in README"


def test_lkw_proof_boundary(readme_text: str) -> None:
    """PX-12 claim boundary: indexed proofs are bounded; mixed indexed+live Hybrid Ask is not claimed."""
    lower = _norm(readme_text)
    assert "hybrid ask" in lower
    assert "indexed ask v1, not hybrid ask" in lower
    assert "hybrid ask combining indexed and authorized live evidence is outside this proof's scope" in lower
    assert "bounded proof" in lower
    assert "not a claim about every platform path" in lower
    assert "not external saas validation" in lower


def test_proof_dashboard_route(readme_text: str) -> None:
    """Proof-path CLI details live outside the product-first README; dashboard must remain linked."""
    assert "PROOFS.md" in readme_text
    assert "applications/local_workspace_application/docs/proof/LKW_PLATFORM_PROOF.md" in readme_text


def test_relative_links(readme_text: str) -> None:
    for _label, target in _MD_LINK.findall(readme_text):
        if target.startswith(("http://", "https://", "mailto:")):
            continue
        if target.startswith("#"):
            continue
        clean = target.split("#", 1)[0].strip()
        if not clean:
            continue
        if clean.startswith("http"):
            continue
        resolved = (REPO_ROOT / clean).resolve()
        assert resolved.exists(), f"Broken relative link target: {target}"


def test_quick_start_anchor(readme_text: str) -> None:
    """Compatibility anchors survive and every in-page link resolves to an anchor or heading slug."""
    assert "## Explore and evaluate" in readme_text
    assert "applications/local_workspace_application/docs/product/QUICKSTART.md" in readme_text
    targets = _readme_anchor_targets(readme_text)
    for anchor in _COMPATIBILITY_ANCHORS:
        assert anchor in targets, f"Missing compatibility anchor (explicit id or heading slug): {anchor}"
    for _label, target in _MD_LINK.findall(readme_text):
        if target.startswith("#"):
            assert target[1:] in targets, f"Unresolved in-page anchor: {target}"


def test_public_architecture_sync() -> None:
    text = PUBLIC_ARCHITECTURE_PATH.read_text(encoding="utf-8")
    assert "PX-2" in text
    assert "product-first" in text.lower()
    assert "real product screenshots remain deferred" in text.lower()
    assert "controlled multi-visual" in text.lower()
    assert "docs/project/assets/public/readme/" in text


_DXA04_BANNER_LIGHT = "docs/project/assets/public/readme/intergrax-banner-light.svg"
_DXA04_BANNER_DARK = "docs/project/assets/public/readme/intergrax-banner-dark.svg"
_DXA04_LAYER_LIGHT = "docs/project/assets/public/readme/intergrax-operating-layer-light.svg"
_DXA04_LAYER_DARK = "docs/project/assets/public/readme/intergrax-operating-layer-dark.svg"
_DXA04_LAYER_FULLSIZE = "docs/project/assets/public/readme/fullsize/intergrax-operating-layer.md"


def test_dxa04_banner_and_operating_layer_assets_remain_valid(readme_text: str) -> None:
    """DXA-04 SVG assets stay safe and previewable; R3 keeps the responsibility model as text."""
    for ref in (_DXA04_BANNER_LIGHT, _DXA04_BANNER_DARK, _DXA04_LAYER_LIGHT, _DXA04_LAYER_DARK):
        path = REPO_ROOT / ref
        assert path.is_file(), f"Missing DXA-04 SVG: {ref}"
        violations = _collect_svg_violations(_parse_svg(path))
        assert not violations, f"{path.name}: {violations}"
    assert (REPO_ROOT / _DXA04_LAYER_FULLSIZE).is_file()
    responsibility = _norm(_section_slice(readme_text, "## Responsibility model", '<a id="platform-capabilities">'))
    assert "not a mandatory execution sequence" in responsibility
    for owner in ("specialized product application", "intergrax", "model / agent", "evidence / provenance"):
        assert owner in responsibility


def test_explore_and_evaluate_is_read_only_and_honest(readme_text: str) -> None:
    """No qualified Quick Start is claimed; historical runs are labelled; running stays permission-gated."""
    raw_section = _section_slice(readme_text, "## Explore and evaluate", "\n---\n")
    section = _norm(raw_section)
    assert "there is no qualified quick start for intergrax today" in section
    assert "written permission" in section
    assert "historical evidence, not a qualified intergrax quick start" in section
    assert "lkw_quickstart_result=pass" not in raw_section.lower()
    for route in (
        "docs/project/proofs/PROOF_LIBRARY.md",
        "docs/project/proofs/PROOFS.md",
        "#north-star-autonomous-organization",
        "docs/project/architecture/ARCHITECTURE_OVERVIEW.md",
        "#bring-a-real-enterprise-ai-challenge",
    ):
        assert route in raw_section, f"Read-only evaluation route missing: {route}"


def test_dxa04_scenarios_overview_payload_stays_reduced() -> None:
    """DXA-04: the README scenario overview PNGs stay well below the pre-optimisation ~1.4-1.5 MB each."""
    for theme in ("light", "dark"):
        path = README_STRATEGIC_ASSETS_DIR / f"intergrax-scenarios-overview-{theme}.png"
        assert path.stat().st_size <= 800_000, f"{path.name} is {path.stat().st_size} bytes"
