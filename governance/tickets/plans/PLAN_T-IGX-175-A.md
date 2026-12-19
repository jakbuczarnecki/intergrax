# PLAN T-IGX-175-A - DXA-04 Visual Experience

Base: `development` @ 18395fe3623acca32662d73ce197e2475691acda. Branch: `igx/t-igx-175-a-dxa-04`.
Delivers DXA-04 of the Developer Experience & Adoption Master Roadmap v1.0. DXA-05 is not started.

## Design

1. Opening: compact light/dark logo banner after the `# Intergrax` heading (SVG, 320 px wide). Headline and value
   proposition unchanged. No architecture diagram before Quick Start.
2. Quick Start: heading and first command stay in the first 40 source lines. Written-permission requirement shown as
   an alert, prerequisites on one line, numbered steps, commands unchanged. The expected markers are shown as a code
   block labelled documented historical execution evidence (not a new run, no new OS qualification).
3. One compact conceptual visual after Quick Start (SVG light/dark, marked "Conceptual"): application/domain
   responsibility versus Intergrax enforcement (policy, authority, evidence, recovery) over models, tools, knowledge
   and connected resources. Clickable full-size preview page.
4. Hierarchy: shorter "See Intergrax in action" row, "Current status" as a three-column table (stage, evidence, not
   established). All sections, order and compatibility anchors kept; the old long README is not restored.
5. Payload: the two scenario-overview PNGs are re-encoded in place (same path, same 1672x941, palette PNG).
6. Tests: the README contract test fence count and picture count follow the design; three DXA-04 tests are added.
   No assertion is weakened.
7. Roadmap: DXA-04 row and a status note with the evidence. DXA-01 stays PARTIAL, DXA-02 stays COMPLETE.

No fabricated screenshots, recordings, dashboards or videos (DXA-09, DXA-11).

## Write set (exact)

- `README.md`
- `docs/project/assets/public/readme/intergrax-banner-light.svg`, `intergrax-banner-dark.svg`
- `docs/project/assets/public/readme/intergrax-operating-layer-light.svg`, `intergrax-operating-layer-dark.svg`
- `docs/project/assets/public/readme/fullsize/intergrax-operating-layer.md`
- `docs/project/assets/public/readme/intergrax-scenarios-overview-light.png`, `intergrax-scenarios-overview-dark.png`
- `tests/unit/docs/test_public_readme_contract.py`
- `docs/project/maintainers/plans/DEVELOPER_EXPERIENCE_AND_ADOPTION_ROADMAP.md`
- `governance/tickets/T-IGX-175-A.md`, this plan

## Tests

- `uv run pytest tests/unit/docs` compared with the base failing set (36 failures at base; 0 new allowed).
- `git -c core.whitespace=cr-at-eol diff --check origin/development...HEAD`.
- Local render check of the README at ~375 px and desktop width, light and dark; image inventory.

## Out of scope

LICENSE, product code, CI, governance policy, agent configuration, repository settings, DXA-05..DXA-13, persisting
the DXA-03 review into T-IGX-159-A (separate authorised closeout), merge (root README: Operator).
