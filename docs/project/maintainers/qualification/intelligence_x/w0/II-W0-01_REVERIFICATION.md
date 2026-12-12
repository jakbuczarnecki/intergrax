# II-W0-01 re-verification at the candidate baseline (IIS-W0-01)

Specification: `docs/project/maintainers/delivery-specifications/INTERGRAX_INTELLIGENCE_DELIVERY_SPECIFICATION.md` (task block IIS-W0-01; C-DOC / V-DOC).

This record re-verifies the documentary closure of II-W0-01 (OD-II-W0-A-CLOSURE-01, formal G6 `II-W0-A-FORMAL-G6-01`). It does not redo the work and does not change any closure, gate or qualification status (Operator-reserved).

## 1. Candidate identity

- Baseline: `origin/development` = `b0350ca2f78afe7fef0cf917f027e4444097c254`.
- Accepted document: `docs/project/maintainers/qualification/intelligence_x/w0/II-W0-01_LAYER_TIER_BOUNDARIES.md`.
- Accepted blob (register): `a16bd1c7718ae2e9ddd2d5becb77dc8d62335dd6`.
- Current blob at baseline (`git rev-parse HEAD:<path>`): `a16bd1c7718ae2e9ddd2d5becb77dc8d62335dd6`.
- Delta: none (identical blob). Last commits touching the file: `a6e3a6e63` (integration), `3a3bfcb70` (implementation).

## 2. Procedure and results

| # | Command | Exit | Result |
|---|---------|------|--------|
| 1 | `git rev-parse HEAD:docs/project/maintainers/qualification/intelligence_x/w0/II-W0-01_LAYER_TIER_BOUNDARIES.md` | 0 | blob equals accepted blob |
| 2 | `uv run python scripts/maintenance/check_agents_no_tier3_imports.py` | 0 | `agents tier-3 import audit: OK` |
| 3 | `uv run python scripts/maintenance/check_intergrax_no_applications_imports.py` | 0 | `intergrax tier-3 applications import audit: OK` |
| 4 | `uv run python scripts/check_no_upward_application_imports.py` | 0 | `no upward application imports: OK` |
| 5 | `grep -rnE "^\s*(from\|import) agents(\.\|\s\|$)" intergrax --include=*.py` | 0 (no output) | 0 hits: intergrax/ does not import agents/ |
| 6 | `grep -rnE "^\s*(from\|import) applications" agents intergrax --include=*.py` | 0 (no output) | 0 hits: no import of applications/ from agents/ or intergrax/ |
| 7 | `test -f` on the four cited documents; `git rev-parse HEAD:<path>` | 0 | all exist (below) |
| 8 | `ls intergrax/intelligence` | 2 | directory absent (no Intelligence monolith) |

Cited documents (all present). The two blobs the accepted matrix pins also still match:

- `docs/project/capabilities/architecture/INTEGRAX_INTELLIGENCE.md` blob `c89c4ccb9e253108de70b126c62c1c206063ab83` (matches matrix).
- `docs/project/architecture/UNIFIED_EXECUTION_ARCHITECTURE.md` blob `dc99950e58d77e48fa390527909b13c50ec8632d` (matches matrix, UEA-INV-007 row).
- `docs/project/architecture/UNIFIED_EXECUTION_RUNTIME.md` blob `29ae0603ab57af6c419a76f015840135b02eda67`.
- `docs/project/technical/guides/SYSTEM_INVARIANTS.md` blob `d9187df3c3208f88d1bffd90606f546aa1326053`.

No repository link checker for markdown exists under `scripts/`; path existence was checked by step 7.

## 3. Oracle results

- Positive oracle (every layer relationship has a legal direction; Execution keeps sole admission authority): the accepted document is unchanged and its pinned sources are unchanged; the physical import direction (Tier-0 <- Tier-1 <- Tier-2 <- Tier-3, no upward import) holds in the current tree (steps 2-6). PASS.
- Negative oracle:
  - Physical tier insertion: none; no Tier-4 or `intergrax/intelligence/` package (step 8). PASS.
  - Reverse import: none (steps 2-6). PASS.
  - Second execution root: no change to the accepted architecture sources; a runtime proof of the single Execution root is out of scope of this documentary re-verification and is carried below. PASS (documentary).

## 4. Carried accepted limitations (all non-blocking, source: `II-W0-A_CLOSURE_MATRIX.md`)

- F-W0A-43: premature older-candidate publication; resolved with history preserved (corrective publication `a6e3a6e631d1e72aaeb779a189fa331fc5542938`).
- F-W0A-44: itemized evidence limitations (BOM/CRLF exports, workspace preservation not independently proven, historical Q07 at `a6e3a6e` 1894/45/1w); partially resolved.
- F-W0A-45: historical non-reconstructable qualification-binding limitation.
- F-W0A-46, F-W0A-47: resolved through immutable Git reconstruction.
- F-W0A-48: resolved through subsequent independent checks.

## 5. Deferred runtime duties (X-22)

The documentary closure carries no runtime tier test. Runtime and executable verification of the tier boundaries, the sole admission authority and the single Execution root are deferred to IIS-W1-04 and IIS-W4-04 (X-22). Nothing in this record claims them as satisfied.

## 6. Limitations of this re-verification

Import checks are static; they do not prove runtime admission behavior. The register row was not edited. No status cell, gate or qualification status was changed.

## 7. Independent review: PENDING

A party other than the producer of this record must review it. No review result is claimed here.
