# II-W0-01 re-verification at the candidate baseline (IIS-W0-01)

Specification: `docs/project/maintainers/delivery-specifications/INTERGRAX_INTELLIGENCE_DELIVERY_SPECIFICATION.md` (task block IIS-W0-01; C-DOC / V-DOC).

This record re-verifies the documentary closure of II-W0-01 (OD-II-W0-A-CLOSURE-01, formal G6 `II-W0-A-FORMAL-G6-01`). It does not redo the work and does not change any closure, gate or qualification status (Operator-reserved).

## 1. Candidate identity

- Baseline: `origin/development` = `b0350ca2f78afe7fef0cf917f027e4444097c254`.
- Reviewed HEAD: the commands in section 2 ran on the record branch at `43e033d504f63205092da286d90149d9afebeb07`, whose only change over the baseline is this record (parent `b0350ca2f`); the checked tree is therefore the baseline tree. The PR head `a5ff9a3db22d4fb6a6d85cabbf9b596f53b0cc16` differs from the baseline `b0350ca2f` only by this record (orchestrator check: `git diff --stat b0350ca2f a5ff9a3` shows only this file changed), so the checked tree equals the baseline tree.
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
| 7 | `test -f` on all five pinned files; `git rev-parse HEAD:<path>` | 0 | all five exist (below) |
| 8 | `ls intergrax/intelligence` | 2 | directory absent (no Intelligence monolith) |

Pinned documents (all five present; step 7 ran `test -f` on each path, the Master Plan included, exit 0 for all). The source table of the accepted matrix (lines 15-19) pins five blobs, four of which are cited by documents the matrix rows rely on, the fifth being the Master Plan. Current blob against pinned blob:

| Document | Pinned (accepted) blob | Current blob | Status |
|----------|------------------------|--------------|--------|
| `docs/project/capabilities/architecture/INTEGRAX_INTELLIGENCE.md` | `c89c4ccb9e253108de70b126c62c1c206063ab83` | `c89c4ccb9e253108de70b126c62c1c206063ab83` | match |
| `docs/project/architecture/UNIFIED_EXECUTION_ARCHITECTURE.md` | `dc99950e58d77e48fa390527909b13c50ec8632d` | `dc99950e58d77e48fa390527909b13c50ec8632d` | match |
| `docs/project/architecture/UNIFIED_EXECUTION_RUNTIME.md` | `cb8a28d2ae8ec38b202cc906c55d3b6012681a9d` | `29ae0603ab57af6c419a76f015840135b02eda67` | DRIFT |
| `docs/project/technical/guides/SYSTEM_INVARIANTS.md` | `e45b9a3efaebc03f7eda332032e9b9fadd44b099` | `d9187df3c3208f88d1bffd90606f546aa1326053` | DRIFT |
| `governance/tickets/plans/INTELLIGENCE-X-MASTER-PLAN.md` (source table only, no tier row) | `ce7d248cd43fe2dace182fb6eedf7cdc65b82622` | `03ed43dc12f3c6d1a73e97f6ef26178f50cfd841` | DRIFT |

Drift analysis (`git diff <pinned> <current>` on the blobs):

- `UNIFIED_EXECUTION_RUNTIME.md`: the raw diff is 1091 lines changed only because the pinned blob has CRLF line endings and the current blob has LF. With whitespace ignored (`-w`, `--ignore-space-at-eol`) two lines differ. (a) Line 2: the Intelligence adoption banner changed from "PROPOSED" to "architecture ratified under OD-INTELLIGENCE-01; runtime qualification not established"; the sentence that adoption goes through canonical admission, lifecycle, checkpoint and child execution mechanisms, with no parallel runtime or scheduler, is unchanged. (b) Two "Go deeper" links to `AgentEngine` and `UAEP` were retargeted to `intergrax/runtime/nexus/...`. The execution and admission authority model (UER owns Run/Attempt lifecycle; Governance decides and UER enforces consequences; "Causal admission"; UEA wins on conflict, line 9) is untouched. The matrix cites this document only in its source table, not in a tier row. Still consistent.
- `SYSTEM_INVARIANTS.md`: the diff touches two bullets in the additive Operator-decision notes (around line 349): the SYS-INV-01 note now says the twelve former `intergrax/runtime` imports of `intergrax.applications` were to be fixed by inversion and that at `f717a5ad7` none remain, and the SYS-INV-10 note records that the Tier-3 resolver delegates to the Tier-1 resolver. The SYS-INV-01 invariant row (line 282, "`intergrax` never imports `agents` or `applications`", guard `check_intergrax_no_applications_imports.py`) is unchanged, so the matrix Tier-0 row (accepted line 52) is still supported. Still consistent.
- `INTELLIGENCE-X-MASTER-PLAN.md` (a fifth pin, found while checking the table; not one of the four blobs of the finding): status moved from pending ratification to "RATIFIED ... (OD-INTELLIGENCE-01)", plus a paragraph on gate opening authority and a non-structural note. No tier, layer or admission statement changes; no matrix tier row cites it. Still consistent.

No repository link checker for markdown exists under `scripts/`; path existence was checked by step 7.

## 3. Oracle results

- Positive oracle (every layer relationship has a legal direction; Execution keeps sole admission authority): the accepted document is unchanged; its pinned sources are unchanged (INTEGRAX_INTELLIGENCE.md, UNIFIED_EXECUTION_ARCHITECTURE.md) or changed but still consistent per section 2 (UNIFIED_EXECUTION_RUNTIME.md, SYSTEM_INVARIANTS.md, and the Master Plan in the source table); the physical import direction (Tier-0 <- Tier-1 <- Tier-2 <- Tier-3, no upward import) holds in the current tree (steps 2-6). PASS.
- Negative oracle:
  - Physical tier insertion: none; no Tier-4 or `intergrax/intelligence/` package (step 8). PASS.
  - Reverse import: none (steps 2-6). PASS.
  - Second execution root: `INTEGRAX_INTELLIGENCE.md` and `UNIFIED_EXECUTION_ARCHITECTURE.md` are unchanged; the drifted sources (`UNIFIED_EXECUTION_RUNTIME.md`, `SYSTEM_INVARIANTS.md`, the Master Plan) are still consistent per section 2; a runtime proof of the single Execution root is out of scope of this documentary re-verification and is carried below. PASS (documentary).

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
