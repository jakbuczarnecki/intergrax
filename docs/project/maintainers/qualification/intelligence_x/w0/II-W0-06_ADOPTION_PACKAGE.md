# II-W0-06 adoption package (rebased on development @ 6e6a287)

**Status:** `PROPOSED` / `NOT_ADOPTED`. This record adopts nothing. It prepares the decisions the authorized owners ratify. Companion record: [`II-W0-06_PROPOSED_AMENDMENTS.md`](II-W0-06_PROPOSED_AMENDMENTS.md) (exact diffs, none applied).

**Specification:** `docs/project/maintainers/delivery-specifications/INTERGRAX_INTELLIGENCE_DELIVERY_SPECIFICATION.md`, item IIS-W0-06 (sole scope).
**Authorization:** the Operator's order of 2026-12-13 (execute IIS-W0-06 without waiting for ARCH-FREEZE closure). The spec agrees: actual AF/EC satisfaction is not required to approve the definition. No mandate, ticket lifecycle, plan-digest approval or Ref validator is used or restored (governance after PR #1345).
**Base:** `development` @ `6e6a287918967db8ba4bd6a10e793804f544fbcd` (IIS-W0-05 closed, OD-II-W0-05-G6-CLOSURE-01).
**Supersedes for rebase purposes:** pins and statuses in [`II-W0-06_DEPENDENCY_ADOPTION_PROPOSAL.md`](II-W0-06_DEPENDENCY_ADOPTION_PROPOSAL.md) and [`II-W0-06_PREPARATION_ANNEX.md`](II-W0-06_PREPARATION_ANNEX.md) (both kept unchanged as history; where they disagree with this record on a pin, this record wins).

## 0. Four states that stay separate

| State | Meaning | This package |
|---|---|---|
| S1 | Approved **definition** of the Foundation binding | Prepared here; ratified by the owners in section 7 |
| Adoption | Formal II-W0-06 adoption of the dependency amendments | Prepared here; not executed |
| S2 | Actual satisfaction of each criterion against exact evidence, after ARCH-FREEZE closure | Not claimed. Every evidence cell below is `EVIDENCE_PENDING` |
| S3 | Gate use (`GATE-II-ENTRY`) after `FOUNDATION-ACCEPTED` (II-W0-07, Operator, after AF closure) | Not claimed and not a prerequisite of this item |

## 1. Gap analysis

Method: every pin of the earlier proposal (`9584309d9331`, status `PROPOSED_PENDING_OPERATOR_AND_AFFECTED_OWNER_ACCEPTANCE`), the annex (DRAFT at old HEAD `33c9ce07`) and `PLAN_T-IGX-079-F.md` was re-resolved with `git rev-parse HEAD:<path>` and `sha256sum` at the base above.

### 1.1 Still valid

| Item | Why it holds |
|---|---|
| Resolutions R4-R11 of `T-IGX-079-F` (2026-12-04) | Substance (additive gate, scoped acceptance, C01-C25 classes, SEF scoped consumption, II-FIND-11 contract, II-FIND-12 wording) is not contradicted by any later source. They were given on pre-rebase texts and by one person holding every role, so section 7 asks for re-ratification on the rebased texts |
| Plan digest `c89c189c543164a4270392d86386fb39ff552fb0b4af1d0af21673d20a7086f0` | Re-computed: `sha256sum governance/tickets/plans/PLAN_T-IGX-079-F.md` equals it (blob `ab8227f3756f`). Historical only: the digest approval regime ended with PR #1345 (`scripts/governance/plan_digest.py` was removed there) |
| Master plan `INTELLIGENCE-X-MASTER-PLAN.md` blob `03ed43dc12f3` | Unchanged since the annex. Section 4.1, 4.2, line 432 (II-W0-06), section 12 procedural graph are the sources used here |
| RM499 entry map `cfff60abd317` (46 `RM499-*` rows, 41 `OPEN`, 5 `EVIDENCED`) | Unchanged |
| C01-C25 classes of proposal 6.3 (10 REQUIRED, 12 SCOPED, 2 INHERITED, 1 NO_ADDITIONAL_GATE) | Re-read mechanically; counts and ID sets unchanged |
| Finite SCOPED manifest (proposal 6.4: 12 criteria, 346 included unique obligations, 1197 conservative pending, 1782 membership, 239 duplicates; JSON block sha256 `120267ce9d82eec9ce4eae0eac1439925a12c90d9101f83a3d28dbfbc31647af`) | All 11 `source_bindings` blobs still resolve to the pinned blobs at the base (checked). The manifest stays the SCOPED inventory by reference; it is not copied here |
| `T-IGX-070-C.md` blob `5bcbbb85ef42` (II-FIND-11) | Unchanged; the digest mismatch `5b15f41e` vs `7c039ad2` is still open |
| OD-SEF-02 Option 3 (SEF-X parallel to SCENARIO-READINESS-X), Option 4 not authorized | Unchanged in the SEF decision register |
| HO-2 / CON-N-01 human-submit contract; OD-SEF-R2 pending | Unchanged (master plan section 4, line 102) |
| No INTELLIGENCE-X stage in the global roadmap; no edge INTELLIGENCE-X to ARCH-FREEZE or SCENARIO-GATE | Re-checked: the roadmap parse finds no such row, and the before graph has no such node |

### 1.2 Stale (corrected in this package)

| # | Stale item | Was | Is now | Consequence |
|---|---|---|---|---|
| GAP-01 | Global roadmap pin | `804a0c64` (proposal), `58935c06` (annex) | `450c54a22b19` | All quantifier sites re-located (section 3.2). Set Q (stage rows above `ARCH-FREEZE`) is recomputed by parsing: 161 rows, of which 35 are labelled `REJECTED` or `SUPERSEDED` (lineage rows, excluded from the mandatory set) and 126 are mandatory (annex: 159 rows; the earlier session count mixed labels). The listing is committed as [`II-W0-06_set_Q.tsv`](II-W0-06_set_Q.tsv) |
| GAP-02 | MEP-AF2 pin | `4a58e89a` / `25e9b650` | `c6c7034c988b` | Re-pinned in section 5.2 |
| GAP-03 | AF node ledger pin | `ba3b5816` / `42fae6d3` | `955f8b40e4a4` | Re-pinned |
| GAP-04 | EQO closure matrix pin | `cdca8296` | `aa51b849dfca` | Re-pinned; per-row statuses are not copied (status is not satisfaction) |
| GAP-05 | C01-C25 source | uncommitted Cursor plan path `C:\Users\XPS\.cursor\plans\eqo_closure_master_7499b85e.plan.md` (SHA-256 `a7b0c49d3bdd...`) | repo file `ENTERPRISE_CAMPAIGN_CLOSURE_CRITERIA.md` blob `e60b65b1dd54`, which records that same SHA-256 as its provenance | The binding now cites a committed source. The Cursor path is dropped |
| GAP-06 | Master plan pin in the proposal | `ce7d248c` | `03ed43dc12f3` | Proposal claim `SOURCE_DRIFT: none` is false at the base; the annex already noted the drift |
| GAP-07 | Plan self-pin in the proposal | blob `88cfdf51`, digest `23a1c98d` | blob `ab8227f3756f`, digest `c89c189c...` | Superseded by the approved plan |
| GAP-08 | `T-IGX-079-F.md` pin | `1961188d` (annex) | `fe5fa60758fd` | Ticket drifted after the annex; R4-R11 text re-read, unchanged in substance |
| GAP-09 | Proposal section 9 shows `PLAN_PENDING` / `PENDING` rows | pending | Register row II-W0-06: `plan_approved`, adoption not executed, open; the ticket records R4-R11 accepted | Section 7 replaces the proposal's decision matrix 9.5 |
| GAP-10 | `PLAN_T-IGX-079-F.md` steps Q01-Q03, Q09 and lifecycle (`plan_pending`, `Approved:`) | depend on validators and the lifecycle removed in PR #1345 | no such mechanism exists | The plan's documentary intent is kept; its execution path is replaced by this package plus owner ratification recorded in the PR or an owner record. The plan is not edited |
| GAP-11 | SFX roadmap model | SFX-P5+, `SFX-Wn`, R2 `R2-Wn-nn`, handoff section 5 | canonical `SCENARIO_FACTORY_ROADMAP.md` (blob `43de946b31f2`, ACCEPTED, 38 outcome units `SFX-U01..SFX-U38`); R1/R2 IDs are historical, mapped by each unit's `Historical` row; the master plan is superseded for SFX source of truth by `OD-SFX-ROADMAP-ACCEPTANCE` | The overlay is re-expressed in units (section 3.5). "SFX-P5+" equals the 37 units whose `External gate` contains `GATE-SFX-ENTRY` (all but SFX-U38) |
| GAP-12 | Fast-start wording | packet 4 item 4 says READINESS starts "the sole mandatory predecessor of SCENARIO-GATE ... in parallel with SEF-X W1 and SFX-W3" | unchanged text; `SFX-W3` has no meaning in the unit model | II-FIND-12 amendment must also re-point or annotate `SFX-W3` (section 3.6) |
| GAP-13 | SFX master plan blob | `41650185` | unchanged, but no longer the SFX source of truth (SFX source register 2.3, L2 bindings still point to it) | Edits belong to the units and the register, not to the master plan (digest binding stays verifiable) |
| GAP-14 | Old DAG numbers (annex: 274 nodes/702 edges, then 402/988) | session artifacts, scripts untracked | Re-derived here from the sources: 280/783 before, 305/848 after; script and result are committed (section 5) | The annex numbers are not reused |
| GAP-15 | Proposal 6.4 manifest ownership | open | The manifest is intact (section 1.1, SCOPED manifest row); what is stale is its Cursor-path cross-reference | Re-pinned via GAP-05 |

### 1.3 Findings introduced by the rebase (decisions needed, not assumed)

| ID | Finding | Owner |
|---|---|---|
| F-1 | Three units mix pre-P5 historical items with later ones: SFX-U01 (`P2-02`, `P5-01..04`, `R2-W3-01`), SFX-U28 (`P4-A01`, `P4-A02`, `P4-B01`, `P4-B02`, `P10-08`) and SFX-U32 (`P3-02`, `P12-04`, `R2-W7-04`). The gate cannot be applied below unit level: either each whole unit takes the additive gate (this package), or the SFX owner splits it | SFX owner |
| F-2 | 11 units carry `GATE-SEF-CONSUME` as well. The additive gate applies to them as a third external gate; the SEF scoped-consumption rule is a separate edge | SFX + SEF owners |
| F-3 | The SEF master plan names `C-SEF-01` where the cross-program record names `C-SEF-01..03`. The tension is not resolved by this package | SEF owner |
| F-4 | Whether `SEF-X` belongs to the "all mandatory rows above" set of `SCENARIO-GATE` is not explicit in the row text (the row lists DIST-SCALE-X, EVOL-X, ARCH-FREEZE, SCENARIO-READINESS-X, DUP-X, ROADMAP-REPLAY-X, ENT-AUDIT-X). The DAG check keeps it as a predecessor (conservative) | Roadmap owner |
| F-5 | Placement of the new `INTELLIGENCE-X` row: a row positioned above `SCENARIO-GATE` would be swept into SCENARIO-GATE's "all mandatory rows above" quantifier and the roadmap's `ARCH-FREEZE` "all mandatory stages" quantifier. The overlay therefore names explicit exclusions and proposes the row after `SCENARIO-GATE` | Roadmap owner |

## 2. Foundation binding (section 4.1)

Proposed `SCOPED_FOUNDATION_ACCEPTANCE` (R5). Definition-level only (S1). No criterion is declared satisfied: `Pending evidence status` is the S2 state. A row's verdict is the proposed classification, not a result.

Common fields for every row: `Authority` = the owner named in the row; `Non-grants` = status is not satisfaction, no inferred acceptance, no use of this table as `FOUNDATION-ACCEPTED`.

### 2.1 RM499 mandatory criteria (46 rows, ARCH-FREEZE owner)

All 46 rows are preserved with their AF mandatory predicates. Path B live-scoped `OPEN` allowances on applicable rows are preserved. The map status column is the recorded planning status (41 `OPEN`, 5 `EVIDENCED`), not certification.

| ID | Owner | Source (blob) | Scope: roadmap condition (abridged) | Accepted limitations | Required verdict | Evidence locator | Pending evidence status |
|---|---|---|---|---|---|---|---|
| RM499-P1 | ARCH-FREEZE owner | `RM499_ENTRY_MAP.md` @ `cfff60abd317` | after MCP-SERVER-X = CLOSED and PDC-X = CLOSED (requires EBH-7, EVOL-X, ENT-AUDIT-X = CLOSED, MCP-SERVER-X = CLOSED, and PDC-X = CLOSED) | Path B live-scoped `OPEN` only where the roadmap wording grants it; map note: Composite: open while any of its five stages is open; today that is EBH-7. | PASS of the quoted condition at the freeze SHA with independent exact-SHA evidence (closing: same as RM499-M18); map status `OPEN` is not satisfaction | map row `RM499-P1` | EVIDENCE_PENDING (S2) |
| RM499-P2 | ARCH-FREEZE owner | `RM499_ENTRY_MAP.md` @ `cfff60abd317` | ARCH-FREEZE cannot close while any applicable FRZ-TEN-* criterion remains OPEN or BLOCKED. Allowed final tenant criterion states: PASS or N/A — WIT... | Path B live-scoped `OPEN` only where the roadmap wording grants it; map note: The literal state (no TEN row OPEN or BLOCKED) holds in the checklist today; the map keeps the row OPEN bec... | PASS of the quoted condition at the freeze SHA with independent exact-SHA evidence (closing: T-B7-TEN-REVAL; PT-Q07; PT-Q04; T-AF2-RW-TENANT (+ PT-WF)); map status `OPEN` is not satisfaction | map row `RM499-P2` | EVIDENCE_PENDING (S2) |
| RM499-M01 | ARCH-FREEZE owner | `RM499_ENTRY_MAP.md` @ `cfff60abd317` | mandatory roadmap OPEN = 0 and BLOCKED = 0 except PROD-Q may remain OPEN/BLOCKED solely for the live-integration qualification slice (§2.0.3) | Path B live-scoped `OPEN` only where the roadmap wording grants it; map note: Observations O-1, O-2 and O-7 apply: no plan node is assigned to the two READY FOR AUDIT rows; 20 REJECTED... | PASS of the quoted condition at the freeze SHA with independent exact-SHA evidence (closing: L401 and L410: see section 3. L499-L503: see section 5 (i...); map status `OPEN` is not satisfaction | map row `RM499-M01` | EVIDENCE_PENDING (S2) |
| RM499-M02 | ARCH-FREEZE owner | `RM499_ENTRY_MAP.md` @ `cfff60abd317` | freeze checklist architecture-scoped criteria: OPEN = 0 and BLOCKED = 0 (live-scoped FRZ-PRD-* and live portions of FRZ-SEC-04 per checklist Path B... | Path B live-scoped `OPEN` only where the roadmap wording grants it; map note: The two live rows stay OPEN under the allowed exception (DP-34/35). An N/A — WITH EVIDENCE state needs an e... | PASS of the quoted condition at the freeze SHA with independent exact-SHA evidence (closing: T-B7-PROMOTE-BND, -OWN, -CTR, -TYP, -PLG, -RPL, -OBS, -SE...); map status `OPEN` is not satisfaction | map row `RM499-M02` | EVIDENCE_PENDING (S2) |
| RM499-M03 | ARCH-FREEZE owner | `RM499_ENTRY_MAP.md` @ `cfff60abd317` | unresolved architecture debt inside frozen scope = 0 | Path B live-scoped `OPEN` only where the roadmap wording grants it; map note: — | PASS of the quoted condition at the freeze SHA with independent exact-SHA evidence (closing: PT-D02; PT-R01; PT-R02; PT-R03; EDER; the RW train (see F...); map status `OPEN` is not satisfaction | map row `RM499-M03` | EVIDENCE_PENDING (S2) |
| RM499-M04 | ARCH-FREEZE owner | `RM499_ENTRY_MAP.md` @ `cfff60abd317` | unresolved Harness invariant = 0 | Path B live-scoped `OPEN` only where the roadmap wording grants it; map note: Diagnostic only: gate runs of harness_01 (41 passed) in the S1 and B-1 inputs; see section 7. | PASS of the quoted condition at the freeze SHA with independent exact-SHA evidence (closing: T-AF2-REQUAL-HIST-PASS (HRN); PT-Q12; PT-Q13); map status `OPEN` is not satisfaction | map row `RM499-M04` | EVIDENCE_PENDING (S2) |
| RM499-M05 | ARCH-FREEZE owner | `RM499_ENTRY_MAP.md` @ `cfff60abd317` | unresolved Top-Tier frozen-scope gap = 0 | Path B live-scoped `OPEN` only where the roadmap wording grants it; map note: — | PASS of the quoted condition at the freeze SHA with independent exact-SHA evidence (closing: T-AF2-REQUAL-HIST-PASS (HRN); PT-Q12; PT-Q13); map status `OPEN` is not satisfaction | map row `RM499-M05` | EVIDENCE_PENDING (S2) |
| RM499-M06 | ARCH-FREEZE owner | `RM499_ENTRY_MAP.md` @ `cfff60abd317` | failing mandatory architecture gate = 0 | Path B live-scoped `OPEN` only where the roadmap wording grants it; map note: — | PASS of the quoted condition at the freeze SHA with independent exact-SHA evidence (closing: PT-WA; PT-G01; PT-S06; T-AF2-RED-CLASSES; PT-Q03; PT-Q13); map status `OPEN` is not satisfaction | map row `RM499-M06` | EVIDENCE_PENDING (S2) |
| RM499-M07 | ARCH-FREEZE owner | `RM499_ENTRY_MAP.md` @ `cfff60abd317` | docs/code semantic discrepancy = 0 | Path B live-scoped `OPEN` only where the roadmap wording grants it; map note: — | PASS of the quoted condition at the freeze SHA with independent exact-SHA evidence (closing: PT-D01; PT-D05; PT-D06; PT-D07; PT-D12; PT-D09; PT-D10; P...); map status `OPEN` is not satisfaction | map row `RM499-M07` | EVIDENCE_PENDING (S2) |
| RM499-M08 | ARCH-FREEZE owner | `RM499_ENTRY_MAP.md` @ `cfff60abd317` | unversioned frozen public contract = 0 | Path B live-scoped `OPEN` only where the roadmap wording grants it; map note: — | PASS of the quoted condition at the freeze SHA with independent exact-SHA evidence (closing: T-AF2-MANIFESTS; T-AF2-RW-RUNTIME; PT-G02; T-B7-PROMOTE-CTR); map status `OPEN` is not satisfaction | map row `RM499-M08` | EVIDENCE_PENDING (S2) |
| RM499-M09 | ARCH-FREEZE owner | `RM499_ENTRY_MAP.md` @ `cfff60abd317` | unclassified compatibility seam = 0 | Path B live-scoped `OPEN` only where the roadmap wording grants it; map note: — | PASS of the quoted condition at the freeze SHA with independent exact-SHA evidence (closing: PT-Q04 (COMPAT/STATE classification); T-AF2-RED-CLASSES;...); map status `OPEN` is not satisfaction | map row `RM499-M09` | EVIDENCE_PENDING (S2) |
| RM499-M10.1 | ARCH-FREEZE owner | `RM499_ENTRY_MAP.md` @ `cfff60abd317` | mandatory vendor/backend evidence artifacts accepted on current HEAD: VENDOR_BACKEND_DEPENDENCY_INVENTORY (evidence specification 2.1) | Path B live-scoped `OPEN` only where the roadmap wording grants it; map note: — | PASS of the quoted condition at the freeze SHA with independent exact-SHA evidence (closing: T-AF2-VBN-DOSSIER (= T-B7-VBN-HEAD-DOSSIER); PT-VBN (= T-...); map status `OPEN` is not satisfaction | map row `RM499-M10.1` | EVIDENCE_PENDING (S2) |
| RM499-M10.2 | ARCH-FREEZE owner | `RM499_ENTRY_MAP.md` @ `cfff60abd317` | mandatory vendor/backend evidence artifacts accepted on current HEAD: CORE_HARDCODING_FINDINGS_REGISTER (evidence specification 2.2) | Path B live-scoped `OPEN` only where the roadmap wording grants it; map note: — | PASS of the quoted condition at the freeze SHA with independent exact-SHA evidence (closing: T-AF2-VBN-DOSSIER (= T-B7-VBN-HEAD-DOSSIER); PT-VBN (= T-...); map status `OPEN` is not satisfaction | map row `RM499-M10.2` | EVIDENCE_PENDING (S2) |
| RM499-M10.3 | ARCH-FREEZE owner | `RM499_ENTRY_MAP.md` @ `cfff60abd317` | mandatory vendor/backend evidence artifacts accepted on current HEAD: CROSS_LAYER_REPLACEABILITY_MATRIX (evidence specification 2.3) | Path B live-scoped `OPEN` only where the roadmap wording grants it; map note: — | PASS of the quoted condition at the freeze SHA with independent exact-SHA evidence (closing: T-AF2-VBN-DOSSIER (= T-B7-VBN-HEAD-DOSSIER); PT-VBN (= T-...); map status `OPEN` is not satisfaction | map row `RM499-M10.3` | EVIDENCE_PENDING (S2) |
| RM499-M10.4 | ARCH-FREEZE owner | `RM499_ENTRY_MAP.md` @ `cfff60abd317` | mandatory vendor/backend evidence artifacts accepted on current HEAD: ALLOWED_FIXED_SUBSTRATE_DECISIONS (evidence specification 2.4) | Path B live-scoped `OPEN` only where the roadmap wording grants it; map note: — | PASS of the quoted condition at the freeze SHA with independent exact-SHA evidence (closing: T-AF2-VBN-DOSSIER (= T-B7-VBN-HEAD-DOSSIER); PT-VBN (= T-...); map status `OPEN` is not satisfaction | map row `RM499-M10.4` | EVIDENCE_PENDING (S2) |
| RM499-M10.5 | ARCH-FREEZE owner | `RM499_ENTRY_MAP.md` @ `cfff60abd317` | mandatory vendor/backend evidence artifacts accepted on current HEAD: VENDOR_SELECTION_REACHABILITY_EVIDENCE (evidence specification 2.5) | Path B live-scoped `OPEN` only where the roadmap wording grants it; map note: The EBH-5 record is named EBH_5_VENDOR_SELECTION_REACHABILITY.md, without the _EVIDENCE suffix of the speci... | PASS of the quoted condition at the freeze SHA with independent exact-SHA evidence (closing: T-AF2-VBN-DOSSIER (= T-B7-VBN-HEAD-DOSSIER); PT-VBN (= T-...); map status `OPEN` is not satisfaction | map row `RM499-M10.5` | EVIDENCE_PENDING (S2) |
| RM499-M10.6 | ARCH-FREEZE owner | `RM499_ENTRY_MAP.md` @ `cfff60abd317` | mandatory vendor/backend evidence artifacts accepted on current HEAD: ALTERNATIVE_BACKEND_BEHAVIORAL_PROOF (evidence specification 2.6) | Path B live-scoped `OPEN` only where the roadmap wording grants it; map note: — | PASS of the quoted condition at the freeze SHA with independent exact-SHA evidence (closing: T-AF2-VBN-DOSSIER (= T-B7-VBN-HEAD-DOSSIER); PT-VBN (= T-...); map status `OPEN` is not satisfaction | map row `RM499-M10.6` | EVIDENCE_PENDING (S2) |
| RM499-M10.7 | ARCH-FREEZE owner | `RM499_ENTRY_MAP.md` @ `cfff60abd317` | mandatory vendor/backend evidence artifacts accepted on current HEAD: CURRENT_HEAD_VENDOR_NEUTRALITY_AUDIT (evidence specification 2.7) | Path B live-scoped `OPEN` only where the roadmap wording grants it; map note: — | PASS of the quoted condition at the freeze SHA with independent exact-SHA evidence (closing: T-AF2-VBN-DOSSIER (= T-B7-VBN-HEAD-DOSSIER); PT-VBN (= T-...); map status `OPEN` is not satisfaction | map row `RM499-M10.7` | EVIDENCE_PENDING (S2) |
| RM499-M10.A | ARCH-FREEZE owner | `RM499_ENTRY_MAP.md` @ `cfff60abd317` | SQLite annex of the VBN dossier (MEP-AF2 v2.1 closure matrix N5: sections 2.1-2.7 plus the SQLite annex, 7 per-artefact verdicts) | Path B live-scoped `OPEN` only where the roadmap wording grants it; map note: Not a roadmap condition; carried because the plan accepts the dossier together with this annex. | PASS of the quoted condition at the freeze SHA with independent exact-SHA evidence (closing: T-AF2-VBN-DOSSIER; PT-VBN); map status `OPEN` is not satisfaction | map row `RM499-M10.A` | EVIDENCE_PENDING (S2) |
| RM499-M11 | ARCH-FREEZE owner | `RM499_ENTRY_MAP.md` @ `cfff60abd317` | in-scope PROHIBITED-* vendor hardcoding unresolved = 0 | Path B live-scoped `OPEN` only where the roadmap wording grants it; map note: — | PASS of the quoted condition at the freeze SHA with independent exact-SHA evidence (closing: T-AF2-VBN-DOSSIER; PT-VBN; PT-Q05); map status `OPEN` is not satisfaction | map row `RM499-M11` | EVIDENCE_PENDING (S2) |
| RM499-M12 | ARCH-FREEZE owner | `RM499_ENTRY_MAP.md` @ `cfff60abd317` | promised extensibility without RPL qualification = 0 | Path B live-scoped `OPEN` only where the roadmap wording grants it; map note: — | PASS of the quoted condition at the freeze SHA with independent exact-SHA evidence (closing: T-AF2-VBN-DOSSIER; PT-VBN; T-B7-PROMOTE-RPL); map status `OPEN` is not satisfaction | map row `RM499-M12` | EVIDENCE_PENDING (S2) |
| RM499-M13 | ARCH-FREEZE owner | `RM499_ENTRY_MAP.md` @ `cfff60abd317` | SKILL-X = CLOSED (independent exact-SHA evidence; scope per §3.0.4) | Path B live-scoped `OPEN` only where the roadmap wording grants it; map note: Observation O-5: the plan names no independent exact-SHA audit node dedicated to SKILL-X. | PASS of the quoted condition at the freeze SHA with independent exact-SHA evidence (closing: PT-D03; PT-D09; PT-AUD-DOC (evidence custody and wording)); map status `OPEN` is not satisfaction | map row `RM499-M13` | EVIDENCE_PENDING (S2) |
| RM499-M14 | ARCH-FREEZE owner | `RM499_ENTRY_MAP.md` @ `cfff60abd317` | TOOL-LIFE-X = CLOSED (independent exact-SHA evidence; lifecycle scope per §3.0.5) | Path B live-scoped `OPEN` only where the roadmap wording grants it; map note: — | PASS of the quoted condition at the freeze SHA with independent exact-SHA evidence (closing: PT-Q08 (independent re-audit RA-1 at a pinned SHA after F...); map status `OPEN` is not satisfaction | map row `RM499-M14` | EVIDENCE_PENDING (S2) |
| RM499-M15 | ARCH-FREEZE owner | `RM499_ENTRY_MAP.md` @ `cfff60abd317` | DIST-SCALE-X = CLOSED (independent exact-SHA evidence; certified capacity/failure envelopes documented per §3.0.6) | Path B live-scoped `OPEN` only where the roadmap wording grants it; map note: The same roadmap row adds the constraint: "Enterprise / data-intensive production readiness must not be cla... | PASS of the quoted condition at the freeze SHA with independent exact-SHA evidence (closing: PT-Q09 (independent audit of the scoped ceiling); T-AF2-V...); map status `OPEN` is not satisfaction | map row `RM499-M15` | EVIDENCE_PENDING (S2) |
| RM499-M16 | ARCH-FREEZE owner | `RM499_ENTRY_MAP.md` @ `cfff60abd317` | DUP-X = CLOSED | Path B live-scoped `OPEN` only where the roadmap wording grants it; map note: EVIDENCED states only that the roadmap row carries this label; PT-Q05 replays DUP-X at FCS and M3. | PASS of the quoted condition at the freeze SHA with independent exact-SHA evidence (closing: replay planned: PT-Q05); map status `EVIDENCED` is not satisfaction | map row `RM499-M16` | EVIDENCE_PENDING (S2) |
| RM499-M17 | ARCH-FREEZE owner | `RM499_ENTRY_MAP.md` @ `cfff60abd317` | ROADMAP-REPLAY-X = CLOSED | Path B live-scoped `OPEN` only where the roadmap wording grants it; map note: DP-60: counter 0 by a new named qualification head with per-path dispositions and an independent audit. | PASS of the quoted condition at the freeze SHA with independent exact-SHA evidence (closing: PT-Q04; PT-PB; PT-Q05 (counter 0); PT-Q11); map status `OPEN` is not satisfaction | map row `RM499-M17` | EVIDENCE_PENDING (S2) |
| RM499-M18 | ARCH-FREEZE owner | `RM499_ENTRY_MAP.md` @ `cfff60abd317` | EBH-7 = CLOSED | Path B live-scoped `OPEN` only where the roadmap wording grants it; map note: — | PASS of the quoted condition at the freeze SHA with independent exact-SHA evidence (closing: PT-Q11 (final EBH-7 pin, replay dispatch, independent B6...); map status `OPEN` is not satisfaction | map row `RM499-M18` | EVIDENCE_PENDING (S2) |
| RM499-M19 | ARCH-FREEZE owner | `RM499_ENTRY_MAP.md` @ `cfff60abd317` | EVOL-X = CLOSED | Path B live-scoped `OPEN` only where the roadmap wording grants it; map note: — | PASS of the quoted condition at the freeze SHA with independent exact-SHA evidence (closing: EVOL FRZ rows: T-AF2-REQUAL-HIST-PASS); map status `EVIDENCED` is not satisfaction | map row `RM499-M19` | EVIDENCE_PENDING (S2) |
| RM499-M20 | ARCH-FREEZE owner | `RM499_ENTRY_MAP.md` @ `cfff60abd317` | reopened historical stages = 0 | Path B live-scoped `OPEN` only where the roadmap wording grants it; map note: — | PASS of the quoted condition at the freeze SHA with independent exact-SHA evidence (closing: PT-Q04; PT-Q05; PT-PB); map status `OPEN` is not satisfaction | map row `RM499-M20` | EVIDENCE_PENDING (S2) |
| RM499-M21 | ARCH-FREEZE owner | `RM499_ENTRY_MAP.md` @ `cfff60abd317` | unresolved replay findings = 0 | Path B live-scoped `OPEN` only where the roadmap wording grants it; map note: Same counters as RM499-M17. | PASS of the quoted condition at the freeze SHA with independent exact-SHA evidence (closing: PT-Q04; PT-Q05; PT-PB); map status `OPEN` is not satisfaction | map row `RM499-M21` | EVIDENCE_PENDING (S2) |
| RM499-M22 | ARCH-FREEZE owner | `RM499_ENTRY_MAP.md` @ `cfff60abd317` | ENT-AUDIT-X independently CLOSED | Path B live-scoped `OPEN` only where the roadmap wording grants it; map note: — | PASS of the quoted condition at the freeze SHA with independent exact-SHA evidence (closing: —); map status `EVIDENCED` is not satisfaction | map row `RM499-M22` | EVIDENCE_PENDING (S2) |
| RM499-M23 | ARCH-FREEZE owner | `RM499_ENTRY_MAP.md` @ `cfff60abd317` | MCP-SERVER-X independently CLOSED | Path B live-scoped `OPEN` only where the roadmap wording grants it; map note: — | PASS of the quoted condition at the freeze SHA with independent exact-SHA evidence (closing: residual R-P8-01: T-AF2-RW-TENANT; PT-Q07 (MCP-SERVER-X d...); map status `EVIDENCED` is not satisfaction | map row `RM499-M23` | EVIDENCE_PENDING (S2) |
| RM499-M24 | ARCH-FREEZE owner | `RM499_ENTRY_MAP.md` @ `cfff60abd317` | PDC-X independently CLOSED | Path B live-scoped `OPEN` only where the roadmap wording grants it; map note: — | PASS of the quoted condition at the freeze SHA with independent exact-SHA evidence (closing: residuals: T-AF2-RW-TENANT; T-AF2-RW-SUPPLY; T-AF2-RW-TRU...); map status `EVIDENCED` is not satisfaction | map row `RM499-M24` | EVIDENCE_PENDING (S2) |
| RM499-M25a | ARCH-FREEZE owner | `RM499_ENTRY_MAP.md` @ `cfff60abd317` | exact-freeze-SHA enterprise audit: enterprise audit completed = yes | Path B live-scoped `OPEN` only where the roadmap wording grants it; map note: — | PASS of the quoted condition at the freeze SHA with independent exact-SHA evidence (closing: PT-Q13 (T-B7-L3-FREEZE, ENT FULL at M3); T-B7-ECAP-2C); map status `OPEN` is not satisfaction | map row `RM499-M25a` | EVIDENCE_PENDING (S2) |
| RM499-M25b | ARCH-FREEZE owner | `RM499_ENTRY_MAP.md` @ `cfff60abd317` | exact-freeze-SHA enterprise audit: audit internal failure = 0 | Path B live-scoped `OPEN` only where the roadmap wording grants it; map note: — | PASS of the quoted condition at the freeze SHA with independent exact-SHA evidence (closing: PT-Q13 (T-B7-L3-FREEZE, ENT FULL at M3); T-B7-ECAP-2C); map status `OPEN` is not satisfaction | map row `RM499-M25b` | EVIDENCE_PENDING (S2) |
| RM499-M25c | ARCH-FREEZE owner | `RM499_ENTRY_MAP.md` @ `cfff60abd317` | exact-freeze-SHA enterprise audit: new enterprise violations = 0 | Path B live-scoped `OPEN` only where the roadmap wording grants it; map note: — | PASS of the quoted condition at the freeze SHA with independent exact-SHA evidence (closing: PT-Q13 (T-B7-L3-FREEZE, ENT FULL at M3); T-B7-ECAP-2C); map status `OPEN` is not satisfaction | map row `RM499-M25c` | EVIDENCE_PENDING (S2) |
| RM499-M25d | ARCH-FREEZE owner | `RM499_ENTRY_MAP.md` @ `cfff60abd317` | exact-freeze-SHA enterprise audit: unclassified findings = 0 | Path B live-scoped `OPEN` only where the roadmap wording grants it; map note: — | PASS of the quoted condition at the freeze SHA with independent exact-SHA evidence (closing: PT-Q13 (T-B7-L3-FREEZE, ENT FULL at M3); T-B7-ECAP-2C); map status `OPEN` is not satisfaction | map row `RM499-M25d` | EVIDENCE_PENDING (S2) |
| RM499-M25e | ARCH-FREEZE owner | `RM499_ENTRY_MAP.md` @ `cfff60abd317` | exact-freeze-SHA enterprise audit: expired debt = 0 | Path B live-scoped `OPEN` only where the roadmap wording grants it; map note: — | PASS of the quoted condition at the freeze SHA with independent exact-SHA evidence (closing: PT-Q13 (T-B7-L3-FREEZE, ENT FULL at M3); T-B7-ECAP-2C); map status `OPEN` is not satisfaction | map row `RM499-M25e` | EVIDENCE_PENDING (S2) |
| RM499-M25f | ARCH-FREEZE owner | `RM499_ENTRY_MAP.md` @ `cfff60abd317` | exact-freeze-SHA enterprise audit: unresolved enterprise BLOCKER findings = 0 | Path B live-scoped `OPEN` only where the roadmap wording grants it; map note: — | PASS of the quoted condition at the freeze SHA with independent exact-SHA evidence (closing: PT-Q13 (T-B7-L3-FREEZE, ENT FULL at M3); T-B7-ECAP-2C); map status `OPEN` is not satisfaction | map row `RM499-M25f` | EVIDENCE_PENDING (S2) |
| RM499-M26 | ARCH-FREEZE owner | `RM499_ENTRY_MAP.md` @ `cfff60abd317` | enterprise audit baseline SHA recorded (reference for post-freeze scenario development) | Path B live-scoped `OPEN` only where the roadmap wording grants it; map note: The plan states that FRZ-FRZ-13 and this condition are met by the recorded candidate and its IIAC chain und... | PASS of the quoted condition at the freeze SHA with independent exact-SHA evidence (closing: T-AF2-ENT-BASELINE-PREFREEZE; T-AF2-POST-BASELINE (OD-AF-...); map status `OPEN` is not satisfaction | map row `RM499-M26` | EVIDENCE_PENDING (S2) |
| RM499-M27 | ARCH-FREEZE owner | `RM499_ENTRY_MAP.md` @ `cfff60abd317` | A complete architecture-scoped freeze checklist additionally requires explicit resolution of data lifecycle/security responsibilities, capacity/ove... | Path B live-scoped `OPEN` only where the roadmap wording grants it; map note: — | PASS of the quoted condition at the freeze SHA with independent exact-SHA evidence (closing: T-B7-PROMOTE-SEC; T-B7-PROMOTE-REL; T-B7-PROMOTE-PRD; T-A...); map status `OPEN` is not satisfaction | map row `RM499-M27` | EVIDENCE_PENDING (S2) |
| RM499-M28 | ARCH-FREEZE owner | `RM499_ENTRY_MAP.md` @ `cfff60abd317` | canonical contract/layer/ownership/composition manifests frozen | Path B live-scoped `OPEN` only where the roadmap wording grants it; map note: — | PASS of the quoted condition at the freeze SHA with independent exact-SHA evidence (closing: T-AF2-MANIFESTS (draft W2, final W5)); map status `OPEN` is not satisfaction | map row `RM499-M28` | EVIDENCE_PENDING (S2) |
| RM499-M29 | ARCH-FREEZE owner | `RM499_ENTRY_MAP.md` @ `cfff60abd317` | mandatory qualification suite green | Path B live-scoped `OPEN` only where the roadmap wording grants it; map note: — | PASS of the quoted condition at the freeze SHA with independent exact-SHA evidence (closing: T-AF2-RED-CLASSES; PT-Q03; PT-Q12; PT-Q13); map status `OPEN` is not satisfaction | map row `RM499-M29` | EVIDENCE_PENDING (S2) |
| RM499-M30 | ARCH-FREEZE owner | `RM499_ENTRY_MAP.md` @ `cfff60abd317` | non-blocking debt register frozen | Path B live-scoped `OPEN` only where the roadmap wording grants it; map note: — | PASS of the quoted condition at the freeze SHA with independent exact-SHA evidence (closing: PT-D02; PT-R01; PT-R02; PT-R03; T-B7-PROMOTE-DEBT); map status `OPEN` is not satisfaction | map row `RM499-M30` | EVIDENCE_PENDING (S2) |
| RM499-M31 | ARCH-FREEZE owner | `RM499_ENTRY_MAP.md` @ `cfff60abd317` | post-freeze change policy (ADR + architecture review + freeze exception + targeted recertification + scenario-wave drift audit per §3.1) | Path B live-scoped `OPEN` only where the roadmap wording grants it; map note: — | PASS of the quoted condition at the freeze SHA with independent exact-SHA evidence (closing: T-B7-PFP-ACTIVATE (W5); T-B7-PFP-VERIFY (W8)); map status `OPEN` is not satisfaction | map row `RM499-M31` | EVIDENCE_PENDING (S2) |
| RM499-PB1 | ARCH-FREEZE owner | `RM499_ENTRY_MAP.md` @ `cfff60abd317` | Provider-neutral architecture scope (Dimension A): all mandatory stages CLOSED except PROD-Q when OPEN/BLOCKED only for live slice; checklist archi... | Path B live-scoped `OPEN` only where the roadmap wording grants it; map note: Restates M01 and M02 for the Path B scope. | PASS of the quoted condition at the freeze SHA with independent exact-SHA evidence (closing: same as RM499-M01 and RM499-M02); map status `OPEN` is not satisfaction | map row `RM499-PB1` | EVIDENCE_PENDING (S2) |

#### 2.1.1 MEP-AF2 closure matrix N1-N13 (`MEP-AF2_v2.1.md` @ `c6c7034c988b`, section N)

`ARCH-FREEZE` = CLOSED means all of N1-N13 hold, and the graph edge `ARCH-FREEZE -> FOUNDATION-ACCEPTED` binds them by reference. The 46 RM499 rows are the roadmap-row predicates; N1-N13 are the program's exact-SHA closure conditions. They are not mapped 1:1 to RM499 rows: the table shows the overlap that the sources state and marks the rest as bound by reference only. Whether N5-N13 need explicit RM499-style rows is decision D-1 (ARCH-FREEZE owner).

| ID | Owner | Source | Scope: condition (abridged) | Coverage by RM499 rows | Required verdict | Evidence locator | Pending evidence status |
|---|---|---|---|---|---|---|---|
| N1 | ARCH-FREEZE owner | `MEP-AF2_v2.1.md` @ `c6c7034c988b` section N | Ladder records: AUDIT_BASELINE_2, G2, R, FCS, M3 (= FREEZE_CERTIFICATION = TEST_EXECUTION), AUDIT_EXECUTION, EVIDENCE_PUBLICATION, CERTIF... | None stated in the sources; bound by reference through `ARCH-FREEZE` = CLOSED | TRUE at the freeze SHA (the closure matrix is all-true or not closed) | ladder + validator | EVIDENCE_PENDING (S2) |
| N2 | ARCH-FREEZE owner | `MEP-AF2_v2.1.md` @ `c6c7034c988b` section N | Every ladder SHA is an ancestor of development. git diff G2 R is docs only. The product tree at FCS and M3 equals G2. After M3, only the... | None stated in the sources; bound by reference through `ARCH-FREEZE` = CLOSED | TRUE at the freeze SHA (the closure matrix is all-true or not closed) | CHANGED-SINCE + EBH-7 identity gate | EVIDENCE_PENDING (S2) |
| N3 | ARCH-FREEZE owner | `MEP-AF2_v2.1.md` @ `c6c7034c988b` section N | Predecessors CLOSED with RM@499 independence: SKILL-X, TOOL-LIFE-X, DIST-SCALE-X (scoped envelope), **EBH-7 (independent B6 at M3)**, **R... | Overlaps RM499-P1 and the stage rows RM499-M18..M24 (map P1 note: composite of five stages); the rest by reference | TRUE at the freeze SHA (the closure matrix is all-true or not closed) | roadmap + audit records | EVIDENCE_PENDING (S2) |
| N4 | ARCH-FREEZE owner | `MEP-AF2_v2.1.md` @ `c6c7034c988b` section N | FRZ architecture-scoped OPEN = 0 and BLOCKED = 0; all TEN rows PASS; only Path B rows OPEN; counters 225/26 | Overlaps RM499-P2 (FRZ-TEN) and RM499-M01; the rest by reference | TRUE at the freeze SHA (the closure matrix is all-true or not closed) | checklist + validator | EVIDENCE_PENDING (S2) |
| N5 | ARCH-FREEZE owner | `MEP-AF2_v2.1.md` @ `c6c7034c988b` section N | VBN §2.1–2.7 plus the SQLite annex accepted independently at M3 (7 per-artefact verdicts) | None stated in the sources; bound by reference through `ARCH-FREEZE` = CLOSED | TRUE at the freeze SHA (the closure matrix is all-true or not closed) | dossier | EVIDENCE_PENDING (S2) |
| N6 | ARCH-FREEZE owner | `MEP-AF2_v2.1.md` @ `c6c7034c988b` section N | ECAP §2.C PASS at M3; FREEZE exit 0; BLOCKER = 0, unclassified = 0, expired debt = 0 | None stated in the sources; bound by reference through `ARCH-FREEZE` = CLOSED | TRUE at the freeze SHA (the closure matrix is all-true or not closed) | §14 report | EVIDENCE_PENDING (S2) |
| N7 | ARCH-FREEZE owner | `MEP-AF2_v2.1.md` @ `c6c7034c988b` section N | EDER frozen: PARTIAL = 0, DEFERRED disposed, every N/A evidenced; residual qualification accepted | None stated in the sources; bound by reference through `ARCH-FREEZE` = CLOSED | TRUE at the freeze SHA (the closure matrix is all-true or not closed) | EDER + auditor rows | EVIDENCE_PENDING (S2) |
| N8 | ARCH-FREEZE owner | `MEP-AF2_v2.1.md` @ `c6c7034c988b` section N | Manifests frozen and drift-gated | None stated in the sources; bound by reference through `ARCH-FREEZE` = CLOSED | TRUE at the freeze SHA (the closure matrix is all-true or not closed) | manifests | EVIDENCE_PENDING (S2) |
| N9 | ARCH-FREEZE owner | `MEP-AF2_v2.1.md` @ `c6c7034c988b` section N | IIAC IN_FORCE bound to G2 (IIAC-GOV-1, PASS); validators exit 0; _CLOSURE lint clean | None stated in the sources; bound by reference through `ARCH-FREEZE` = CLOSED | TRUE at the freeze SHA (the closure matrix is all-true or not closed) | activation record | EVIDENCE_PENDING (S2) |
| N10 | ARCH-FREEZE owner | `MEP-AF2_v2.1.md` @ `c6c7034c988b` section N | Required checks LIVE (PT-AUD-ENFA PASS); negative trial blocked | None stated in the sources; bound by reference through `ARCH-FREEZE` = CLOSED | TRUE at the freeze SHA (the closure matrix is all-true or not closed) | ruleset GET + runs | EVIDENCE_PENDING (S2) |
| N11 | ARCH-FREEZE owner | `MEP-AF2_v2.1.md` @ `c6c7034c988b` section N | Post-freeze policy active and verified | None stated in the sources; bound by reference through `ARCH-FREEZE` = CLOSED | TRUE at the freeze SHA (the closure matrix is all-true or not closed) | PFP-VERIFY | EVIDENCE_PENDING (S2) |
| N12 | ARCH-FREEZE owner | `MEP-AF2_v2.1.md` @ `c6c7034c988b` section N | OD-ARCH-FREEZE-01, OD-AF-15 and OD-AF-16b recorded | None stated in the sources; bound by reference through `ARCH-FREEZE` = CLOSED | TRUE at the freeze SHA (the closure matrix is all-true or not closed) | OD register | EVIDENCE_PENDING (S2) |
| N13 | ARCH-FREEZE owner | `MEP-AF2_v2.1.md` @ `c6c7034c988b` section N | Post-publication consistency check at FORMAL_CLOSURE_PUBLICATION | None stated in the sources; bound by reference through `ARCH-FREEZE` = CLOSED | TRUE at the freeze SHA (the closure matrix is all-true or not closed) | terminal record | EVIDENCE_PENDING (S2) |

### 2.2 EQO closure criteria C01-C25 (X-24)

The class column is the R6 classification, re-read from proposal 6.3 (where the classes were approved by the Operator direction; the ratifier of this binding is the Operator together with the EQO owner, D-3) and re-sourced to the committed criteria file (blob `e60b65b1dd54`, rule: all 25 mandatory, partial evidence never meets one). Class totals: REQUIRED 10 (C08, C10, C11, C12, C13, C15, C16, C17, C19, C22), SCOPED 12 (C01, C02, C03, C04, C05, C07, C09, C14, C18, C20, C21, C23), INHERITED 2 (C06, C24), NO_ADDITIONAL_GATE 1 (C25). 10 + 12 + 2 + 1 = 25, no row unclassified.

| ID | Class (R6) | Owner | Source (blob) | Scope | Accepted limitations | Required verdict | Inclusion or exclusion justification | Definition (Met when, abridged) | Evidence locator | Pending evidence status |
|---|---|---|---|---|---|---|---|---|---|---|
| C01 | SCOPED | EQO owner | `ENTERPRISE_CAMPAIGN_CLOSURE_CRITERIA.md` @ `e60b65b1dd54` | Finite manifest subset only | EQO campaign obligations outside the manifest are not Foundation predicates; conservative pending counts stay open | FINITE_SCOPED_OBLIGATION_SET: PASS on every obligation of this criterion's subset of the finite manifest (sha256 120267ce9d82eec9...); obligations outside the manifest are not required for Intelligence entry | Included as a finite subset: the concern (Campaign A finding accounting) is campaign accounting wider than Intelligence entry; the manifest enumerates what matters, the rest is excluded | Every Campaign A finding ID (240: 239 open, 1 merged) has a disposition against current code. An open historic | `EQO_MASTER_CLOSURE_MATRIX.md` @ `aa51b849dfca`; EC03 `C01_C25_ACCOUNTING.json` @ `30b221f68d6c` | EVIDENCE_PENDING (S2) |
| C02 | SCOPED | EQO owner | `ENTERPRISE_CAMPAIGN_CLOSURE_CRITERIA.md` @ `e60b65b1dd54` | Finite manifest subset only | EQO campaign obligations outside the manifest are not Foundation predicates; conservative pending counts stay open | FINITE_SCOPED_OBLIGATION_SET: PASS on every obligation of this criterion's subset of the finite manifest (sha256 120267ce9d82eec9...); obligations outside the manifest are not required for Intelligence entry | Included as a finite subset: the concern (Campaign B finding accounting) is campaign accounting wider than Intelligence entry; the manifest enumerates what matters, the rest is excluded | Each of the 51 Campaign B finding IDs has a disposition. | `EQO_MASTER_CLOSURE_MATRIX.md` @ `aa51b849dfca`; EC03 `C01_C25_ACCOUNTING.json` @ `30b221f68d6c` | EVIDENCE_PENDING (S2) |
| C03 | SCOPED | EQO owner | `ENTERPRISE_CAMPAIGN_CLOSURE_CRITERIA.md` @ `e60b65b1dd54` | Finite manifest subset only | EQO campaign obligations outside the manifest are not Foundation predicates; conservative pending counts stay open | FINITE_SCOPED_OBLIGATION_SET: PASS on every obligation of this criterion's subset of the finite manifest (sha256 120267ce9d82eec9...); obligations outside the manifest are not required for Intelligence entry | Included as a finite subset: the concern (Campaign B workstream execution) is campaign accounting wider than Intelligence entry; the manifest enumerates what matters, the rest is excluded | All twelve Campaign B work areas are executed, not only registered. | `EQO_MASTER_CLOSURE_MATRIX.md` @ `aa51b849dfca`; EC03 `C01_C25_ACCOUNTING.json` @ `30b221f68d6c` | EVIDENCE_PENDING (S2) |
| C04 | SCOPED | EQO owner | `ENTERPRISE_CAMPAIGN_CLOSURE_CRITERIA.md` @ `e60b65b1dd54` | Finite manifest subset only | EQO campaign obligations outside the manifest are not Foundation predicates; conservative pending counts stay open | FINITE_SCOPED_OBLIGATION_SET: PASS on every obligation of this criterion's subset of the finite manifest (sha256 120267ce9d82eec9...); obligations outside the manifest are not required for Intelligence entry | Included as a finite subset: the concern (Campaign C closure and replay) is campaign accounting wider than Intelligence entry; the manifest enumerates what matters, the rest is excluded | Both Campaign C finding IDs are disposed and the required replay is executed. | `EQO_MASTER_CLOSURE_MATRIX.md` @ `aa51b849dfca`; EC03 `C01_C25_ACCOUNTING.json` @ `30b221f68d6c` | EVIDENCE_PENDING (S2) |
| C05 | SCOPED | EQO owner | `ENTERPRISE_CAMPAIGN_CLOSURE_CRITERIA.md` @ `e60b65b1dd54` | Finite manifest subset only | EQO campaign obligations outside the manifest are not Foundation predicates; conservative pending counts stay open | FINITE_SCOPED_OBLIGATION_SET: PASS on every obligation of this criterion's subset of the finite manifest (sha256 120267ce9d82eec9...); obligations outside the manifest are not required for Intelligence entry | Included as a finite subset: the concern (EDER evidence-debt disposition) is campaign accounting wider than Intelligence entry; the manifest enumerates what matters, the rest is excluded | All 1073 evidence-debt rows (1069 + 4) have a disposition; triage gate rules below. | `EQO_MASTER_CLOSURE_MATRIX.md` @ `aa51b849dfca`; EC03 `C01_C25_ACCOUNTING.json` @ `30b221f68d6c` | EVIDENCE_PENDING (S2) |
| C06 | INHERITED | EQO owner | `ENTERPRISE_CAMPAIGN_CLOSURE_CRITERIA.md` @ `e60b65b1dd54` | Through AF mandatory scope only | No EQO-specific evidence demanded beyond AF | INHERITED_FROM_AF_MANDATORY_SCOPE: PASS follows from the AF mandatory scope (RM499 rows and MEP-AF2 N4); no separate evidence required | Included by inheritance: the concern (FRZ mandatory criteria) is already covered by AF mandatory scope; a separate gate would duplicate the AF rows (RM499 rows and MEP-AF2 N4) | Every mandatory FRZ criterion has evidence on the current product and no architecture criterion required by N4 | `EQO_MASTER_CLOSURE_MATRIX.md` @ `aa51b849dfca`; EC03 `C01_C25_ACCOUNTING.json` @ `30b221f68d6c` | EVIDENCE_PENDING (S2) |
| C07 | SCOPED | EQO owner | `ENTERPRISE_CAMPAIGN_CLOSURE_CRITERIA.md` @ `e60b65b1dd54` | Finite manifest subset only | EQO campaign obligations outside the manifest are not Foundation predicates; conservative pending counts stay open | FINITE_SCOPED_OBLIGATION_SET: PASS on every obligation of this criterion's subset of the finite manifest (sha256 120267ce9d82eec9...); obligations outside the manifest are not required for Intelligence entry | Included as a finite subset: the concern (unresolved BLOCKER findings) is campaign accounting wider than Intelligence entry; the manifest enumerates what matters, the rest is excluded | No unresolved BLOCKER-severity finding remains. A merge without a gate run does not remove a blocker. | `EQO_MASTER_CLOSURE_MATRIX.md` @ `aa51b849dfca`; EC03 `C01_C25_ACCOUNTING.json` @ `30b221f68d6c` | EVIDENCE_PENDING (S2) |
| C08 | REQUIRED | EQO owner | `ENTERPRISE_CAMPAIGN_CLOSURE_CRITERIA.md` @ `e60b65b1dd54` | Whole criterion | None: no subset is accepted | MANDATORY_FOUNDATION_PREDICATE: PASS on the qualified revision with exact-SHA evidence; historical status alone does not count | Included in full: the concern (critical invariant violation) is an invariant of the revision Intelligence builds on, so no weaker form is acceptable | Absence of a critical-invariant violation is verified on the qualified revision. Evidence from an unpublished | `EQO_MASTER_CLOSURE_MATRIX.md` @ `aa51b849dfca`; EC03 `C01_C25_ACCOUNTING.json` @ `30b221f68d6c` | EVIDENCE_PENDING (S2) |
| C09 | SCOPED | EQO owner | `ENTERPRISE_CAMPAIGN_CLOSURE_CRITERIA.md` @ `e60b65b1dd54` | Finite manifest subset only | EQO campaign obligations outside the manifest are not Foundation predicates; conservative pending counts stay open | FINITE_SCOPED_OBLIGATION_SET: PASS on every obligation of this criterion's subset of the finite manifest (sha256 120267ce9d82eec9...); obligations outside the manifest are not required for Intelligence entry | Included as a finite subset: the concern (required requalifications) is campaign accounting wider than Intelligence entry; the manifest enumerates what matters, the rest is excluded | All required requalifications are done. | `EQO_MASTER_CLOSURE_MATRIX.md` @ `aa51b849dfca`; EC03 `C01_C25_ACCOUNTING.json` @ `30b221f68d6c` | EVIDENCE_PENDING (S2) |
| C10 | REQUIRED | EQO owner | `ENTERPRISE_CAMPAIGN_CLOSURE_CRITERIA.md` @ `e60b65b1dd54` | Whole criterion | None: no subset is accepted | MANDATORY_FOUNDATION_PREDICATE: PASS on the qualified revision with exact-SHA evidence; historical status alone does not count | Included in full: the concern (change-impact classification) is an invariant of the revision Intelligence builds on, so no weaker form is acceptable | Every product change between the audit baseline and the qualified revision has a change-impact classification. | `EQO_MASTER_CLOSURE_MATRIX.md` @ `aa51b849dfca`; EC03 `C01_C25_ACCOUNTING.json` @ `30b221f68d6c` | EVIDENCE_PENDING (S2) |
| C11 | REQUIRED | EQO owner | `ENTERPRISE_CAMPAIGN_CLOSURE_CRITERIA.md` @ `e60b65b1dd54` | Whole criterion | None: no subset is accepted | MANDATORY_FOUNDATION_PREDICATE: PASS on the qualified revision with exact-SHA evidence; historical status alone does not count | Included in full: the concern (evidence bound to the revision) is an invariant of the revision Intelligence builds on, so no weaker form is acceptable | Evidence is bound to the revision it claims to qualify. | `EQO_MASTER_CLOSURE_MATRIX.md` @ `aa51b849dfca`; EC03 `C01_C25_ACCOUNTING.json` @ `30b221f68d6c` | EVIDENCE_PENDING (S2) |
| C12 | REQUIRED | EQO owner | `ENTERPRISE_CAMPAIGN_CLOSURE_CRITERIA.md` @ `e60b65b1dd54` | Whole criterion | None: no subset is accepted | MANDATORY_FOUNDATION_PREDICATE: PASS on the qualified revision with exact-SHA evidence; historical status alone does not count | Included in full: the concern (unauthorized scope exclusion) is an invariant of the revision Intelligence builds on, so no weaker form is acceptable | No scope exclusion lacks authority, including later Campaign B, C and D scope. | `EQO_MASTER_CLOSURE_MATRIX.md` @ `aa51b849dfca`; EC03 `C01_C25_ACCOUNTING.json` @ `30b221f68d6c` | EVIDENCE_PENDING (S2) |
| C13 | REQUIRED | EQO owner | `ENTERPRISE_CAMPAIGN_CLOSURE_CRITERIA.md` @ `e60b65b1dd54` | Whole criterion | None: no subset is accepted | MANDATORY_FOUNDATION_PREDICATE: PASS on the qualified revision with exact-SHA evidence; historical status alone does not count | Included in full: the concern (implicit deviation) is an invariant of the revision Intelligence builds on, so no weaker form is acceptable | No implicit deviation exists; verified. | `EQO_MASTER_CLOSURE_MATRIX.md` @ `aa51b849dfca`; EC03 `C01_C25_ACCOUNTING.json` @ `30b221f68d6c` | EVIDENCE_PENDING (S2) |
| C14 | SCOPED | EQO owner | `ENTERPRISE_CAMPAIGN_CLOSURE_CRITERIA.md` @ `e60b65b1dd54` | Finite manifest subset only | EQO campaign obligations outside the manifest are not Foundation predicates; conservative pending counts stay open | FINITE_SCOPED_OBLIGATION_SET: PASS on every obligation of this criterion's subset of the finite manifest (sha256 120267ce9d82eec9...); obligations outside the manifest are not required for Intelligence entry | Included as a finite subset: the concern (known-red tests) is campaign accounting wider than Intelligence entry; the manifest enumerates what matters, the rest is excluded | No unexplained failing test. A known-red entry is not a waiver. | `EQO_MASTER_CLOSURE_MATRIX.md` @ `aa51b849dfca`; EC03 `C01_C25_ACCOUNTING.json` @ `30b221f68d6c` | EVIDENCE_PENDING (S2) |
| C15 | REQUIRED | EQO owner | `ENTERPRISE_CAMPAIGN_CLOSURE_CRITERIA.md` @ `e60b65b1dd54` | Whole criterion | None: no subset is accepted | MANDATORY_FOUNDATION_PREDICATE: PASS on the qualified revision with exact-SHA evidence; historical status alone does not count | Included in full: the concern (unauthorized fallback) is an invariant of the revision Intelligence builds on, so no weaker form is acceptable | No unauthorized fallback in PRODUCT or STRICT modes; verified on the qualified revision. | `EQO_MASTER_CLOSURE_MATRIX.md` @ `aa51b849dfca`; EC03 `C01_C25_ACCOUNTING.json` @ `30b221f68d6c` | EVIDENCE_PENDING (S2) |
| C16 | REQUIRED | EQO owner | `ENTERPRISE_CAMPAIGN_CLOSURE_CRITERIA.md` @ `e60b65b1dd54` | Whole criterion | None: no subset is accepted | MANDATORY_FOUNDATION_PREDICATE: PASS on the qualified revision with exact-SHA evidence; historical status alone does not count | Included in full: the concern (foreign execution authority) is an invariant of the revision Intelligence builds on, so no weaker form is acceptable | No execution authority outside the platform's own; verified. | `EQO_MASTER_CLOSURE_MATRIX.md` @ `aa51b849dfca`; EC03 `C01_C25_ACCOUNTING.json` @ `30b221f68d6c` | EVIDENCE_PENDING (S2) |
| C17 | REQUIRED | EQO owner | `ENTERPRISE_CAMPAIGN_CLOSURE_CRITERIA.md` @ `e60b65b1dd54` | Whole criterion | None: no subset is accepted | MANDATORY_FOUNDATION_PREDICATE: PASS on the qualified revision with exact-SHA evidence; historical status alone does not count | Included in full: the concern (tenant isolation) is an invariant of the revision Intelligence builds on, so no weaker form is acceptable | Tenant isolation is verified on the qualified revision. | `EQO_MASTER_CLOSURE_MATRIX.md` @ `aa51b849dfca`; EC03 `C01_C25_ACCOUNTING.json` @ `30b221f68d6c` | EVIDENCE_PENDING (S2) |
| C18 | SCOPED | EQO owner | `ENTERPRISE_CAMPAIGN_CLOSURE_CRITERIA.md` @ `e60b65b1dd54` | Finite manifest subset only | EQO campaign obligations outside the manifest are not Foundation predicates; conservative pending counts stay open | FINITE_SCOPED_OBLIGATION_SET: PASS on every obligation of this criterion's subset of the finite manifest (sha256 120267ce9d82eec9...); obligations outside the manifest are not required for Intelligence entry | Included as a finite subset: the concern (residual ownership) is campaign accounting wider than Intelligence entry; the manifest enumerates what matters, the rest is excluded | Every residual has an owner; none is missing, unmapped, unresolved-shared or of unknown impact. | `EQO_MASTER_CLOSURE_MATRIX.md` @ `aa51b849dfca`; EC03 `C01_C25_ACCOUNTING.json` @ `30b221f68d6c` | EVIDENCE_PENDING (S2) |
| C19 | REQUIRED | EQO owner | `ENTERPRISE_CAMPAIGN_CLOSURE_CRITERIA.md` @ `e60b65b1dd54` | Whole criterion | None: no subset is accepted | MANDATORY_FOUNDATION_PREDICATE: PASS on the qualified revision with exact-SHA evidence; historical status alone does not count | Included in full: the concern (independent audit coverage) is an invariant of the revision Intelligence builds on, so no weaker form is acceptable | Independent audit under IIAC in force covers the delivered code, not only the Campaign A dossier. | `EQO_MASTER_CLOSURE_MATRIX.md` @ `aa51b849dfca`; EC03 `C01_C25_ACCOUNTING.json` @ `30b221f68d6c` | EVIDENCE_PENDING (S2) |
| C20 | SCOPED | EQO owner | `ENTERPRISE_CAMPAIGN_CLOSURE_CRITERIA.md` @ `e60b65b1dd54` | Finite manifest subset only | EQO campaign obligations outside the manifest are not Foundation predicates; conservative pending counts stay open | FINITE_SCOPED_OBLIGATION_SET: PASS on every obligation of this criterion's subset of the finite manifest (sha256 120267ce9d82eec9...); obligations outside the manifest are not required for Intelligence entry | Included as a finite subset: the concern (reproducible dossiers) is campaign accounting wider than Intelligence entry; the manifest enumerates what matters, the rest is excluded | Reproducible evidence dossiers exist for Campaigns A, B, C and D. | `EQO_MASTER_CLOSURE_MATRIX.md` @ `aa51b849dfca`; EC03 `C01_C25_ACCOUNTING.json` @ `30b221f68d6c` | EVIDENCE_PENDING (S2) |
| C21 | SCOPED | EQO owner | `ENTERPRISE_CAMPAIGN_CLOSURE_CRITERIA.md` @ `e60b65b1dd54` | Finite manifest subset only | EQO campaign obligations outside the manifest are not Foundation predicates; conservative pending counts stay open | FINITE_SCOPED_OBLIGATION_SET: PASS on every obligation of this criterion's subset of the finite manifest (sha256 120267ce9d82eec9...); obligations outside the manifest are not required for Intelligence entry | Included as a finite subset: the concern (publication of qualified code) is campaign accounting wider than Intelligence entry; the manifest enumerates what matters, the rest is excluded | All qualified code and evidence is published on the integration branch. | `EQO_MASTER_CLOSURE_MATRIX.md` @ `aa51b849dfca`; EC03 `C01_C25_ACCOUNTING.json` @ `30b221f68d6c` | EVIDENCE_PENDING (S2) |
| C22 | REQUIRED | EQO owner | `ENTERPRISE_CAMPAIGN_CLOSURE_CRITERIA.md` @ `e60b65b1dd54` | Whole criterion | None: no subset is accepted | MANDATORY_FOUNDATION_PREDICATE: PASS on the qualified revision with exact-SHA evidence; historical status alone does not count | Included in full: the concern (canonical document consistency) is an invariant of the revision Intelligence builds on, so no weaker form is acceptable | Consistency with the canonical architecture documents is verified after the product changes. | `EQO_MASTER_CLOSURE_MATRIX.md` @ `aa51b849dfca`; EC03 `C01_C25_ACCOUNTING.json` @ `30b221f68d6c` | EVIDENCE_PENDING (S2) |
| C23 | SCOPED | EQO owner | `ENTERPRISE_CAMPAIGN_CLOSURE_CRITERIA.md` @ `e60b65b1dd54` | Finite manifest subset only | EQO campaign obligations outside the manifest are not Foundation predicates; conservative pending counts stay open | FINITE_SCOPED_OBLIGATION_SET: PASS on every obligation of this criterion's subset of the finite manifest (sha256 120267ce9d82eec9...); obligations outside the manifest are not required for Intelligence entry | Included as a finite subset: the concern (single implementation owner) is campaign accounting wider than Intelligence entry; the manifest enumerates what matters, the rest is excluded | Each functionality has one implementation owner across both roadmaps; verified. | `EQO_MASTER_CLOSURE_MATRIX.md` @ `aa51b849dfca`; EC03 `C01_C25_ACCOUNTING.json` @ `30b221f68d6c` | EVIDENCE_PENDING (S2) |
| C24 | INHERITED | EQO owner | `ENTERPRISE_CAMPAIGN_CLOSURE_CRITERIA.md` @ `e60b65b1dd54` | Through AF mandatory scope only | No EQO-specific evidence demanded beyond AF | INHERITED_FROM_AF_MANDATORY_SCOPE: PASS follows from the AF mandatory scope (RM499 rows and MEP-AF2 N4); no separate evidence required | Included by inheritance: the concern (impact-freeze findings) is already covered by AF mandatory scope; a separate gate would duplicate the AF rows (RM499 rows and MEP-AF2 N4) | No finding has unknown freeze impact; open BLOCKS impacts are not deferred past freeze. | `EQO_MASTER_CLOSURE_MATRIX.md` @ `aa51b849dfca`; EC03 `C01_C25_ACCOUNTING.json` @ `30b221f68d6c` | EVIDENCE_PENDING (S2) |
| C25 | NO_ADDITIONAL_GATE | EQO owner | `ENTERPRISE_CAMPAIGN_CLOSURE_CRITERIA.md` @ `e60b65b1dd54` | None | Terminal record is not an Intelligence-entry predicate; the graph has no C25 node and `EC-CLOSURE` is not an ancestor of `FOUNDATION-ACCEPTED` | NO_ADDITIONAL_FOUNDATION_GATE: No Foundation gate: the record's existence is not evaluated at S1 | Excluded as an independent gate: the concern (terminal EQO closure record) is a terminal EQO record, not a predicate of Intelligence entry | The EQO closure record exists. | `EQO_MASTER_CLOSURE_MATRIX.md` @ `aa51b849dfca`; EC03 `C01_C25_ACCOUNTING.json` @ `30b221f68d6c` | EVIDENCE_PENDING (S2) |

### 2.3 Finite SCOPED manifest and residuals

| Item | Value |
|---|---|
| SCOPED inventory | Proposal 6.4 JSON block, sha256 `120267ce9d82eec9ce4eae0eac1439925a12c90d9101f83a3d28dbfbc31647af`: 12 SCOPED criteria, 346 included unique obligations, 1197 conservative pending, membership 1782, duplicates 239. All 11 `source_bindings` blobs still match at the base. No obligation is added, removed or re-counted here |
| FA-G-01..04 | Authority required from the AF / EQO owners (section 7, D-1, D-3); evidence `EVIDENCE_PENDING` |
| FA-G-05 | `AUTHORITY_UNAVAILABLE`: EVOL-X A8 baseline join (`T-IGX-079-E`, `EVOL_X_ACCEPTED_BASELINE_UNAVAILABLE`). Outside S1 scope; stays an II-W0-05 residual. Not resolved here |
| FA-G-06 | `AUTHORITY_ALREADY_RECORDED` (`OD-II-W0-B-R2-QUALIFICATION-01`): conditional II-W0-05 integration only; it grants nothing for W0-06 |

## 3. Amendment and reconciliation matrix (section 4.2)

Proposal IDs `AM-nn` are the amendments; their exact diffs are in [`II-W0-06_PROPOSED_AMENDMENTS.md`](II-W0-06_PROPOSED_AMENDMENTS.md). No amendment is applied. "Predecessor set" means the set of conditions that must hold before the row starts or closes, as written in the source at the base.

### 3.1 Predecessor sets before and after (parsed from the sources; machine-readable in `II-W0-06_dag_check_result.json`, key `predecessors`)

Model (master plan sections 6.1 and 12, which the overlay follows): the **W0 packages** (documentation and adoption, including II-W0-06) are separate from `INTELLIGENCE-X` **W1 and later**. `II-W0-06 -> FOUNDATION-ACCEPTED`, `ARCH-FREEZE -> FOUNDATION-ACCEPTED` (`AF --> EF`) and `EC-EVIDENCE-SCOPED -> FOUNDATION-ACCEPTED` (`EQ --> EF`: "EC/EQO evidence"); `FOUNDATION-ACCEPTED -> GATE-II-ENTRY`; `GATE-II-ENTRY -> INTELLIGENCE-X`. So W0 has no `ARCH-FREEZE` ancestor, and `INTELLIGENCE-X` W1+ is after `ARCH-FREEZE` through `GATE-II-ENTRY` only. Reconciliation note: master plan section 12 lists only `II-W0-06` as a predecessor of `FOUNDATION-ACCEPTED`, while section 6.1 adds `AF --> EF` and `EQ --> EF`; the sources do not contradict each other (section 12 is the procedural list, section 6.1 the dependency picture), and the overlay states the union explicitly (AM-01). The EC predecessor is the **scoped** node `EC-EVIDENCE-SCOPED`, whose predecessors are exactly the 22 REQUIRED and SCOPED classes of the section 2.2 binding (`EQO-C01..C05, C07..C23`; C06 and C24 are INHERITED from `ARCH-FREEZE`, C25 is NO_ADDITIONAL_GATE). Master plan section 6.1 says "EC/EQO evidence", not full closure, and the Foundation row of the delivery specification ("ARCH-FREEZE formally closed") names no EC closure. Requiring the full `EC-CLOSURE` instead would be a stricter reading that contradicts R5 and the D-3 classes; it is offered only as owner decision D-3a, not chosen here.

| Row / node | Predecessor set before | Predecessor set after (proposed) | AM |
|---|---|---|---|
| `INTELLIGENCE-X` (W1+) | none: no row exists in the roadmap | `GATE-II-ENTRY` (`GATE-II-ENTRY` itself needs `AUTH-W1` and `FOUNDATION-ACCEPTED`); W0 packages are not covered | AM-01 |
| `FOUNDATION-ACCEPTED` | `II-W0-06` | `II-W0-06`, `ARCH-FREEZE`, `EC-EVIDENCE-SCOPED` | AM-01 |
| `EC-EVIDENCE-SCOPED` (new node, scoped EC evidence) | none (not defined) | `EQO-C01`..`EQO-C05`, `EQO-C07`..`EQO-C23` (22 classes, REQUIRED and SCOPED of section 2.2); `EC-CLOSURE` is not an ancestor | AM-01 |
| `GATE-II-ENTRY` | `AUTH-W1`, `FOUNDATION-ACCEPTED` | unchanged | none |
| `ARCH-FREEZE` | 126 mandatory stage rows above it (set Q: 126 of 161 rows; 35 `REJECTED`/`SUPERSEDED` lineage rows excluded, see `II-W0-06_set_Q.tsv`) (the `SCENARIO-FACTORY-X` exception of line 7 does not bite here: that row is below `ARCH-FREEZE`); sha256-16 `c0b04d06526546e0` | identical set, sha256-16 `c0b04d06526546e0`; exclusion `INTELLIGENCE-X` recorded at lines 7, 267, 582 | AM-02, AM-03 |
| `SCENARIO-READINESS-X` | `ARCH-FREEZE` | unchanged | none |
| `SEF-X` | `ARCH-FREEZE` only | unchanged (independent engineering) | AM-06 (wording) |
| `SEF-INTELLIGENCE-ADOPTION-SCOPED` (new node, scoped consumption) | none (not defined) | `GATE-INTELLIGENCE-CONSUME`, `SEF-ENGINEERING-INDEPENDENT`; no `GATE-SEF-CONSUME`, no SFX node | AM-06, AM-11 |
| `GATE-SEF-CONSUME` | `SEF-X` | unchanged: keeps its SFX predicates and receives no Intelligence edge | none |
| `SCENARIO-FACTORY-X` | `ARCH-FREEZE` | `ARCH-FREEZE`, `GATE-INTELLIGENCE-CONSUME` (row-level aggregate of the 37 gated units) | AM-05 |
| `SCENARIO-GATE` | 129 predecessors: the 126 mandatory Q rows, `ARCH-FREEZE`, `SCENARIO-READINESS-X`, `SEF-X` (SEF-X membership is F-4); `SCENARIO-FACTORY-X` excepted; sha256-16 `b271c64c729c6658` | identical, sha256-16 `b271c64c729c6658`; `INTELLIGENCE-X` added to the exceptions | AM-02, AM-04 |
| `SFX-U01..U37` | per unit: `Product input` rows and `External gate` (`GATE-SFX-ENTRY`; 11 also `GATE-SEF-CONSUME`) | the same plus `GATE-INTELLIGENCE-CONSUME` | AM-08 |
| `SFX-U38` | none | unchanged | none |
| `HO-2` release (node `HO-2-RELEASE`) | `OD-SEF-R2`, `SEF-ACCEPTANCE` (SFX roadmap lines 44 and 95) | unchanged | none |

### 3.2 Mandatory-stage quantifier sites

Every site where "mandatory stages / rows" is quantified, found by search at the blob above.

| Line | Site | Before | After | AM |
|---|---|---|---|---|
| 7 | Header "Scenario gate" | "...all mandatory stages in this roadmap are independently closed (`SCENARIO-FACTORY-X` excepted ...)" | adds "`INTELLIGENCE-X` excepted: post-freeze, not a predecessor" | AM-02 |
| 266 | Stage table row "SKILL-X ... EBH-7" | "Prior mandatory stages including PROD-Q CLOSED" | no change: it ranges over the stages named in that row; `INTELLIGENCE-X` is not one of them | none |
| 267 | Section 2.0.3, `ARCH-FREEZE` row | "all mandatory stages CLOSED except PROD-Q when OPEN/BLOCKED only for live slice" | adds "`INTELLIGENCE-X` is not a mandatory stage for this quantifier" | AM-03 |
| 386 | Rule on debt items | "explicit mandatory roadmap item before the relevant final certification wave" | no change (a process rule, not a stage set) | none |
| 582 | Section 3, `ARCH-FREEZE` row | "mandatory roadmap OPEN = 0 and BLOCKED = 0 except PROD-Q ..." | same exclusion sentence as line 267 | AM-03 |
| 583 | Section 3, `SCENARIO-FACTORY-X` row | "Depends on: ARCH-FREEZE = CLOSED for implementation (SFX-P5+) ... not a SCENARIO-GATE predecessor" | adds `GATE-INTELLIGENCE-CONSUME` in unit terms | AM-05 |
| 584 | Section 3, `SEF-X` row | "Depends on: ARCH-FREEZE = CLOSED only" | "only" qualified: independent engineering | AM-06 |
| 586 | Section 3, `SCENARIO-GATE` row | "Gate CLOSED only when all mandatory rows above (`SCENARIO-FACTORY-X` excepted ...)" | adds the `INTELLIGENCE-X` exception; row position of `INTELLIGENCE-X` is after this row | AM-04, AM-01 |
| 609 | `Dependencies` of a stage | "(and all prior mandatory stages in canonical order)" | no change (per-stage dependency line) | none |
| 1286-1292 | Section 3.0.7b `SCENARIO-FACTORY-X` | "Position: after ARCH-FREEZE = CLOSED - first product priority"; "Dependencies: ARCH-FREEZE = CLOSED + GATE-SFX-ENTRY for SFX-P5+" | "first product priority" is kept as ordering among the existing post-freeze tracks; the additive gate sentence is added | AM-05 |
| 2247-2255 | Ledger rows ARCH-FREEZE, SCENARIO-FACTORY-X, SCENARIO-READINESS-X | status ledger | no change in status; an `INTELLIGENCE-X` ledger row `PLANNED / NOT_ADOPTED` is added with AM-01 | AM-01 |
| 2263 | Operating rule | "Do not skip or silently reorder mandatory stages" | no change: the new row is added after the existing order and reorders nothing | none |

### 3.2.1 Verbatim quantifier text at the base (blob `450c54a22b19`)

Line 586, the whole `SCENARIO-GATE` row, with every predicate (no predicate is changed by AM-04 other than the two quoted fragments):

```text
| **SCENARIO-GATE** | Enterprise → Scenario transition gate | Formal Go/No-Go to shift from platform hardening to full scenario focus. **`SCENARIO-READINESS-X` does not start scenario-driven platform development** — it certifies post-freeze delivery readiness; only **`SCENARIO-READINESS-X` = CLOSED** enables entry to the formal scenario program opened by this gate. **Path B:** entering scenario development is **not** authorization to spend on vendors, issue credentials, or operate a live vendor; scenarios requiring a **real provider/environment** must satisfy **Dimension B** live qualification (**`PROD-Q`** live slice, per integration) **before production use or external effect** (§2.0.3). **Remains BLOCKED while `ARCH-FREEZE` ≠ CLOSED**, **`SCENARIO-READINESS-X` ≠ CLOSED**, or **`ROADMAP-REPLAY-X` ≠ CLOSED**. `ARCH-FREEZE` = CLOSED alone is **insufficient**: also requires **`SCENARIO-READINESS-X` = CLOSED**, **`ROADMAP-REPLAY-X` = CLOSED**, **`DIST-SCALE-X` = CLOSED**, **`ENT-AUDIT-X` = CLOSED**, **canonical enterprise audit baseline exists**, **freeze-SHA enterprise audit = PASS**, and **unresolved platform-level architecture blockers discovered during `SCENARIO-READINESS-X` = 0**. **`PROD-Q` live slice** (**`PROD-Q-P1`**, **`PROD-Q-R1-R7-Q`** **NOT QUALIFIED**, **DIM6**/**DIM17**) must be **CLOSED** (or **N/A — WITH EVIDENCE** per integration outside frozen scope) before **production rollout** authorization at this gate. Scenarios must not compensate for unfrozen architecture gaps. Gate CLOSED only when all mandatory rows above (**`SCENARIO-FACTORY-X` excepted** — not a predecessor, §3.0.7b)—including `DIST-SCALE-X`, `EVOL-X`, `ARCH-FREEZE`, `SCENARIO-READINESS-X`, `DUP-X`, `ROADMAP-REPLAY-X`, and audit baseline evidence—are CLOSED with independent SHA evidence and no known enterprise blocker. Post-freeze scenario evolution must honor **`EVOL-X`** / **`FRZ-EVOL-*`** contracts via **`ENT-AUDIT-X`** (no scenario-local regression bypass). Transferred Scenario #24 capabilities remain **OPEN for Scenario #24** until each satisfies the cross-session return contract in §1.1. | **[ ] BLOCKED** |
```

Line 7 (header):

```text
**Scenario gate:** scenario work is **blocked** until all mandatory stages in this roadmap are independently closed (**`SCENARIO-FACTORY-X` excepted** — post-freeze product tooling, not a predecessor of `SCENARIO-GATE`; §3.0.7b), the **provider-neutral architecture freeze** (`ARCH-FREEZE`) is certified, and the final enterprise certification is complete — **excluding** the separately tracked **live integration/environment qualification slice** of `PROD-Q` per **Path B** (§1.2, §2.0.3). **`ARCH-FREEZE` ≠ unrestricted production readiness**; live provider/environment qualification remains mandatory before production use of the corresponding integration (§2.0.3). `SCENARIO-FACTORY-X` (§3.0.7b) is post-freeze **product tooling**. Scenarios it produces stay proposal-only or sandbox (LAB). Production use of any generated scenario requires the scenario programme opened by `SCENARIO-GATE`, a per-scenario production admission by its designated owner, and per-integration `PROD-Q` live qualification. **SFX stage closure admits no scenario to production.**
```

Line 267 (section 2.0.3, `ARCH-FREEZE` row):

```text
| **`ARCH-FREEZE`** | All mandatory roadmap stages **CLOSED**; all checklist **OPEN** = 0 | **Provider-neutral architecture scope** (Dimension **A**): all mandatory stages **CLOSED** except **`PROD-Q`** when **OPEN/BLOCKED only** for live slice; checklist **architecture-scoped** criteria **PASS** or **N/A — WITH EVIDENCE**; **live-scoped** `FRZ-PRD-*` / live portions of **`FRZ-SEC-04`** remain **OPEN** (see checklist Path B table) | **`ARCH-FREEZE` ≠ global production authorization**; **`SCENARIO-GATE` ≠ credential issuance** | Live-scoped criteria @ **`PROD-Q`** live gate + **`SCENARIO-GATE`** production-admission controls |
```

Line 582 is the `ARCH-FREEZE` row of section 3; its quantifier sentence is the anchor of the second AM-03 block (`mandatory roadmap OPEN = 0 and BLOCKED = 0 except PROD-Q ...`).

### 3.3 ARCH-FREEZE program (`ARCH_FREEZE_ROADMAP.md` `0e394fdae962`, MEP-AF2 `c6c7034c988b`, ledger `955f8b40e4a4`, RM499 map `cfff60abd317`)

| Source | Predecessor set before | After | AM |
|---|---|---|---|
| N1-N13, RM499 46 rows, FRZ requirements | AF closure conditions as written | unchanged. No file of the AF program is edited; AF owner ratifies that `INTELLIGENCE-X` is outside N1-N13 and the 46 rows (D-1) | none (record only) |
| Foundation binding | not defined | section 2: 46 rows preserved as mandatory AF predicates, S1 verdict only | AM-13 (owner record) |

### 3.4 Enterprise Campaign / EQO (`ENTERPRISE_CAMPAIGN_ROADMAP.md` `c2bc62980315`, criteria `e60b65b1dd54`, matrix `aa51b849dfca`)

| Item | Before | After | AM |
|---|---|---|---|
| EC closure predecessor set | EC-26 needs FCS/M3 produced by `ARCH-FREEZE` (so EC closure does not imply AF closure, and Campaign D is not a predecessor of AF closure) | unchanged | none |
| Intelligence dependency | none | `FOUNDATION-ACCEPTED` (and through `GATE-II-ENTRY` the W1+ part of `INTELLIGENCE-X`) follows `ARCH-FREEZE` and the scoped EC evidence of the section 2.2 binding (`EC-EVIDENCE-SCOPED`); full EC closure is not required (D-3a) | AM-01, AM-13 |
| C01-C25 classes (X-24) | classes held only in the old proposal and an uncommitted plan | section 2.2: 25 classes, committed source | AM-13 |

### 3.5 SFX R1/R2 (canonical `SCENARIO_FACTORY_ROADMAP.md` `43de946b31f2`; historical `SFX-MASTER-PLAN.md` `416501851641`, R2 amendments `69e8c86c97af` and `421bb0967d64`)

| Item | Before | After | AM |
|---|---|---|---|
| External gate of units SFX-U01..U37 (37 units) | `GATE-SFX-ENTRY` (26 units), `GATE-SFX-ENTRY` + `GATE-SEF-CONSUME` (11 units) | the same plus `GATE-INTELLIGENCE-CONSUME` in each of the 37 | AM-07, AM-08 |
| SFX-U38 (pre-implementation item) | no external gate | unchanged | none |
| `GATE-SFX-ENTRY` predicates | ARCH-FREEZE CLOSED; ADR-SFX-001..006 Accepted; OD-SFX-05, 09, 14; inventory re-pin; GEN set sealed; PF-3, PF-4 | unchanged; the additive gate is a separate external gate, not a new predicate inside it | AM-07 |
| Historical R1 (`SFX-P5+`, W3) and R2 (`R2-W3+`) IDs | gated by `GATE-SFX-ENTRY` | not modified. Each maps to units through the `Historical` row; the additive gate reaches them through the unit | none |
| Pre-freeze P0-P4 work | allowed (documentation, proposal-only) | unchanged. SFX-U01, SFX-U28 and SFX-U32 map pre-P5 items together with later ones: decision F-1 | F-1 |
| R1/R2 approval records | approved | not modified | none |
| HO-2 | human submit | unchanged. Source nodes: SFX roadmap line 95 (HO-2: binding until OD-SEF-R2 and SEF acceptance), line 44 (`BOUNDED_AUTONOMOUS` needs OD-SFX-R2-01, OD-SEF-R2 and SEF acceptance) and the units whose `Operator decision` row names OD-SEF-R2 (SFX-U22, SFX-U23, SFX-U25). The additive gate only adds a predecessor to those units (oracle N-6) | none |

### 3.6 SFX fast-start reference and II-FIND-12

| Item | Before | After | AM |
|---|---|---|---|
| Wave 6 packet section 4 item 4 | "start the sole mandatory predecessor of `SCENARIO-GATE` in parallel with `SEF-X` W1 and `SFX-W3`" | "start `SCENARIO-READINESS-X`, a required (not the only) predecessor of `SCENARIO-GATE`, in parallel with `SEF-X` W1 and the SFX work that `GATE-SFX-ENTRY` and `GATE-INTELLIGENCE-CONSUME` permit"; `SFX-W3` annotated as a historical wave label | AM-09 |
| Implementation handoff rows `W3 (P5)` (line 93) and "Minimal sequence (historical)" (line 117) | historical (handoff section 5 superseded) | annotation only, optional | AM-10 |
| READINESS predecessor sets | `ARCH-FREEZE` = CLOSED | unchanged: no INTELLIGENCE-X, SFX or SEF completion is added | none |

### 3.7 SEF (`ASF-SEF-MASTER-PLAN.md` `2bb03394ad2f`, SEF decision register)

| Item | Before | After | AM |
|---|---|---|---|
| OD-SEF-02 Option 3 | `SEF-X` parallel to `SCENARIO-READINESS-X` after `ARCH-FREEZE`; Option 4 not authorized | unchanged | none |
| Independent SEF engineering | `ARCH-FREEZE` = CLOSED only | unchanged: no edge from Intelligence into it | none |
| `GATE-SEF-CONSUME`, `GATE-SEF-FULL` | existing predicates | unchanged | none |
| Scoped consumption of shared Intelligence capabilities | not defined | node `SEF-INTELLIGENCE-ADOPTION-SCOPED` requires `GATE-INTELLIGENCE-CONSUME` and `SEF-ENGINEERING-INDEPENDENT` (master plan section 6.1: `G --> SEFA`, `SEF --> SEFA`); it does **not** require `GATE-SEF-CONSUME` (SFX's admission to agentic mode) and no SFX node is its ancestor (SFX roadmap line 141: SEF-X does not depend on SFX) | AM-06, AM-11 |
| `C-SEF-01` vs `C-SEF-01..03`, SEF-X membership in the SCENARIO-GATE set | open | open: F-3, F-4 | F-3, F-4 |

### 3.8 II-FIND-11 reconciliation contract (accepted R10; not executed)

Subject: `T-IGX-070-C.md` (blob `5bcbbb85ef42`), digest `5b15f41e` against expected `7c039ad2`. Six-point contract (proposal 7.1; historical G2 publication `f33501780a62ae82a718834b6521adc856ec9bfb`): the file changes only in a separate authorized batch, no backdating, the earlier digest stays recorded, the reconciliation names before and after digests. This package changes nothing in the file and sets no date on it (AM-12, an owner-batch proposal). The SFX Source Register records II-FIND-11 as open and unaffected by the SFX source set.

## 4. Dependency graph before and after

### 4.1 Mechanism

No existing repository checker covers the cross-program graph (`scripts/enterprise_audit` modules address other graphs and were not reused). A small reproducible check is committed: [`II-W0-06_dag_check.py.txt`](II-W0-06_dag_check.py.txt) (sha256 `7328217d106a37205f7310a63853c8ea7323eb307a52eefa6a85da229d87439f`), stored with a `.txt` suffix so the repository linters do not treat it as product code. Run from the repository root: `python -I docs/project/maintainers/qualification/intelligence_x/w0/II-W0-06_dag_check.py.txt .tmp/proof/IIS-W0-06`.

How it works:

1. **Before graph:** parsed from the sources: the global roadmap table (rows above `ARCH-FREEZE`, `ARCH-FREEZE` row quantifier and exceptions, `SCENARIO-GATE` row exceptions, `Depends on` clauses of later rows), the master plan (`Explicit dependencies` of 69 packages, wave entries, section 12 procedural nodes), and the SFX roadmap (per unit `Product input`, `External gate`, `Operator decision` rows; the HO-2 text).
2. **After graph:** the `amend` blocks of [`II-W0-06_PROPOSED_AMENDMENTS.md`](II-W0-06_PROPOSED_AMENDMENTS.md) are applied to in-memory copies of those sources (every anchor must match exactly once) and the same parser is run again. The overlay edges are therefore what the amendment **text** says, not typed into the script. Edges that no amendment text states are the fixed anchors (`ARCH-FREEZE -> EC-CLOSURE`, `ARCH-FREEZE -> GATE-SFX-ENTRY`, `SEF-X -> GATE-SEF-CONSUME`, `ARCH-FREEZE -> SEF-ENGINEERING-INDEPENDENT`), present identically in both graphs.
3. **Equality check:** the edge set (after minus before) must equal the `edges` block at the end of this record, and no edge may be removed. The check fails on any extra or missing edge (mutation run below).
4. **Acyclicity:** Kahn's topological sort (all nodes consumed means acyclic) on both graphs.
5. **Oracles and mutations:** section 6. Each negative oracle is re-run on mutated copies; the mutation must make it fail.

### 4.2 Result (raw output: `II-W0-06_dag_check_result.json`, sha256 `664b4685ba5470ba1e0415993c2bf3bf647d342e2a11c46ab14793fa542fd5be`)

| Graph | Nodes | Edges | Acyclic |
|---|---|---|---|
| Before | 280 | 783 | yes |
| After | 305 | 848 | yes |

Added edges: 65, removed: 0. Declared set equals added set: `true`. Overall `ok`: `true`. The added edges are the 37 `GATE-INTELLIGENCE-CONSUME -> SFX-U01..U37` edges, the 22 `EQO-Cnn -> EC-EVIDENCE-SCOPED` edges and the six listed in section 4.3 as non-SFX, non-class edges; `edges_before.tsv` (sha256 `334ca649d599a6975fbdb5196a6ae6b1d345b844d24dfc1a6e5c9a15e6e96d07`) and `edges_after.tsv` (sha256 `135908fc3c6980113deb0286526b999eaf99c591d0dd86cfec42df7fc493a69b`) regenerate from the command above (LF-normalized files, under `.tmp/proof/IIS-W0-06/`).

Record consistency: the numbers and the sha256 values of this section are checked by `python -I <script> --verify-record` (it recomputes the sha256 of the committed script and `_result.json`, compares the committed JSON with the figures above, and compares the `edges` block to the committed `added_edges`). Run it after any change.

### 4.3 Declared overlay edges (machine-checked against the graph)

The block below is parsed by the script. Every line is an edge that the amendment text introduces; nothing else may be added.

```edges
ARCH-FREEZE -> FOUNDATION-ACCEPTED
EC-EVIDENCE-SCOPED -> FOUNDATION-ACCEPTED
EQO-C01 -> EC-EVIDENCE-SCOPED
EQO-C02 -> EC-EVIDENCE-SCOPED
EQO-C03 -> EC-EVIDENCE-SCOPED
EQO-C04 -> EC-EVIDENCE-SCOPED
EQO-C05 -> EC-EVIDENCE-SCOPED
EQO-C07 -> EC-EVIDENCE-SCOPED
EQO-C08 -> EC-EVIDENCE-SCOPED
EQO-C09 -> EC-EVIDENCE-SCOPED
EQO-C10 -> EC-EVIDENCE-SCOPED
EQO-C11 -> EC-EVIDENCE-SCOPED
EQO-C12 -> EC-EVIDENCE-SCOPED
EQO-C13 -> EC-EVIDENCE-SCOPED
EQO-C14 -> EC-EVIDENCE-SCOPED
EQO-C15 -> EC-EVIDENCE-SCOPED
EQO-C16 -> EC-EVIDENCE-SCOPED
EQO-C17 -> EC-EVIDENCE-SCOPED
EQO-C18 -> EC-EVIDENCE-SCOPED
EQO-C19 -> EC-EVIDENCE-SCOPED
EQO-C20 -> EC-EVIDENCE-SCOPED
EQO-C21 -> EC-EVIDENCE-SCOPED
EQO-C22 -> EC-EVIDENCE-SCOPED
EQO-C23 -> EC-EVIDENCE-SCOPED
GATE-II-ENTRY -> INTELLIGENCE-X
GATE-INTELLIGENCE-CONSUME -> SCENARIO-FACTORY-X
GATE-INTELLIGENCE-CONSUME -> SEF-INTELLIGENCE-ADOPTION-SCOPED
GATE-INTELLIGENCE-CONSUME -> SFX-U01
GATE-INTELLIGENCE-CONSUME -> SFX-U02
GATE-INTELLIGENCE-CONSUME -> SFX-U03
GATE-INTELLIGENCE-CONSUME -> SFX-U04
GATE-INTELLIGENCE-CONSUME -> SFX-U05
GATE-INTELLIGENCE-CONSUME -> SFX-U06
GATE-INTELLIGENCE-CONSUME -> SFX-U07
GATE-INTELLIGENCE-CONSUME -> SFX-U08
GATE-INTELLIGENCE-CONSUME -> SFX-U09
GATE-INTELLIGENCE-CONSUME -> SFX-U10
GATE-INTELLIGENCE-CONSUME -> SFX-U11
GATE-INTELLIGENCE-CONSUME -> SFX-U12
GATE-INTELLIGENCE-CONSUME -> SFX-U13
GATE-INTELLIGENCE-CONSUME -> SFX-U14
GATE-INTELLIGENCE-CONSUME -> SFX-U15
GATE-INTELLIGENCE-CONSUME -> SFX-U16
GATE-INTELLIGENCE-CONSUME -> SFX-U17
GATE-INTELLIGENCE-CONSUME -> SFX-U18
GATE-INTELLIGENCE-CONSUME -> SFX-U19
GATE-INTELLIGENCE-CONSUME -> SFX-U20
GATE-INTELLIGENCE-CONSUME -> SFX-U21
GATE-INTELLIGENCE-CONSUME -> SFX-U22
GATE-INTELLIGENCE-CONSUME -> SFX-U23
GATE-INTELLIGENCE-CONSUME -> SFX-U24
GATE-INTELLIGENCE-CONSUME -> SFX-U25
GATE-INTELLIGENCE-CONSUME -> SFX-U26
GATE-INTELLIGENCE-CONSUME -> SFX-U27
GATE-INTELLIGENCE-CONSUME -> SFX-U28
GATE-INTELLIGENCE-CONSUME -> SFX-U29
GATE-INTELLIGENCE-CONSUME -> SFX-U30
GATE-INTELLIGENCE-CONSUME -> SFX-U31
GATE-INTELLIGENCE-CONSUME -> SFX-U32
GATE-INTELLIGENCE-CONSUME -> SFX-U33
GATE-INTELLIGENCE-CONSUME -> SFX-U34
GATE-INTELLIGENCE-CONSUME -> SFX-U35
GATE-INTELLIGENCE-CONSUME -> SFX-U36
GATE-INTELLIGENCE-CONSUME -> SFX-U37
SEF-ENGINEERING-INDEPENDENT -> SEF-INTELLIGENCE-ADOPTION-SCOPED
```

Edge provenance: `ARCH-FREEZE -> FOUNDATION-ACCEPTED`, `EC-EVIDENCE-SCOPED -> FOUNDATION-ACCEPTED` from the AM-01 row sentence "`FOUNDATION-ACCEPTED` requires `II-W0-06`, `ARCH-FREEZE` and `EC-EVIDENCE-SCOPED`"; the 22 `EQO-Cnn -> EC-EVIDENCE-SCOPED` edges from the next AM-01 sentence (the classes are parsed from section 2.2 by oracle P-2b) (`II-W0-06 -> FOUNDATION-ACCEPTED` already exists in master plan section 12); `GATE-II-ENTRY -> INTELLIGENCE-X` from the AM-01 `Depends on` clause; `GATE-INTELLIGENCE-CONSUME -> SCENARIO-FACTORY-X` from AM-05; the 37 unit edges from AM-08; the two `SEF-INTELLIGENCE-ADOPTION-SCOPED` edges from AM-11.

## 5. Finite criteria manifest and document digests

### 5.1 Criteria manifest (finite, closed: M-01..M-09)

The adoption is complete when, and only when, these rows are all recorded. Historical predicates are preserved as written in the sources; none is rewritten.

| ID | Criterion | Evidence | State |
|---|---|---|---|
| M-01 | Foundation binding (46 RM499 rows, MEP-AF2 N1-N13 by reference, 25 C-rows) approved at S1 | section 2; AF and EQO owner records; Operator | PROPOSED |
| M-02 | Roadmap registration and quantifier exclusions (AM-01..AM-04) ratified | section 3.1, 3.2 | PROPOSED |
| M-03 | SFX additive gate in unit terms (AM-05, AM-07, AM-08), F-1 and F-2 decided | section 3.5 | PROPOSED |
| M-04 | SEF scoped consumption (AM-06, AM-11), F-3 and F-4 decided | section 3.7 | PROPOSED |
| M-05 | II-FIND-12 wording (AM-09) | section 3.6 | PROPOSED |
| M-06 | II-FIND-11 reconciliation by a separate owner batch (AM-12) | section 3.8 | PROPOSED |
| M-07 | DAG before and after acyclic; declared overlay edges equal the graph difference; every negative oracle fails under its mutation | sections 4, 6 | CHECKED (this branch) |
| M-08 | Digest table complete (before and after if applied) and no silent change | section 5.2 | CHECKED (this branch) |
| M-09 | MP section 4 items preserved or reconciled (section 10) | section 10 | PROPOSED |

No other criterion is part of the manifest. S2 and S3 are outside it.

### 5.2 Digests of every document the overlays touch (before = base; after = what the proposed amendments would produce, computed by the check)

`Blob` is `git rev-parse HEAD:<path>` (12 characters); `SHA-256` is the first 16 characters of `sha256sum`. "After if applied" is computed by the check from the in-memory copies (`digests` in the result JSON): the digest the file would have if the proposed blocks were applied verbatim. It is not a claim that anything was applied: the files at the base are unchanged and the owner records the real after-digest when applying. Documents with prose-only amendments (AM-10, AM-12) have no mechanical after-digest.

| Document | Blob | SHA-256 (16) | Touched by | Before -> after if applied (blob / sha256-16) |
|---|---|---|---|---|
| `docs/project/maintainers/plans/PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md` | `450c54a22b19` | `952b190757b7dfb1` | AM-01..AM-06 | `450c54a22b19` / `952b190757b7dfb1` -> `ac920d25aae0` / `7e305085576b6e5f` |
| `docs/project/maintainers/qualification/ARCH_FREEZE_ROADMAP.md` | `0e394fdae962` | `af0237ec9082a5b0` | none (record only) | unchanged |
| `.../arch_freeze_program/MEP-AF2_v2.1.md` | `c6c7034c988b` | `c7ad43f1fe22e3de` | none | unchanged |
| `.../arch_freeze_program/ARCH_FREEZE_NODE_LEDGER.md` | `955f8b40e4a4` | `3eaa57aaec70b813` | none | unchanged |
| `.../arch_freeze_program/RM499_ENTRY_MAP.md` | `cfff60abd317` | `b1c9b733b20c1bf9` | none | unchanged |
| `docs/project/maintainers/qualification/ENTERPRISE_CAMPAIGN_ROADMAP.md` | `c2bc62980315` | `c55daaef729a9ad6` | none | unchanged |
| `docs/project/maintainers/qualification/ENTERPRISE_CAMPAIGN_CLOSURE_CRITERIA.md` | `e60b65b1dd54` | `36676b389c024e27` | none (cited as C01-C25 source) | unchanged |
| `.../eqo_closure/EQO_MASTER_CLOSURE_MATRIX.md` | `aa51b849dfca` | `7daa1e227e9da047` | none | unchanged |
| `docs/project/maintainers/qualification/SCENARIO_FACTORY_ROADMAP.md` | `43de946b31f2` | `92c9f5b4fd52e17e` | AM-07, AM-08 | `43de946b31f2` / `92c9f5b4fd52e17e` -> `4498dd4c0536` / `6c88bae79297df21` |
| `governance/tickets/plans/SFX-MASTER-PLAN.md` | `416501851641` | `62f674c2d645a080` | none (superseded as SFX source; not edited) | unchanged |
| `.../scenario_factory_x/SFX_WAVE6_ENTRY_DECISION_PACKET.md` | `17c47bb46341` | `56b3fae0fd8ece10` | AM-09 | `17c47bb46341` / `56b3fae0fd8ece10` -> `a31984ec52e7` / `36fb117f9c20c1a6` |
| `.../scenario_factory_x/SFX_IMPLEMENTATION_HANDOFF.md` | `0a1b52802f61` | `6e5d323780e527e1` | AM-10 (optional) | prose-only; owner records |
| `.../scenario_factory_x/r2/SFX_R2_WBS_DAG_AMENDMENT.md` | `69e8c86c97af` | `03574cebe224efa4` | none (historical) | unchanged |
| `.../scenario_factory_x/r2/SFX_R2_SEF_CROSS_PROGRAM_AMENDMENT.md` | `421bb0967d64` | `8925f7cc661dc8bd` | none (historical) | unchanged |
| `governance/tickets/plans/ASF-SEF-MASTER-PLAN.md` | `2bb03394ad2f` | `db3386be2b139e43` | AM-11 | `2bb03394ad2f` / `db3386be2b139e43` -> `1ad04b09f5f4` / `b61688acba6f4885` |
| `governance/tickets/plans/INTELLIGENCE-X-MASTER-PLAN.md` | `03ed43dc12f3` | `b99118260b31e462` | none (already states the binding) | unchanged |
| `governance/tickets/T-IGX-070-C.md` | `5bcbbb85ef42` | `b05bde2a08d688f4` | AM-12 (separate batch) | separate batch; owner records |
| `governance/tickets/T-IGX-079-F.md` | `fe5fa60758fd` | `5a5c6de70483caf1` | none (acceptance record, historical) | unchanged |
| `governance/tickets/plans/PLAN_T-IGX-079-F.md` | `ab8227f3756f` | `c89c189c543164a4` (full digest `c89c189c543164a4...7086f0` confirmed) | none (historical plan, not edited) | unchanged |
| `.../eqo_closure/runs/ec_acceleration_03_4dc76c0e/C01_C25_ACCOUNTING.json` | `30b221f68d6c` | `bc1863c45df998c4` | none (EC03 evidence locator of section 2.2) | unchanged |
| `.../w0/II-W0-06_DEPENDENCY_ADOPTION_PROPOSAL.md` | `9584309d9331` | `5ea88c9d1ddcb5ea` | none (kept as history) | unchanged |

No document in this table is changed by this PR (the `after` column is a proposal, produced in memory). The only changes are the new records and the check script under `docs/project/maintainers/qualification/intelligence_x/w0/`.

## 6. Oracles

All graph oracles are computed by the check on the graphs parsed from the sources and the amended in-memory copies (section 4); the keys below are the keys of `oracle` in `II-W0-06_dag_check_result.json`. A graph oracle is `PASS` only if the key is true there.

### 6.1 Positive

| # | Oracle (spec IIS-W0-06) | Evidence | Result |
|---|---|---|---|
| P-1 | Scoped SEF consumption requires Intelligence and independent SEF work, not SFX admission | key `P-1_scoped_SEF_requires_both`: predecessors of `SEF-INTELLIGENCE-ADOPTION-SCOPED` are exactly `GATE-INTELLIGENCE-CONSUME`, `SEF-ENGINEERING-INDEPENDENT` | PASS (proposal) |
| P-2 | `INTELLIGENCE-X` follows Foundation: W1+ needs `GATE-II-ENTRY`, which needs `FOUNDATION-ACCEPTED`, which needs `II-W0-06`, `ARCH-FREEZE`, `EC-EVIDENCE-SCOPED` (the 22 REQUIRED/SCOPED classes) | keys `P-2_FOUNDATION-ACCEPTED_requires`, `P-2b`, `P-3_INTELLIGENCE-X_requires_GATE-II-ENTRY` | PASS (proposal) |
| P-3 | SFX-P5+ requires both entry conditions after adoption | key `P-4_SFX_gated_units_additive`: all 37 gated units gain exactly `GATE-INTELLIGENCE-CONSUME` and keep `GATE-SFX-ENTRY`; key `P-5_SFX-U38_unchanged` | PASS (proposal) |
| P-4 | Independent SEF work preserved | keys `N-9_independent_SEF_engineering_has_no_Intelligence_ancestor`, `N-7_SFX_not_ancestor_of_SEF-X` | PASS |
| P-5 | Approved finite criteria manifest | section 5.1 (9 rows, closed) | PREPARED; approval is an owner act |
| P-6 | Affected owners reconcile II-FIND-11/12 | AM-09, AM-12 prepared; section 7 | PREPARED; reconciliation is an owner act |
| P-7 | Overlays preserve historical predicates and digests | keys `P-7_additive_amendments_keep_historical_text`, `N-2_no_silent_removal`, `N-3a`, `N-4a`; section 5.2 | PASS |
| P-8 | Results: before/after DAG, digests, Foundation binding, reconciliation records, exact predecessor sets | sections 4, 5, 2, 3.8, 3.1-3.7 | PASS (prepared) |

### 6.2 Negative (the item must reject)

| # | Rejected condition | Evidence | Result |
|---|---|---|---|
| N-1 | Dependency cycle | keys `N-1_acyclic_before`, `N-1_acyclic_after` (Kahn); mutations M2, M3, M5 produce cycles | PASS |
| N-2 | Silent digest change | section 5.2 lists every touched document with before and after-if-applied digests; this PR edits none of them (`git diff` of the PR touches only the new records); key `N-2_no_silent_removal` (no edge removed); the plan digest `c89c189c...` is re-computed and unchanged | PASS |
| N-3 | Expansion of ARCH-FREEZE | keys `N-3a` (predecessor set parsed before and after the amendments is identical), `N-3b` (`INTELLIGENCE-X` is not an ancestor), `N-3c` (the only new successor is `FOUNDATION-ACCEPTED`); M13 shows N-3a and N-3b fail when the exclusion text is removed | PASS |
| N-4 | Expansion of SCENARIO-GATE | keys `N-4a` (predecessor set identical, 129 members), `N-4b` (no Intelligence node is an ancestor); `P-6` (`SCENARIO-FACTORY-X` stays excepted) | PASS |
| N-5 | Actual `GATE-II-ENTRY` (or AF, `FOUNDATION-ACCEPTED`) as a prerequisite of W0 | keys `N-5a` (no W0 package has `ARCH-FREEZE`, `GATE-II-ENTRY`, `FOUNDATION-ACCEPTED` or `INTELLIGENCE-X` among its ancestors), `N-5b`. The Operator's order and the spec both confirm that actual AF/EC satisfaction is not required | PASS |
| N-6 | Bypass of HO-2 | keys `N-6a` (`HO-2-RELEASE` still needs exactly `OD-SEF-R2` and `SEF-ACCEPTANCE`), `N-6b` (the units SFX-U22, SFX-U23, SFX-U25 that name OD-SEF-R2 keep `OD-SEF-R2`, `OD-SFX-R2-01`, `SEF-ACCEPTANCE` and gain only `GATE-INTELLIGENCE-CONSUME`), `N-6c` (no Intelligence node precedes `HO-2-RELEASE`); `GATE-INTELLIGENCE-CONSUME` is an additional condition on those units, never a substitute | PASS |
| N-7 | SEF made dependent on SFX or on SFX admission | keys `N-7`, `N-8_scoped_SEF_not_after_GATE-SEF-CONSUME` | PASS |
| N-11 | Full `EC-CLOSURE` silently required by `FOUNDATION-ACCEPTED` (contradicting R5 and D-3) | key `N-10_full_EC-CLOSURE_not_required_by_FOUNDATION-ACCEPTED`; M14 makes it fail; section 3.1 and D-3a | PASS |
| N-8 | Undefined criteria | Every one of the 46 + 25 rows has ID, owner, source, scope, accepted limitations, required verdict, locator, pending status (sections 2.1, 2.2); the 13 N rows carry the same fields with `Coverage by RM499 rows` in place of accepted limitations: their limitation is none (bound by reference, no weaker form) (section 2.1.1); SCOPED obligations are enumerated in the pinned manifest | PASS |
| N-9 | Inferred acceptance | All verdicts are proposals; no evidence cell is a pass; R4-R11 are cited as given, with re-ratification requested | PASS |
| N-10 | Missing authority | Each amendment names its ratifier (section 7); nothing is applied | PASS |

### 6.3 Mutation runs (each negative control can fail)

Each run changes the amended copies or the after edge set and re-evaluates the oracles; the named oracle must turn false. `control can fail` is true only if every expected oracle failed.

| Run | Mutation | Oracles that failed | Control can fail |
|---|---|---|---|
| M10 | SFX unit precedes SEF-X | `N-4b_no_Intelligence_node_ancestor_of_SCENARIO-GATE`, `N-7_SFX_not_ancestor_of_SEF-X`, `N-9_independent_SEF_engineering_has_no_Intelligence_ancestor` | yes |
| M11 | Intelligence gate before independent SEF engineering | `N-9_independent_SEF_engineering_has_no_Intelligence_ancestor` | yes |
| M12 | SCENARIO-FACTORY-X predecessor of SCENARIO-GATE | `N-4a_SCENARIO-GATE_predecessors_unchanged`, `N-4b_no_Intelligence_node_ancestor_of_SCENARIO-GATE`, `P-6_SCENARIO-FACTORY-X_not_SCENARIO-GATE_predecessor` | yes |
| M13 | INTELLIGENCE-X row above ARCH-FREEZE with AM-02 and AM-03 text removed | `N-3a_ARCH-FREEZE_predecessors_unchanged`, `N-3b_INTELLIGENCE-X_not_ancestor_of_ARCH-FREEZE`, `N-4b_no_Intelligence_node_ancestor_of_SCENARIO-GATE`, `N-9_independent_SEF_engineering_has_no_Intelligence_ancestor`, `P-3_INTELLIGENCE-X_requires_GATE-II-ENTRY` | yes |
| M14 | full EC-CLOSURE required by FOUNDATION-ACCEPTED | `N-10_full_EC-CLOSURE_not_required_by_FOUNDATION-ACCEPTED`, `P-2_FOUNDATION-ACCEPTED_requires` | yes |
| M15 | scoped EC class dropped | `P-2b_EC-EVIDENCE-SCOPED_requires_exactly_the_REQUIRED_and_SCOPED_classes` | yes |
| M1 | INTELLIGENCE-X row above SCENARIO-GATE without quantifier exclusions | `N-4a_SCENARIO-GATE_predecessors_unchanged`, `N-4b_no_Intelligence_node_ancestor_of_SCENARIO-GATE` | yes |
| M2 | INTELLIGENCE-X before ARCH-FREEZE | `N-1_acyclic_after`, `N-3a_ARCH-FREEZE_predecessors_unchanged`, `N-3b_INTELLIGENCE-X_not_ancestor_of_ARCH-FREEZE`, `N-4b_no_Intelligence_node_ancestor_of_SCENARIO-GATE`, `N-9_independent_SEF_engineering_has_no_Intelligence_ancestor` | yes |
| M3 | INTELLIGENCE-X before FOUNDATION-ACCEPTED (review HIGH) | `N-1_acyclic_after`, `P-2_FOUNDATION-ACCEPTED_requires` | yes |
| M4 | INTELLIGENCE-X member of ARCH-FREEZE set | `N-1_acyclic_after`, `N-3a_ARCH-FREEZE_predecessors_unchanged`, `N-3b_INTELLIGENCE-X_not_ancestor_of_ARCH-FREEZE`, `N-4b_no_Intelligence_node_ancestor_of_SCENARIO-GATE`, `N-9_independent_SEF_engineering_has_no_Intelligence_ancestor` | yes |
| M5 | GATE-II-ENTRY prerequisite of II-W0-06 | `N-1_acyclic_after`, `N-5a_W0_packages_not_after_ARCH-FREEZE_GATE-II-ENTRY_FOUNDATION-ACCEPTED`, `N-5b_GATE-II-ENTRY_not_ancestor_of_II-W0-06` | yes |
| M6 | ARCH-FREEZE prerequisite of II-W0-06 | `N-3c_ARCH-FREEZE_new_successors_only_declared`, `N-5a_W0_packages_not_after_ARCH-FREEZE_GATE-II-ENTRY_FOUNDATION-ACCEPTED` | yes |
| M7 | Intelligence releases HO-2 | `N-6a_HO-2_release_predecessors_unchanged`, `N-6c_Intelligence_cannot_release_HO-2` | yes |
| M8 | Intelligence gate replaces OD-SEF-R2 on autonomy unit | `N-2_no_silent_removal`, `N-6b_autonomy_units_only_additive_gate` | yes |
| M9 | scoped SEF requires GATE-SEF-CONSUME | `N-8_scoped_SEF_not_after_GATE-SEF-CONSUME`, `P-1_scoped_SEF_requires_both` | yes |
| M16 | one undeclared extra overlay edge (`GATE-INTELLIGENCE-CONSUME -> SFX-U38`) | declared-edge equality check: `True` (detected) | yes |

M13 is the text-level proof for N-3: the `INTELLIGENCE-X` row is placed above `ARCH-FREEZE` and AM-02 and AM-03 (the quantifier exclusions) are removed from the amendment text, the quantifier parse then puts `INTELLIGENCE-X` into the `ARCH-FREEZE` predecessor set and N-3a and N-3b fail because of the text. M14 and M15 show that N-10 and P-2b can fail. M3 is the review's HIGH finding: `INTELLIGENCE-X` placed before `FOUNDATION-ACCEPTED` makes a cycle and is rejected. M1 moves the `INTELLIGENCE-X` row above `SCENARIO-GATE` without the quantifier exclusions (AM-02..AM-04) and shows why the exclusions and the placement after `SCENARIO-GATE` are both needed.

## 7. Decisions for the Operator and program owners

All roles are presently held by one person; the independence owed under the earlier approvals (R4-R11 were given on pre-rebase texts) is requested again here as re-ratification on the rebased texts. Recommendation for every row: **ratify as proposed** unless noted.

| ID | Decision | Ratifier | Recommendation |
|---|---|---|---|
| D-1 | Foundation binding S1: the 46 RM499 rows stay mandatory AF predicates, MEP-AF2 N1-N13 are bound by reference through `ARCH-FREEZE` = CLOSED, and `INTELLIGENCE-X` is outside both (AM-13). The AF owner also says whether N5-N13 need explicit rows | Operator and ARCH-FREEZE owner | Ratify. Record separately from S2 |
| D-2 | Roadmap registration of `INTELLIGENCE-X` after `SCENARIO-GATE` and the three quantifier exclusions (AM-01..AM-04). The Operator's authorization is required because roadmap section 2.2 reserves a new canonical stage row to the Operator | Operator, roadmap owner and ARCH-FREEZE owner | Ratify; place the row after `SCENARIO-GATE` (F-5) so the "rows above" quantifiers are untouched |
| D-3a | Whether `FOUNDATION-ACCEPTED` needs scoped EC evidence (`EC-EVIDENCE-SCOPED`, this package, consistent with R5, master plan section 6.1 "EC/EQO evidence" and the specification's Foundation row) or the full `EC-CLOSURE` (stricter; contradicts the SCOPED/INHERITED/NO_ADDITIONAL_GATE classes of D-3) | Operator and EQO owner | Scoped, as proposed; choose full closure only by an explicit decision |
| D-3 | C01-C25 classes, required verdicts and the finite SCOPED manifest (section 2.2, 2.3), including that the manifest bindings were re-verified | Operator and EQO / Enterprise Campaign owner | Ratify on the committed criteria file; keep FA-G-05 as an open II-W0-05 residual |
| D-4 | Additive gate in unit terms for the 37 units (AM-07, AM-08) | SFX owner | Ratify |
| D-4a | SFX-U01, SFX-U28 and SFX-U32 (F-1): each whole unit takes the additive gate, or the SFX owner splits it | SFX owner | Whole unit; a split changes the accepted unit structure |
| D-4b | The 11 units with both `GATE-SEF-CONSUME` and the additive gate (F-2): both external gates apply | SFX + SEF owners | Both apply, independent edges |
| D-5 | SEF scoped consumption (AM-06, AM-11): `GATE-INTELLIGENCE-CONSUME` plus independent SEF work, no `GATE-SEF-CONSUME`, no SFX node; independent SEF engineering has no Intelligence prerequisite | SEF owner | Ratify |
| D-5a | `C-SEF-01` vs `C-SEF-01..03` (F-3) and SEF-X membership in the SCENARIO-GATE set (F-4) | SEF owner (F-3), Roadmap owner (F-4) | Resolve in the same ratification records; this package keeps SEF-X in the set (conservative) |
| D-6 | II-FIND-12 wording "required, not only" with `SFX-W3` annotated historical (AM-09, AM-10) | Roadmap owner + SFX owner | Ratify AM-09; AM-10 optional |
| D-7 | II-FIND-11 reconciliation of `T-IGX-070-C` in its own authorized batch, no backdating (AM-12) | Governance owner + SFX owner | Separate batch, after D-1..D-6 |
| D-8 | Re-ratification of R4-R11 on the rebased texts, and an independent reader for the elevated or reserved parts | Operator | Operator ratifies; any independent reader is the Operator's choice |
| D-9 | Executing the adoption (applying the amendments in the owners' documents) | Operator, then each owner | After D-1..D-8. The adoption does not wait for ARCH-FREEZE closure; actual satisfaction (S2) and `FOUNDATION-ACCEPTED` (II-W0-07) do |

## 8. Protected-path check

`governance/merge_policy/protected_paths.yaml` was matched against every file this PR adds: all five new files sit under `docs/project/maintainers/qualification/intelligence_x/w0/`. None matches an `operator_reserved` or `elevated` entry (the check expands every path or pattern string in the policy and tests exact, directory-prefix and glob matches; zero hits). The files listed in section 5.2 as "Touched by AM-..." were not edited; the delivery specification (operator_reserved) was only read. If an owner later applies an amendment, the guard class of that edit is evaluated then; the specification files, the SFX roadmap and the roadmap are reference documents, and the register stays untouched here.

## 9. Validation

| Check | Result |
|---|---|
| DAG check re-run (command in 4.1) | `ok: true`: acyclic before and after, declared edges equal the graph difference, every oracle true, every mutation makes its oracle fail |
| `git diff --check` | clean |
| `igx_gov prepush` | see the PR description |
| Plan digest | `sha256sum` of the plan file equals `c89c189c543164a4...7086f0` |
| Manifest bindings | 11 of 11 pinned blobs match at the base |

## 10. Master plan section 4: items to preserve or reconcile

Source: `INTELLIGENCE-X-MASTER-PLAN.md` @ `03ed43dc12f3`, section 4 (lines 95-105). "Preserved" means no amendment of this package edits the item; "reconciled" means an amendment edits only the wording named.

| Item (MP section 4) | Treatment | Where |
|---|---|---|
| Register `INTELLIGENCE-X` after `ARCH-FREEZE` and required EC acceptance; except it from the `ARCH-FREEZE` and `SCENARIO-GATE` quantifiers; preserve previous predecessor sets, Path B and `PROD-Q` | Reconciled: row after `SCENARIO-GATE`; `FOUNDATION-ACCEPTED` needs `ARCH-FREEZE` and scoped EC evidence (`EC-EVIDENCE-SCOPED`); `PROD-Q` wording kept (AM-03 is additive) | AM-01..AM-04, oracles N-3, N-4, P-7 |
| Additional scoped SFX-P5+ gate by an approved versioned overlay with explicit precedence | Reconciled in unit terms: `GATE-INTELLIGENCE-CONSUME` on the 37 `GATE-SFX-ENTRY` units | AM-05, AM-07, AM-08 |
| `GATE-SFX-FULL` | Preserved: evaluated by SFX-U36, never an entry condition (SFX roadmap line 134); no amendment touches it | AM-07 note |
| HO-2, CON-N-01, OD-SEF-R2, OD-SFX-R2-01 | Preserved; the autonomy units gain only an additive predecessor | oracle N-6 |
| OD-SEF-02 Option 3 | Preserved | section 3.7 |
| `GATE-SEF-CONSUME` | Preserved with its SFX section 3.3 predicates; no Intelligence-to-SEF edge into it | oracles N-7, N-8 |
| `GATE-SEF-FULL` and scoped B6 | Preserved as SEF concerns; scoped Intelligence adoption by SEF needs consumer qualification and is a separate SEF act | section 3.7, AM-11 |
| Assisted REF-1 slice | Preserved: the REF-1 problem text and the PF-3 walkthrough stay a predicate of `GATE-SFX-ENTRY` (SFX roadmap line 132), not edited | section 3.5 |
| SFX ADR and OD prerequisites and the intake contract | Preserved: `GATE-SFX-ENTRY` predicates unchanged; the additive gate is a separate external gate | section 3.5, AM-07 |
| Packet and handoff W3/P5 start language | Reconciled: packet wording (AM-09), handoff annotation (AM-10) | section 3.6 |
| Roadmap ledger and section 3.0.7b | Reconciled: ledger row for `INTELLIGENCE-X` (AM-01); 3.0.7b dependency sentence (AM-05); `Position` kept | section 3.2 |
| Product-specific production admission | Preserved: unchanged | not touched |
