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
| No INTELLIGENCE-X stage in the global roadmap; no edge INTELLIGENCE-X to ARCH-FREEZE or SCENARIO-GATE | Re-checked in the roadmap blob below |

### 1.2 Stale (corrected in this package)

| # | Stale item | Was | Is now | Consequence |
|---|---|---|---|---|
| G1 | Global roadmap pin | `804a0c64` (proposal), `58935c06` (annex) | `450c54a22b19` | All quantifier sites re-located (section 3.2). Set Q (stages above `ARCH-FREEZE`) is 161 rows at this blob (annex: 159), recomputed mechanically |
| G2 | MEP-AF2 pin | `4a58e89a` / `25e9b650` | `c6c7034c988b` | Re-pinned in section 5.2 |
| G3 | AF node ledger pin | `ba3b5816` / `42fae6d3` | `955f8b40e4a4` | Re-pinned |
| G4 | EQO closure matrix pin | `cdca8296` | `aa51b849dfca` | Re-pinned; per-row statuses are not copied (status is not satisfaction) |
| G5 | C01-C25 source | uncommitted Cursor plan path `C:\Users\XPS\.cursor\plans\eqo_closure_master_7499b85e.plan.md` (SHA-256 `a7b0c49d3bdd...`) | repo file `ENTERPRISE_CAMPAIGN_CLOSURE_CRITERIA.md` blob `e60b65b1dd54`, which records that same SHA-256 as its provenance | The binding now cites a committed source. The Cursor path is dropped |
| G6 | Master plan pin in the proposal | `ce7d248c` | `03ed43dc12f3` | Proposal claim `SOURCE_DRIFT: none` is false at the base; the annex already noted the drift |
| G7 | Plan self-pin in the proposal | blob `88cfdf51`, digest `23a1c98d` | blob `ab8227f3756f`, digest `c89c189c...` | Superseded by the approved plan |
| G8 | `T-IGX-079-F.md` pin | `1961188d` (annex) | `fe5fa60758fd` | Ticket drifted after the annex; R4-R11 text re-read, unchanged in substance |
| G9 | Proposal section 9 shows `PLAN_PENDING` / `PENDING` rows | pending | Register row II-W0-06: `plan_approved`, adoption not executed, open; the ticket records R4-R11 accepted | Section 7 replaces the proposal's decision matrix 9.5 |
| G10 | `PLAN_T-IGX-079-F.md` steps Q01-Q03, Q09 and lifecycle (`plan_pending`, `Approved:`) | depend on validators and the lifecycle removed in PR #1345 | no such mechanism exists | The plan's documentary intent is kept; its execution path is replaced by this package plus owner ratification recorded in the PR or an owner record. The plan is not edited |
| G11 | SFX roadmap model | SFX-P5+, `SFX-Wn`, R2 `R2-Wn-nn`, handoff section 5 | canonical `SCENARIO_FACTORY_ROADMAP.md` (blob `43de946b31f2`, ACCEPTED, 38 outcome units `SFX-U01..SFX-U38`); R1/R2 IDs are historical, mapped by each unit's `Historical` row; the master plan is superseded for SFX source of truth by `OD-SFX-ROADMAP-ACCEPTANCE` | The overlay is re-expressed in units (section 3.5). "SFX-P5+" equals the 37 units whose `External gate` contains `GATE-SFX-ENTRY` (all but SFX-U38) |
| G12 | Fast-start wording | packet 4 item 4 says READINESS starts "the sole mandatory predecessor of SCENARIO-GATE ... in parallel with SEF-X W1 and SFX-W3" | unchanged text; `SFX-W3` has no meaning in the unit model | II-FIND-12 amendment must also re-point or annotate `SFX-W3` (section 3.6) |
| G13 | SFX master plan blob | `41650185` | unchanged, but no longer the SFX source of truth (SFX source register 2.3, L2 bindings still point to it) | Edits belong to the units and the register, not to the master plan (digest binding stays verifiable) |
| G14 | Old DAG numbers (annex: 274 nodes/702 edges, then 402/988) | session artifacts, scripts untracked | Re-derived here from the sources: 316/845 before, 319/888 after; script and result are committed (section 5) | The annex numbers are not reused |
| G15 | Proposal 6.4 manifest ownership | open | The manifest is intact (G-valid row above); what is stale is its Cursor-path cross-reference | Re-pinned via G5 |

### 1.3 Findings introduced by the rebase (decisions needed, not assumed)

| ID | Finding | Owner |
|---|---|---|
| F-1 | SFX-U28 maps `P4-A01, P4-A02, P4-B01, P4-B02, P10-08`. A P4-B split cannot be applied below unit level. Either all of SFX-U28 takes the additive gate, or the SFX owner splits it | SFX owner |
| F-2 | 11 units carry `GATE-SEF-CONSUME` as well. The additive gate applies to them as a third external gate; the SEF scoped-consumption rule is a separate edge | SFX + SEF owners |
| F-3 | The SEF master plan names `C-SEF-01` where the cross-program record names `C-SEF-01..03`. The tension is not resolved by this package | SEF owner |
| F-4 | Whether `SEF-X` belongs to the "all mandatory rows above" set of `SCENARIO-GATE` is not explicit in the row text (the row lists DIST-SCALE-X, EVOL-X, ARCH-FREEZE, SCENARIO-READINESS-X, DUP-X, ROADMAP-REPLAY-X, ENT-AUDIT-X). The DAG check keeps it as a predecessor (conservative) | Roadmap owner |
| F-5 | Placement of the new `INTELLIGENCE-X` row: a row positioned above `SCENARIO-GATE` would be swept into SCENARIO-GATE's "all mandatory rows above" quantifier and the roadmap's `ARCH-FREEZE` "all mandatory stages" quantifier. The overlay therefore names explicit exclusions and proposes the row after `SCENARIO-GATE` | Roadmap owner |

## 2. Foundation binding (section 4.1)

Proposed `SCOPED_FOUNDATION_ACCEPTANCE` (R5). Definition-level only (S1). No criterion is declared satisfied: `Pending evidence status` is the S2 state. A row's verdict is the proposed classification, not a result.

Common fields for every row: `Authority` = the owner named in the row; `Non-grants` = status is not satisfaction, no inferred acceptance, no use of this table as `FOUNDATION-ACCEPTED`.

### 2.1 RM499 mandatory criteria (46 rows, ARCH-FREEZE owner)

All 46 rows are preserved with their AF mandatory predicates. Path B live-scoped `OPEN` allowances on applicable rows are preserved. The map status column is the recorded planning status (41 `OPEN`, 5 `EVIDENCED`), not certification.

| ID | Owner (competent for ratification) | Source (blob) | Proposed S1 verdict | Evidence locator | Pending evidence status |
|---|---|---|---|---|---|
| RM499-P1 | ARCH-FREEZE owner | `RM499_ENTRY_MAP.md` @ `cfff60abd317` | MANDATORY_AF_PREDICATE_PRESERVED | map row `RM499-P1` (map status `OPEN`) | EVIDENCE_PENDING (S2) |
| RM499-P2 | ARCH-FREEZE owner | `RM499_ENTRY_MAP.md` @ `cfff60abd317` | MANDATORY_AF_PREDICATE_PRESERVED | map row `RM499-P2` (map status `OPEN`) | EVIDENCE_PENDING (S2) |
| RM499-M01 | ARCH-FREEZE owner | `RM499_ENTRY_MAP.md` @ `cfff60abd317` | MANDATORY_AF_PREDICATE_PRESERVED | map row `RM499-M01` (map status `OPEN`) | EVIDENCE_PENDING (S2) |
| RM499-M02 | ARCH-FREEZE owner | `RM499_ENTRY_MAP.md` @ `cfff60abd317` | MANDATORY_AF_PREDICATE_PRESERVED | map row `RM499-M02` (map status `OPEN`) | EVIDENCE_PENDING (S2) |
| RM499-M03 | ARCH-FREEZE owner | `RM499_ENTRY_MAP.md` @ `cfff60abd317` | MANDATORY_AF_PREDICATE_PRESERVED | map row `RM499-M03` (map status `OPEN`) | EVIDENCE_PENDING (S2) |
| RM499-M04 | ARCH-FREEZE owner | `RM499_ENTRY_MAP.md` @ `cfff60abd317` | MANDATORY_AF_PREDICATE_PRESERVED | map row `RM499-M04` (map status `OPEN`) | EVIDENCE_PENDING (S2) |
| RM499-M05 | ARCH-FREEZE owner | `RM499_ENTRY_MAP.md` @ `cfff60abd317` | MANDATORY_AF_PREDICATE_PRESERVED | map row `RM499-M05` (map status `OPEN`) | EVIDENCE_PENDING (S2) |
| RM499-M06 | ARCH-FREEZE owner | `RM499_ENTRY_MAP.md` @ `cfff60abd317` | MANDATORY_AF_PREDICATE_PRESERVED | map row `RM499-M06` (map status `OPEN`) | EVIDENCE_PENDING (S2) |
| RM499-M07 | ARCH-FREEZE owner | `RM499_ENTRY_MAP.md` @ `cfff60abd317` | MANDATORY_AF_PREDICATE_PRESERVED | map row `RM499-M07` (map status `OPEN`) | EVIDENCE_PENDING (S2) |
| RM499-M08 | ARCH-FREEZE owner | `RM499_ENTRY_MAP.md` @ `cfff60abd317` | MANDATORY_AF_PREDICATE_PRESERVED | map row `RM499-M08` (map status `OPEN`) | EVIDENCE_PENDING (S2) |
| RM499-M09 | ARCH-FREEZE owner | `RM499_ENTRY_MAP.md` @ `cfff60abd317` | MANDATORY_AF_PREDICATE_PRESERVED | map row `RM499-M09` (map status `OPEN`) | EVIDENCE_PENDING (S2) |
| RM499-M10.1 | ARCH-FREEZE owner | `RM499_ENTRY_MAP.md` @ `cfff60abd317` | MANDATORY_AF_PREDICATE_PRESERVED | map row `RM499-M10.1` (map status `OPEN`) | EVIDENCE_PENDING (S2) |
| RM499-M10.2 | ARCH-FREEZE owner | `RM499_ENTRY_MAP.md` @ `cfff60abd317` | MANDATORY_AF_PREDICATE_PRESERVED | map row `RM499-M10.2` (map status `OPEN`) | EVIDENCE_PENDING (S2) |
| RM499-M10.3 | ARCH-FREEZE owner | `RM499_ENTRY_MAP.md` @ `cfff60abd317` | MANDATORY_AF_PREDICATE_PRESERVED | map row `RM499-M10.3` (map status `OPEN`) | EVIDENCE_PENDING (S2) |
| RM499-M10.4 | ARCH-FREEZE owner | `RM499_ENTRY_MAP.md` @ `cfff60abd317` | MANDATORY_AF_PREDICATE_PRESERVED | map row `RM499-M10.4` (map status `OPEN`) | EVIDENCE_PENDING (S2) |
| RM499-M10.5 | ARCH-FREEZE owner | `RM499_ENTRY_MAP.md` @ `cfff60abd317` | MANDATORY_AF_PREDICATE_PRESERVED | map row `RM499-M10.5` (map status `OPEN`) | EVIDENCE_PENDING (S2) |
| RM499-M10.6 | ARCH-FREEZE owner | `RM499_ENTRY_MAP.md` @ `cfff60abd317` | MANDATORY_AF_PREDICATE_PRESERVED | map row `RM499-M10.6` (map status `OPEN`) | EVIDENCE_PENDING (S2) |
| RM499-M10.7 | ARCH-FREEZE owner | `RM499_ENTRY_MAP.md` @ `cfff60abd317` | MANDATORY_AF_PREDICATE_PRESERVED | map row `RM499-M10.7` (map status `OPEN`) | EVIDENCE_PENDING (S2) |
| RM499-M10.A | ARCH-FREEZE owner | `RM499_ENTRY_MAP.md` @ `cfff60abd317` | MANDATORY_AF_PREDICATE_PRESERVED | map row `RM499-M10.A` (map status `OPEN`) | EVIDENCE_PENDING (S2) |
| RM499-M11 | ARCH-FREEZE owner | `RM499_ENTRY_MAP.md` @ `cfff60abd317` | MANDATORY_AF_PREDICATE_PRESERVED | map row `RM499-M11` (map status `OPEN`) | EVIDENCE_PENDING (S2) |
| RM499-M12 | ARCH-FREEZE owner | `RM499_ENTRY_MAP.md` @ `cfff60abd317` | MANDATORY_AF_PREDICATE_PRESERVED | map row `RM499-M12` (map status `OPEN`) | EVIDENCE_PENDING (S2) |
| RM499-M13 | ARCH-FREEZE owner | `RM499_ENTRY_MAP.md` @ `cfff60abd317` | MANDATORY_AF_PREDICATE_PRESERVED | map row `RM499-M13` (map status `OPEN`) | EVIDENCE_PENDING (S2) |
| RM499-M14 | ARCH-FREEZE owner | `RM499_ENTRY_MAP.md` @ `cfff60abd317` | MANDATORY_AF_PREDICATE_PRESERVED | map row `RM499-M14` (map status `OPEN`) | EVIDENCE_PENDING (S2) |
| RM499-M15 | ARCH-FREEZE owner | `RM499_ENTRY_MAP.md` @ `cfff60abd317` | MANDATORY_AF_PREDICATE_PRESERVED | map row `RM499-M15` (map status `OPEN`) | EVIDENCE_PENDING (S2) |
| RM499-M16 | ARCH-FREEZE owner | `RM499_ENTRY_MAP.md` @ `cfff60abd317` | MANDATORY_AF_PREDICATE_PRESERVED | map row `RM499-M16` (map status `EVIDENCED`) | EVIDENCE_PENDING (S2) |
| RM499-M17 | ARCH-FREEZE owner | `RM499_ENTRY_MAP.md` @ `cfff60abd317` | MANDATORY_AF_PREDICATE_PRESERVED | map row `RM499-M17` (map status `OPEN`) | EVIDENCE_PENDING (S2) |
| RM499-M18 | ARCH-FREEZE owner | `RM499_ENTRY_MAP.md` @ `cfff60abd317` | MANDATORY_AF_PREDICATE_PRESERVED | map row `RM499-M18` (map status `OPEN`) | EVIDENCE_PENDING (S2) |
| RM499-M19 | ARCH-FREEZE owner | `RM499_ENTRY_MAP.md` @ `cfff60abd317` | MANDATORY_AF_PREDICATE_PRESERVED | map row `RM499-M19` (map status `EVIDENCED`) | EVIDENCE_PENDING (S2) |
| RM499-M20 | ARCH-FREEZE owner | `RM499_ENTRY_MAP.md` @ `cfff60abd317` | MANDATORY_AF_PREDICATE_PRESERVED | map row `RM499-M20` (map status `OPEN`) | EVIDENCE_PENDING (S2) |
| RM499-M21 | ARCH-FREEZE owner | `RM499_ENTRY_MAP.md` @ `cfff60abd317` | MANDATORY_AF_PREDICATE_PRESERVED | map row `RM499-M21` (map status `OPEN`) | EVIDENCE_PENDING (S2) |
| RM499-M22 | ARCH-FREEZE owner | `RM499_ENTRY_MAP.md` @ `cfff60abd317` | MANDATORY_AF_PREDICATE_PRESERVED | map row `RM499-M22` (map status `EVIDENCED`) | EVIDENCE_PENDING (S2) |
| RM499-M23 | ARCH-FREEZE owner | `RM499_ENTRY_MAP.md` @ `cfff60abd317` | MANDATORY_AF_PREDICATE_PRESERVED | map row `RM499-M23` (map status `EVIDENCED`) | EVIDENCE_PENDING (S2) |
| RM499-M24 | ARCH-FREEZE owner | `RM499_ENTRY_MAP.md` @ `cfff60abd317` | MANDATORY_AF_PREDICATE_PRESERVED | map row `RM499-M24` (map status `EVIDENCED`) | EVIDENCE_PENDING (S2) |
| RM499-M25a | ARCH-FREEZE owner | `RM499_ENTRY_MAP.md` @ `cfff60abd317` | MANDATORY_AF_PREDICATE_PRESERVED | map row `RM499-M25a` (map status `OPEN`) | EVIDENCE_PENDING (S2) |
| RM499-M25b | ARCH-FREEZE owner | `RM499_ENTRY_MAP.md` @ `cfff60abd317` | MANDATORY_AF_PREDICATE_PRESERVED | map row `RM499-M25b` (map status `OPEN`) | EVIDENCE_PENDING (S2) |
| RM499-M25c | ARCH-FREEZE owner | `RM499_ENTRY_MAP.md` @ `cfff60abd317` | MANDATORY_AF_PREDICATE_PRESERVED | map row `RM499-M25c` (map status `OPEN`) | EVIDENCE_PENDING (S2) |
| RM499-M25d | ARCH-FREEZE owner | `RM499_ENTRY_MAP.md` @ `cfff60abd317` | MANDATORY_AF_PREDICATE_PRESERVED | map row `RM499-M25d` (map status `OPEN`) | EVIDENCE_PENDING (S2) |
| RM499-M25e | ARCH-FREEZE owner | `RM499_ENTRY_MAP.md` @ `cfff60abd317` | MANDATORY_AF_PREDICATE_PRESERVED | map row `RM499-M25e` (map status `OPEN`) | EVIDENCE_PENDING (S2) |
| RM499-M25f | ARCH-FREEZE owner | `RM499_ENTRY_MAP.md` @ `cfff60abd317` | MANDATORY_AF_PREDICATE_PRESERVED | map row `RM499-M25f` (map status `OPEN`) | EVIDENCE_PENDING (S2) |
| RM499-M26 | ARCH-FREEZE owner | `RM499_ENTRY_MAP.md` @ `cfff60abd317` | MANDATORY_AF_PREDICATE_PRESERVED | map row `RM499-M26` (map status `OPEN`) | EVIDENCE_PENDING (S2) |
| RM499-M27 | ARCH-FREEZE owner | `RM499_ENTRY_MAP.md` @ `cfff60abd317` | MANDATORY_AF_PREDICATE_PRESERVED | map row `RM499-M27` (map status `OPEN`) | EVIDENCE_PENDING (S2) |
| RM499-M28 | ARCH-FREEZE owner | `RM499_ENTRY_MAP.md` @ `cfff60abd317` | MANDATORY_AF_PREDICATE_PRESERVED | map row `RM499-M28` (map status `OPEN`) | EVIDENCE_PENDING (S2) |
| RM499-M29 | ARCH-FREEZE owner | `RM499_ENTRY_MAP.md` @ `cfff60abd317` | MANDATORY_AF_PREDICATE_PRESERVED | map row `RM499-M29` (map status `OPEN`) | EVIDENCE_PENDING (S2) |
| RM499-M30 | ARCH-FREEZE owner | `RM499_ENTRY_MAP.md` @ `cfff60abd317` | MANDATORY_AF_PREDICATE_PRESERVED | map row `RM499-M30` (map status `OPEN`) | EVIDENCE_PENDING (S2) |
| RM499-M31 | ARCH-FREEZE owner | `RM499_ENTRY_MAP.md` @ `cfff60abd317` | MANDATORY_AF_PREDICATE_PRESERVED | map row `RM499-M31` (map status `OPEN`) | EVIDENCE_PENDING (S2) |
| RM499-PB1 | ARCH-FREEZE owner | `RM499_ENTRY_MAP.md` @ `cfff60abd317` | MANDATORY_AF_PREDICATE_PRESERVED | map row `RM499-PB1` (map status `OPEN`) | EVIDENCE_PENDING (S2) |

### 2.2 EQO closure criteria C01-C25 (X-24)

The class column is the R6 classification, re-read from proposal 6.3 and re-sourced to the committed criteria file (blob `e60b65b1dd54`, rule: all 25 mandatory, partial evidence never meets one). Class totals: REQUIRED 10 (C08, C10, C11, C12, C13, C15, C16, C17, C19, C22), SCOPED 12 (C01, C02, C03, C04, C05, C07, C09, C14, C18, C20, C21, C23), INHERITED 2 (C06, C24), NO_ADDITIONAL_GATE 1 (C25). 10 + 12 + 2 + 1 = 25, no row unclassified.

| ID | Class (R6) | Owner | Source (blob) | Proposed S1 verdict | Definition (Met when, abridged) | Evidence locator | Pending evidence status |
|---|---|---|---|---|---|---|---|
| C01 | SCOPED | EQO / ARCH-FREEZE owner | `ENTERPRISE_CAMPAIGN_CLOSURE_CRITERIA.md` @ `e60b65b1dd54` | FINITE_SCOPED_OBLIGATION_SET | Every Campaign A finding ID (240: 239 open, 1 merged) has a disposition against current code. An open historic | `EQO_MASTER_CLOSURE_MATRIX.md` @ `aa51b849dfca`; EC03 `C01_C25_ACCOUNTING.json` @ `30b221f68d6c` | EVIDENCE_PENDING (S2) |
| C02 | SCOPED | EQO / ARCH-FREEZE owner | `ENTERPRISE_CAMPAIGN_CLOSURE_CRITERIA.md` @ `e60b65b1dd54` | FINITE_SCOPED_OBLIGATION_SET | Each of the 51 Campaign B finding IDs has a disposition. | `EQO_MASTER_CLOSURE_MATRIX.md` @ `aa51b849dfca`; EC03 `C01_C25_ACCOUNTING.json` @ `30b221f68d6c` | EVIDENCE_PENDING (S2) |
| C03 | SCOPED | EQO / ARCH-FREEZE owner | `ENTERPRISE_CAMPAIGN_CLOSURE_CRITERIA.md` @ `e60b65b1dd54` | FINITE_SCOPED_OBLIGATION_SET | All twelve Campaign B work areas are executed, not only registered. | `EQO_MASTER_CLOSURE_MATRIX.md` @ `aa51b849dfca`; EC03 `C01_C25_ACCOUNTING.json` @ `30b221f68d6c` | EVIDENCE_PENDING (S2) |
| C04 | SCOPED | EQO / ARCH-FREEZE owner | `ENTERPRISE_CAMPAIGN_CLOSURE_CRITERIA.md` @ `e60b65b1dd54` | FINITE_SCOPED_OBLIGATION_SET | Both Campaign C finding IDs are disposed and the required replay is executed. | `EQO_MASTER_CLOSURE_MATRIX.md` @ `aa51b849dfca`; EC03 `C01_C25_ACCOUNTING.json` @ `30b221f68d6c` | EVIDENCE_PENDING (S2) |
| C05 | SCOPED | EQO / ARCH-FREEZE owner | `ENTERPRISE_CAMPAIGN_CLOSURE_CRITERIA.md` @ `e60b65b1dd54` | FINITE_SCOPED_OBLIGATION_SET | All 1073 evidence-debt rows (1069 + 4) have a disposition; triage gate rules below. | `EQO_MASTER_CLOSURE_MATRIX.md` @ `aa51b849dfca`; EC03 `C01_C25_ACCOUNTING.json` @ `30b221f68d6c` | EVIDENCE_PENDING (S2) |
| C06 | INHERITED | EQO / ARCH-FREEZE owner | `ENTERPRISE_CAMPAIGN_CLOSURE_CRITERIA.md` @ `e60b65b1dd54` | INHERITED_FROM_AF_MANDATORY_SCOPE | Every mandatory FRZ criterion has evidence on the current product and no architecture criterion required by N4 | `EQO_MASTER_CLOSURE_MATRIX.md` @ `aa51b849dfca`; EC03 `C01_C25_ACCOUNTING.json` @ `30b221f68d6c` | EVIDENCE_PENDING (S2) |
| C07 | SCOPED | EQO / ARCH-FREEZE owner | `ENTERPRISE_CAMPAIGN_CLOSURE_CRITERIA.md` @ `e60b65b1dd54` | FINITE_SCOPED_OBLIGATION_SET | No unresolved BLOCKER-severity finding remains. A merge without a gate run does not remove a blocker. | `EQO_MASTER_CLOSURE_MATRIX.md` @ `aa51b849dfca`; EC03 `C01_C25_ACCOUNTING.json` @ `30b221f68d6c` | EVIDENCE_PENDING (S2) |
| C08 | REQUIRED | EQO / ARCH-FREEZE owner | `ENTERPRISE_CAMPAIGN_CLOSURE_CRITERIA.md` @ `e60b65b1dd54` | MANDATORY_FOUNDATION_PREDICATE | Absence of a critical-invariant violation is verified on the qualified revision. Evidence from an unpublished  | `EQO_MASTER_CLOSURE_MATRIX.md` @ `aa51b849dfca`; EC03 `C01_C25_ACCOUNTING.json` @ `30b221f68d6c` | EVIDENCE_PENDING (S2) |
| C09 | SCOPED | EQO / ARCH-FREEZE owner | `ENTERPRISE_CAMPAIGN_CLOSURE_CRITERIA.md` @ `e60b65b1dd54` | FINITE_SCOPED_OBLIGATION_SET | All required requalifications are done. | `EQO_MASTER_CLOSURE_MATRIX.md` @ `aa51b849dfca`; EC03 `C01_C25_ACCOUNTING.json` @ `30b221f68d6c` | EVIDENCE_PENDING (S2) |
| C10 | REQUIRED | EQO / ARCH-FREEZE owner | `ENTERPRISE_CAMPAIGN_CLOSURE_CRITERIA.md` @ `e60b65b1dd54` | MANDATORY_FOUNDATION_PREDICATE | Every product change between the audit baseline and the qualified revision has a change-impact classification. | `EQO_MASTER_CLOSURE_MATRIX.md` @ `aa51b849dfca`; EC03 `C01_C25_ACCOUNTING.json` @ `30b221f68d6c` | EVIDENCE_PENDING (S2) |
| C11 | REQUIRED | EQO / ARCH-FREEZE owner | `ENTERPRISE_CAMPAIGN_CLOSURE_CRITERIA.md` @ `e60b65b1dd54` | MANDATORY_FOUNDATION_PREDICATE | Evidence is bound to the revision it claims to qualify. | `EQO_MASTER_CLOSURE_MATRIX.md` @ `aa51b849dfca`; EC03 `C01_C25_ACCOUNTING.json` @ `30b221f68d6c` | EVIDENCE_PENDING (S2) |
| C12 | REQUIRED | EQO / ARCH-FREEZE owner | `ENTERPRISE_CAMPAIGN_CLOSURE_CRITERIA.md` @ `e60b65b1dd54` | MANDATORY_FOUNDATION_PREDICATE | No scope exclusion lacks authority, including later Campaign B, C and D scope. | `EQO_MASTER_CLOSURE_MATRIX.md` @ `aa51b849dfca`; EC03 `C01_C25_ACCOUNTING.json` @ `30b221f68d6c` | EVIDENCE_PENDING (S2) |
| C13 | REQUIRED | EQO / ARCH-FREEZE owner | `ENTERPRISE_CAMPAIGN_CLOSURE_CRITERIA.md` @ `e60b65b1dd54` | MANDATORY_FOUNDATION_PREDICATE | No implicit deviation exists; verified. | `EQO_MASTER_CLOSURE_MATRIX.md` @ `aa51b849dfca`; EC03 `C01_C25_ACCOUNTING.json` @ `30b221f68d6c` | EVIDENCE_PENDING (S2) |
| C14 | SCOPED | EQO / ARCH-FREEZE owner | `ENTERPRISE_CAMPAIGN_CLOSURE_CRITERIA.md` @ `e60b65b1dd54` | FINITE_SCOPED_OBLIGATION_SET | No unexplained failing test. A known-red entry is not a waiver. | `EQO_MASTER_CLOSURE_MATRIX.md` @ `aa51b849dfca`; EC03 `C01_C25_ACCOUNTING.json` @ `30b221f68d6c` | EVIDENCE_PENDING (S2) |
| C15 | REQUIRED | EQO / ARCH-FREEZE owner | `ENTERPRISE_CAMPAIGN_CLOSURE_CRITERIA.md` @ `e60b65b1dd54` | MANDATORY_FOUNDATION_PREDICATE | No unauthorized fallback in PRODUCT or STRICT modes; verified on the qualified revision. | `EQO_MASTER_CLOSURE_MATRIX.md` @ `aa51b849dfca`; EC03 `C01_C25_ACCOUNTING.json` @ `30b221f68d6c` | EVIDENCE_PENDING (S2) |
| C16 | REQUIRED | EQO / ARCH-FREEZE owner | `ENTERPRISE_CAMPAIGN_CLOSURE_CRITERIA.md` @ `e60b65b1dd54` | MANDATORY_FOUNDATION_PREDICATE | No execution authority outside the platform's own; verified. | `EQO_MASTER_CLOSURE_MATRIX.md` @ `aa51b849dfca`; EC03 `C01_C25_ACCOUNTING.json` @ `30b221f68d6c` | EVIDENCE_PENDING (S2) |
| C17 | REQUIRED | EQO / ARCH-FREEZE owner | `ENTERPRISE_CAMPAIGN_CLOSURE_CRITERIA.md` @ `e60b65b1dd54` | MANDATORY_FOUNDATION_PREDICATE | Tenant isolation is verified on the qualified revision. | `EQO_MASTER_CLOSURE_MATRIX.md` @ `aa51b849dfca`; EC03 `C01_C25_ACCOUNTING.json` @ `30b221f68d6c` | EVIDENCE_PENDING (S2) |
| C18 | SCOPED | EQO / ARCH-FREEZE owner | `ENTERPRISE_CAMPAIGN_CLOSURE_CRITERIA.md` @ `e60b65b1dd54` | FINITE_SCOPED_OBLIGATION_SET | Every residual has an owner; none is missing, unmapped, unresolved-shared or of unknown impact. | `EQO_MASTER_CLOSURE_MATRIX.md` @ `aa51b849dfca`; EC03 `C01_C25_ACCOUNTING.json` @ `30b221f68d6c` | EVIDENCE_PENDING (S2) |
| C19 | REQUIRED | EQO / ARCH-FREEZE owner | `ENTERPRISE_CAMPAIGN_CLOSURE_CRITERIA.md` @ `e60b65b1dd54` | MANDATORY_FOUNDATION_PREDICATE | Independent audit under IIAC in force covers the delivered code, not only the Campaign A dossier. | `EQO_MASTER_CLOSURE_MATRIX.md` @ `aa51b849dfca`; EC03 `C01_C25_ACCOUNTING.json` @ `30b221f68d6c` | EVIDENCE_PENDING (S2) |
| C20 | SCOPED | EQO / ARCH-FREEZE owner | `ENTERPRISE_CAMPAIGN_CLOSURE_CRITERIA.md` @ `e60b65b1dd54` | FINITE_SCOPED_OBLIGATION_SET | Reproducible evidence dossiers exist for Campaigns A, B, C and D. | `EQO_MASTER_CLOSURE_MATRIX.md` @ `aa51b849dfca`; EC03 `C01_C25_ACCOUNTING.json` @ `30b221f68d6c` | EVIDENCE_PENDING (S2) |
| C21 | SCOPED | EQO / ARCH-FREEZE owner | `ENTERPRISE_CAMPAIGN_CLOSURE_CRITERIA.md` @ `e60b65b1dd54` | FINITE_SCOPED_OBLIGATION_SET | All qualified code and evidence is published on the integration branch. | `EQO_MASTER_CLOSURE_MATRIX.md` @ `aa51b849dfca`; EC03 `C01_C25_ACCOUNTING.json` @ `30b221f68d6c` | EVIDENCE_PENDING (S2) |
| C22 | REQUIRED | EQO / ARCH-FREEZE owner | `ENTERPRISE_CAMPAIGN_CLOSURE_CRITERIA.md` @ `e60b65b1dd54` | MANDATORY_FOUNDATION_PREDICATE | Consistency with the canonical architecture documents is verified after the product changes. | `EQO_MASTER_CLOSURE_MATRIX.md` @ `aa51b849dfca`; EC03 `C01_C25_ACCOUNTING.json` @ `30b221f68d6c` | EVIDENCE_PENDING (S2) |
| C23 | SCOPED | EQO / ARCH-FREEZE owner | `ENTERPRISE_CAMPAIGN_CLOSURE_CRITERIA.md` @ `e60b65b1dd54` | FINITE_SCOPED_OBLIGATION_SET | Each functionality has one implementation owner across both roadmaps; verified. | `EQO_MASTER_CLOSURE_MATRIX.md` @ `aa51b849dfca`; EC03 `C01_C25_ACCOUNTING.json` @ `30b221f68d6c` | EVIDENCE_PENDING (S2) |
| C24 | INHERITED | EQO / ARCH-FREEZE owner | `ENTERPRISE_CAMPAIGN_CLOSURE_CRITERIA.md` @ `e60b65b1dd54` | INHERITED_FROM_AF_MANDATORY_SCOPE | No finding has unknown freeze impact; open BLOCKS impacts are not deferred past freeze. | `EQO_MASTER_CLOSURE_MATRIX.md` @ `aa51b849dfca`; EC03 `C01_C25_ACCOUNTING.json` @ `30b221f68d6c` | EVIDENCE_PENDING (S2) |
| C25 | NO_ADDITIONAL_GATE | EQO / ARCH-FREEZE owner | `ENTERPRISE_CAMPAIGN_CLOSURE_CRITERIA.md` @ `e60b65b1dd54` | NO_ADDITIONAL_FOUNDATION_GATE | The EQO closure record exists. | `EQO_MASTER_CLOSURE_MATRIX.md` @ `aa51b849dfca`; EC03 `C01_C25_ACCOUNTING.json` @ `30b221f68d6c` | EVIDENCE_PENDING (S2) |

### 2.3 Finite SCOPED manifest and residuals

| Item | Value |
|---|---|
| SCOPED inventory | Proposal 6.4 JSON block, sha256 `120267ce9d82eec9ce4eae0eac1439925a12c90d9101f83a3d28dbfbc31647af`: 12 SCOPED criteria, 346 included unique obligations, 1197 conservative pending, membership 1782, duplicates 239. All 11 `source_bindings` blobs still match at the base. No obligation is added, removed or re-counted here |
| FA-G-01..04 | Authority required from the AF / EQO owners (section 7, D-1, D-3); evidence `EVIDENCE_PENDING` |
| FA-G-05 | `AUTHORITY_UNAVAILABLE`: EVOL-X A8 baseline join (`T-IGX-079-E`, `EVOL_X_ACCEPTED_BASELINE_UNAVAILABLE`). Outside S1 scope; stays an II-W0-05 residual. Not resolved here |
| FA-G-06 | `AUTHORITY_ALREADY_RECORDED` (`OD-II-W0-B-R2-QUALIFICATION-01`): conditional II-W0-05 integration only; it grants nothing for W0-06 |

## 3. Amendment and reconciliation matrix (section 4.2)

Proposal IDs `AM-nn` are the amendments; their exact diffs are in [`II-W0-06_PROPOSED_AMENDMENTS.md`](II-W0-06_PROPOSED_AMENDMENTS.md). No amendment is applied. "Predecessor set" means the set of conditions that must hold before the row starts or closes, as written in the source at the base.

### 3.1 Global roadmap (`PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md`, blob `450c54a22b19`)

| Row | Predecessor set before | Predecessor set after (proposed) | AM |
|---|---|---|---|
| `INTELLIGENCE-X` | none: no row exists | `ARCH-FREEZE` = CLOSED and the approved Foundation binding satisfied (`FOUNDATION-ACCEPTED`, itself `II-W0-06` plus S2 evidence); not a member of any other row's predecessor set | AM-01 |
| `ARCH-FREEZE` | all mandatory stages above it (set Q, 161 rows at this blob) CLOSED except `PROD-Q` live slice; checklist architecture-scoped criteria PASS or N/A with evidence | same set; text states that `INTELLIGENCE-X` is not a mandatory stage for this quantifier | AM-03 |
| `SCENARIO-READINESS-X` | `ARCH-FREEZE` = CLOSED (not blocked on `SEF-X`) | unchanged | none |
| `SEF-X` | `ARCH-FREEZE` = CLOSED only | `ARCH-FREEZE` = CLOSED only for independent engineering (unchanged); consumption of shared Intelligence capabilities also needs `GATE-INTELLIGENCE-CONSUME` | AM-06 |
| `SCENARIO-FACTORY-X` | `ARCH-FREEZE` = CLOSED and `GATE-SFX-ENTRY` for SFX-P5+; `GATE-SEF-CONSUME` for the agentic mode; SFX closure also needs `GATE-SEF-FULL` + SEF scoped B6 | the same plus `GATE-INTELLIGENCE-CONSUME` for the 37 units that carry `GATE-SFX-ENTRY` | AM-05 |
| `SCENARIO-GATE` | all mandatory rows above (`SCENARIO-FACTORY-X` excepted); `SCENARIO-READINESS-X` required, not the only predecessor | unchanged set; `INTELLIGENCE-X` added to the exceptions; wording "required, not only" for READINESS | AM-04 |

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

### 3.3 ARCH-FREEZE program (`ARCH_FREEZE_ROADMAP.md` `0e394fdae962`, MEP-AF2 `c6c7034c988b`, ledger `955f8b40e4a4`, RM499 map `cfff60abd317`)

| Source | Predecessor set before | After | AM |
|---|---|---|---|
| N1-N13, RM499 46 rows, FRZ requirements | AF closure conditions as written | unchanged. No file of the AF program is edited; AF owner ratifies that `INTELLIGENCE-X` is outside N1-N13 and the 46 rows (D-1) | none (record only) |
| Foundation binding | not defined | section 2: 46 rows preserved as mandatory AF predicates, S1 verdict only | AM-13 (owner record) |

### 3.4 Enterprise Campaign / EQO (`ENTERPRISE_CAMPAIGN_ROADMAP.md` `c2bc62980315`, criteria `e60b65b1dd54`, matrix `aa51b849dfca`)

| Item | Before | After | AM |
|---|---|---|---|
| EC closure predecessor set | EC-26 needs FCS/M3 produced by `ARCH-FREEZE` (so EC closure does not imply AF closure, and Campaign D is not a predecessor of AF closure) | unchanged | none |
| Intelligence dependency | none | `INTELLIGENCE-X` follows `ARCH-FREEZE` and the Foundation binding. The DAG models the stricter superset (full EC closure) and stays acyclic; the scoped binding of section 2.2 is weaker | AM-13 |
| C01-C25 classes (X-24) | classes held only in the old proposal and an uncommitted plan | section 2.2: 25 classes, committed source | AM-13 |

### 3.5 SFX R1/R2 (canonical `SCENARIO_FACTORY_ROADMAP.md` `43de946b31f2`; historical `SFX-MASTER-PLAN.md` `416501851641`, R2 amendments `69e8c86c97af` and `421bb0967d64`)

| Item | Before | After | AM |
|---|---|---|---|
| External gate of units SFX-U01..U37 (37 units) | `GATE-SFX-ENTRY` (26 units), `GATE-SFX-ENTRY` + `GATE-SEF-CONSUME` (11 units) | the same plus `GATE-INTELLIGENCE-CONSUME` in each of the 37 | AM-07, AM-08 |
| SFX-U38 (pre-implementation item) | no external gate | unchanged | none |
| `GATE-SFX-ENTRY` predicates | ARCH-FREEZE CLOSED; ADR-SFX-001..006 Accepted; OD-SFX-05, 09, 14; inventory re-pin; GEN set sealed; PF-3, PF-4 | unchanged; the additive gate is a separate external gate, not a new predicate inside it | AM-07 |
| Historical R1 (`SFX-P5+`, W3) and R2 (`R2-W3+`) IDs | gated by `GATE-SFX-ENTRY` | not modified. Each maps to units through the `Historical` row; the additive gate reaches them through the unit | none |
| Pre-freeze P0-P4 work | allowed (documentation, proposal-only) | unchanged. SFX-U28 maps P4-B01/B02 together with P10-08: decision F-1 | F-1 |
| R1/R2 approval records | approved | not modified | none |
| HO-2 | human submit | unchanged; the R2 overlay does not by itself authorize bounded autonomous multi-submit | none |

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
| Scoped consumption of shared Intelligence capabilities | not defined | requires `GATE-INTELLIGENCE-CONSUME`; the DAG node `GATE-SEF-CONSUME-SCOPED` has predecessors `GATE-SEF-CONSUME` and `GATE-INTELLIGENCE-CONSUME` | AM-11 |
| `C-SEF-01` vs `C-SEF-01..03`, SEF-X membership in the SCENARIO-GATE set | open | open: F-3, F-4 | F-3, F-4 |

### 3.8 II-FIND-11 reconciliation contract (accepted R10; not executed)

Subject: `T-IGX-070-C.md` (blob `5bcbbb85ef42`), digest `5b15f41e` against expected `7c039ad2`. Six-point contract (proposal 7.1; historical G2 publication `f33501780a62ae82a718834b6521adc856ec9bfb`): the file changes only in a separate authorized batch, no backdating, the earlier digest stays recorded, the reconciliation names before and after digests. This package changes nothing in the file and sets no date on it (AM-12, an owner-batch proposal). The SFX Source Register records II-FIND-11 as open and unaffected by the SFX source set.

## 4. Dependency graph before and after

### 4.1 Mechanism

No existing repository checker covers the cross-program graph (`scripts/enterprise_audit` modules address other graphs and were not reused). A small reproducible check is committed: [`II-W0-06_dag_check.py.txt`](II-W0-06_dag_check.py.txt) (sha256 `ec4eb8159181a4ca96f784b7ca1507fd53ea6b1612abd4f29855aa2c45424417`). Stored with a `.txt` suffix so the repository linters do not treat it as product code. Run from the repository root: `python -I docs/project/maintainers/qualification/intelligence_x/w0/II-W0-06_dag_check.py.txt .tmp/proof/IIS-W0-06`. It reads the sources and builds edges instead of typing them:

| Source | Edges extracted |
|---|---|
| Global roadmap section 3 table | the 161 stages above `ARCH-FREEZE` in canonical order (set Q), chain edges, every Q stage to `ARCH-FREEZE`; `ARCH-FREEZE` to `SCENARIO-FACTORY-X`, `SEF-X`, `SCENARIO-READINESS-X`, `SCENARIO-GATE` |
| Master plan | package `Explicit dependencies` (69 packages), each package depends on its wave entry, section 12 procedural nodes (gates, exits, `FOUNDATION-ACCEPTED`, `GATE-II-ENTRY`, `GATE-INTELLIGENCE-CONSUME`) |
| `SCENARIO_FACTORY_ROADMAP.md` | per unit `Product input` and `External gate` rows (38 units) |
| Fixed anchors (small block in the script) | `ARCH-FREEZE` to `GATE-II-ENTRY`, `GATE-SFX-ENTRY`; `SEF-X` to `GATE-SEF-CONSUME`; EC closure after `ARCH-FREEZE`; HO-2 and OD-SEF-R2 nodes |
| Overlay (AFTER only) | `INTELLIGENCE-X` after `ARCH-FREEZE` and EC closure; `FOUNDATION-ACCEPTED` via S2 evidence; `GATE-INTELLIGENCE-CONSUME` to the 37 gated units; scoped SEF consumption node |

The check is Kahn's topological sort (all nodes consumed means acyclic), followed by ancestor queries for the oracles and four negative controls that must each create a cycle.

### 4.2 Result (raw output: `II-W0-06_dag_check_result.json`, sha256 `775c17da52993d68f99cba5456abcee2573ba396103557577468716c02a71ef1`)

| Graph | Nodes | Edges | Acyclic |
|---|---|---|---|
| Before | 316 | 845 | yes (Kahn consumed all nodes) |
| After | 319 | 888 | yes |

Added edges: 43. Of these 37 are `GATE-INTELLIGENCE-CONSUME` to each of SFX-U01..U37 (gated by `GATE-SFX-ENTRY`), and six are: `ARCH-FREEZE` to `INTELLIGENCE-X`; `EC-CLOSURE` to `INTELLIGENCE-X`; `INTELLIGENCE-X` to `FOUNDATION-ACCEPTED-S2`; `FOUNDATION-ACCEPTED-S2` to `FOUNDATION-ACCEPTED`; `GATE-SEF-CONSUME` and `GATE-INTELLIGENCE-CONSUME` to `GATE-SEF-CONSUME-SCOPED`. Removed edges: 0. Raw edge lists (`edges_before.tsv` sha256 `041a81344fc0191255415f8e26594a32e146ce5d7667fb59df5036452a45cd61`, `edges_after.tsv` sha256 `1c93a2ac1475da0d886ed244bf78567d3a776359c65934f3c99093feb01675ec`) are session proof files under `.tmp/proof/IIS-W0-06/` and regenerate from the command above (hashes are of LF-normalized files).

Negative controls (each must produce a cycle, and each did): `SFX-U01 -> GATE-II-ENTRY`; `INTELLIGENCE-X -> ARCH-FREEZE`; `INTELLIGENCE-X` inside set Q; `GATE-II-ENTRY -> II-W0-06`.

Edge note: `FOUNDATION-ACCEPTED-S2` is the II-W0-07 evidence step; `II-W0-06 -> FOUNDATION-ACCEPTED` stays as in the master plan. `II-W0-06` has neither `ARCH-FREEZE` nor `GATE-II-ENTRY` among its ancestors.

## 5. Finite criteria manifest and document digests

### 5.1 Criteria manifest (finite, closed)

The adoption is complete when, and only when, these rows are all recorded. Historical predicates are preserved as written in the sources; none is rewritten.

| ID | Criterion | Evidence | State |
|---|---|---|---|
| M-01 | Foundation binding (46 RM499 rows + 25 C-rows) approved at S1 | section 2; AF and EQO owner records | PROPOSED |
| M-02 | Roadmap registration and quantifier exclusions (AM-01..AM-04) ratified | section 3.1, 3.2 | PROPOSED |
| M-03 | SFX additive gate in unit terms (AM-05, AM-07, AM-08), F-1 and F-2 decided | section 3.5 | PROPOSED |
| M-04 | SEF scoped consumption (AM-06, AM-11), F-3 and F-4 decided | section 3.7 | PROPOSED |
| M-05 | II-FIND-12 wording (AM-09) | section 3.6 | PROPOSED |
| M-06 | II-FIND-11 reconciliation by a separate owner batch (AM-12) | section 3.8 | PROPOSED |
| M-07 | DAG before and after acyclic, controls cyclic | section 4 | CHECKED (this branch) |
| M-08 | Digest table complete and no silent change | section 5.2 | CHECKED (this branch) |

No other criterion is part of the manifest. S2 and S3 are outside it.

### 5.2 Digests of every document the overlays touch (before = base; after = base, because nothing is applied)

`Blob` is `git rev-parse HEAD:<path>` (12 characters); `SHA-256` is the first 16 characters of `sha256sum`. "After (if adopted)" is not computed: it exists only once an owner applies an amendment, and the owner records it then. Until adoption, before equals after.

| Document | Blob | SHA-256 (16) | Touched by |
|---|---|---|---|
| `docs/project/maintainers/plans/PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md` | `450c54a22b19` | `952b190757b7dfb1` | AM-01..AM-06 |
| `docs/project/maintainers/qualification/ARCH_FREEZE_ROADMAP.md` | `0e394fdae962` | `af0237ec9082a5b0` | none (record only) |
| `.../arch_freeze_program/MEP-AF2_v2.1.md` | `c6c7034c988b` | `c7ad43f1fe22e3de` | none |
| `.../arch_freeze_program/ARCH_FREEZE_NODE_LEDGER.md` | `955f8b40e4a4` | `3eaa57aaec70b813` | none |
| `.../arch_freeze_program/RM499_ENTRY_MAP.md` | `cfff60abd317` | `b1c9b733b20c1bf9` | none |
| `docs/project/maintainers/qualification/ENTERPRISE_CAMPAIGN_ROADMAP.md` | `c2bc62980315` | `c55daaef729a9ad6` | none |
| `docs/project/maintainers/qualification/ENTERPRISE_CAMPAIGN_CLOSURE_CRITERIA.md` | `e60b65b1dd54` | `36676b389c024e27` | none (cited as C01-C25 source) |
| `.../eqo_closure/EQO_MASTER_CLOSURE_MATRIX.md` | `aa51b849dfca` | `7daa1e227e9da047` | none |
| `docs/project/maintainers/qualification/SCENARIO_FACTORY_ROADMAP.md` | `43de946b31f2` | `92c9f5b4fd52e17e` | AM-07, AM-08 |
| `governance/tickets/plans/SFX-MASTER-PLAN.md` | `416501851641` | `62f674c2d645a080` | none (superseded as SFX source; not edited) |
| `.../scenario_factory_x/SFX_WAVE6_ENTRY_DECISION_PACKET.md` | `17c47bb46341` | `56b3fae0fd8ece10` | AM-09 |
| `.../scenario_factory_x/SFX_IMPLEMENTATION_HANDOFF.md` | `0a1b52802f61` | `6e5d323780e527e1` | AM-10 (optional) |
| `.../scenario_factory_x/r2/SFX_R2_WBS_DAG_AMENDMENT.md` | `69e8c86c97af` | `03574cebe224efa4` | none (historical) |
| `.../scenario_factory_x/r2/SFX_R2_SEF_CROSS_PROGRAM_AMENDMENT.md` | `421bb0967d64` | `8925f7cc661dc8bd` | none (historical) |
| `governance/tickets/plans/ASF-SEF-MASTER-PLAN.md` | `2bb03394ad2f` | `db3386be2b139e43` | AM-11 |
| `governance/tickets/plans/INTELLIGENCE-X-MASTER-PLAN.md` | `03ed43dc12f3` | `b99118260b31e462` | none (already states the binding) |
| `governance/tickets/T-IGX-070-C.md` | `5bcbbb85ef42` | `b05bde2a08d688f4` | AM-12 (separate batch) |
| `governance/tickets/T-IGX-079-F.md` | `fe5fa60758fd` | `5a5c6de70483caf1` | none (acceptance record, historical) |
| `governance/tickets/plans/PLAN_T-IGX-079-F.md` | `ab8227f3756f` | `c89c189c543164a4` (full digest `c89c189c543164a4...7086f0` confirmed) | none (historical plan, not edited) |
| `.../w0/II-W0-06_DEPENDENCY_ADOPTION_PROPOSAL.md` | `9584309d9331` | `5ea88c9d1ddcb5ea` | none (kept as history) |

No document in this table is changed by this PR. The only changes are the new records and the check script under `docs/project/maintainers/qualification/intelligence_x/w0/`.

## 6. Oracles

### 6.1 Positive

| # | Oracle (spec IIS-W0-06) | Evidence | Result |
|---|---|---|---|
| P-1 | INTELLIGENCE-X follows Foundation | After graph: `INTELLIGENCE-X` has predecessors `ARCH-FREEZE`, `EC-CLOSURE`; `FOUNDATION-ACCEPTED` needs `II-W0-06` and the S2 step; `GATE-II-ENTRY` needs `FOUNDATION-ACCEPTED`. `dag_check_result.json` `oracle.FOUNDATION-ACCEPTED_after_only_via_S2` | PASS (proposal) |
| P-2 | SFX-P5+ requires both entry conditions after adoption | 37 units have both `GATE-SFX-ENTRY` and `GATE-INTELLIGENCE-CONSUME` in the after graph (`sfx_units_with_intelligence_consume_after`); `SFX-U38` has neither | PASS (proposal) |
| P-3 | Independent SEF work preserved | No path from `GATE-INTELLIGENCE-CONSUME` to `SEF-X` or `SEF-ENGINEERING-INDEPENDENT` (`oracle.GATE-INTELLIGENCE-CONSUME_not_ancestor_of_SEF-X`, `..._SEF-ENGINEERING-INDEPENDENT`) | PASS |
| P-4 | Approved finite criteria manifest | section 5.1 (8 rows, closed) | PREPARED; approval is an owner act |
| P-5 | Affected owners reconcile II-FIND-11/12 | AM-09, AM-12 prepared; section 7 | PREPARED; reconciliation is an owner act |
| P-6 | Overlays preserve historical predicates and digests | section 5.2: nothing edited; all predicates quoted unchanged in sections 3.1-3.7 | PASS |
| P-7 | Results: before/after DAG, digests, Foundation binding, reconciliation records, exact predecessor sets | sections 4, 5, 2, 3.8, 3.1-3.7 | PASS (prepared) |

### 6.2 Negative (the item must reject)

| # | Rejected condition | Evidence | Result |
|---|---|---|---|
| N-1 | Dependency cycle | Before and after Kahn pass; 4 controls produce cycles | PASS |
| N-2 | Silent digest change | Section 5.2 lists every touched document; this PR edits none of them; the plan digest `c89c189c...` is re-computed and unchanged | PASS |
| N-3 | Expansion of ARCH-FREEZE | `predecessors_ARCH-FREEZE_unchanged` true; `INTELLIGENCE-X` not an ancestor of `ARCH-FREEZE`; AM-03 adds an exclusion, not a predecessor | PASS |
| N-4 | Expansion of SCENARIO-GATE | `predecessors_SCENARIO-GATE_unchanged` true; neither `INTELLIGENCE-X` nor `GATE-INTELLIGENCE-CONSUME` is an ancestor; `SCENARIO-FACTORY-X` is not a predecessor | PASS |
| N-5 | Bypass of HO-2 | HO-2 and CON-N-01 stay; `GATE-INTELLIGENCE-CONSUME` is not an ancestor of `AUTONOMOUS-MULTI-SUBMIT` (which needs OD-SEF-R2 and SEF acceptance); the SFX R2 overlay does not authorize multi-submit | PASS |
| N-6 | Undefined criteria | Every one of the 46 + 25 rows has ID, owner, source, verdict, locator, pending status (section 2); the SCOPED obligations are enumerated in the pinned manifest | PASS |
| N-7 | Inferred acceptance | All verdicts are proposals; no evidence cell is a pass; R4-R11 are cited as given, with re-ratification requested | PASS |
| N-8 | Missing authority | Each amendment names its ratifier (section 7); nothing is applied | PASS |
| N-9 | Actual GATE-II-ENTRY as a prerequisite of W0-06 | `II-W0-06` has neither `GATE-II-ENTRY` nor `ARCH-FREEZE` among its ancestors; control `GATE-II-ENTRY -> II-W0-06` is cyclic. The Operator's order and the spec both confirm that actual AF/EC satisfaction is not required | PASS |

## 7. Decisions for the Operator and program owners

All roles are presently held by one person; the independence owed under the earlier approvals (R4-R11 were given on pre-rebase texts) is requested again here as re-ratification on the rebased texts. Recommendation for every row: **ratify as proposed** unless noted.

| ID | Decision | Ratifier | Recommendation |
|---|---|---|---|
| D-1 | Foundation binding S1: the 46 RM499 rows stay mandatory AF predicates; `INTELLIGENCE-X` is outside N1-N13 and the 46 rows (AM-13) | ARCH-FREEZE owner | Ratify. Record separately from S2 |
| D-2 | Roadmap registration of `INTELLIGENCE-X` after `SCENARIO-GATE` and the three quantifier exclusions (AM-01..AM-04) | Roadmap / ARCH-FREEZE owner | Ratify; place the row after `SCENARIO-GATE` (F-5) so the "rows above" quantifiers are untouched |
| D-3 | C01-C25 classes and the finite SCOPED manifest (section 2.2, 2.3), including that the manifest bindings were re-verified | EQO / Enterprise Campaign owner | Ratify on the committed criteria file; keep FA-G-05 as an open II-W0-05 residual |
| D-4 | Additive gate in unit terms for the 37 units (AM-07, AM-08) | SFX owner | Ratify |
| D-4a | SFX-U28 (F-1): the whole unit takes the additive gate, or the SFX owner splits it | SFX owner | Whole unit; a split changes the accepted unit structure |
| D-4b | The 11 units with both `GATE-SEF-CONSUME` and the additive gate (F-2): both external gates apply | SFX + SEF owners | Both apply, independent edges |
| D-5 | SEF scoped consumption (AM-06, AM-11); independent SEF engineering has no Intelligence prerequisite | SEF owner | Ratify |
| D-5a | `C-SEF-01` vs `C-SEF-01..03` (F-3) and SEF-X membership in the SCENARIO-GATE set (F-4) | SEF owner (F-3), Roadmap owner (F-4) | Resolve in the same ratification records; this package keeps SEF-X in the set (conservative) |
| D-6 | II-FIND-12 wording "required, not only" with `SFX-W3` annotated historical (AM-09, AM-10) | Roadmap owner + SFX owner | Ratify AM-09; AM-10 optional |
| D-7 | II-FIND-11 reconciliation of `T-IGX-070-C` in its own authorized batch, no backdating (AM-12) | Governance owner + SFX owner | Separate batch, after D-1..D-6 |
| D-8 | Re-ratification of R4-R11 on the rebased texts, and an independent reader for the elevated or reserved parts | Operator | Operator ratifies; any independent reader is the Operator's choice |
| D-9 | Executing the adoption (applying the amendments in the owners' documents) | Operator, then each owner | After D-1..D-8. The adoption does not wait for ARCH-FREEZE closure; actual satisfaction (S2) and `FOUNDATION-ACCEPTED` (II-W0-07) do |

## 8. Protected-path check

`governance/merge_policy/protected_paths.yaml` was matched against every file this PR adds: all four new files sit under `docs/project/maintainers/qualification/intelligence_x/w0/`. None matches an `operator_reserved` or `elevated` entry (the check expands every path or pattern string in the policy and tests exact, directory-prefix and glob matches; zero hits). The files listed in section 5.2 as "Touched by AM-..." were not edited; the delivery specification (operator_reserved) was only read. If an owner later applies an amendment, the guard class of that edit is evaluated then; the specification files, the SFX roadmap and the roadmap are reference documents, and the register stays untouched here.

## 9. Validation

| Check | Result |
|---|---|
| DAG check re-run (command in 4.1) | `ok: true` |
| `git diff --check` | clean |
| `igx_gov prepush` | see the PR description |
| Plan digest | `sha256sum` of the plan file equals `c89c189c543164a4...7086f0` |
| Manifest bindings | 11 of 11 pinned blobs match at the base |
