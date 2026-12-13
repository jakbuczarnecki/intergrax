# II-W0-06 proposed amendments (exact diffs, not applied)

**Status:** `PROPOSED` / `NOT_ADOPTED`. Companion of [`II-W0-06_ADOPTION_PACKAGE.md`](II-W0-06_ADOPTION_PACKAGE.md), which holds the rationale, the DAG evidence and the ratifier of each amendment (section 7 there).
**Base:** `development` @ `6e6a287918967db8ba4bd6a10e793804f544fbcd`. Every anchor below is quoted from the file blob named in the heading; an owner who applies an amendment checks the anchor still matches and records the after-digest.
**Rules for every amendment:** edit only the quoted fragment; change no other predicate; change no historical approval, ledger status or digest binding; the owner (not this record) applies the edit and records ratification. Applying an amendment never closes `ARCH-FREEZE`, `GATE-II-ENTRY` or `FOUNDATION-ACCEPTED`.

Format: `File (blob)`, `Anchor` (exact text now), `Replace with`. Text added by the amendment is in the Replace column only.

## Machine-readable blocks

Each fenced block tagged `amend` is parsed by `II-W0-06_dag_check.py.txt`: it applies the blocks to in-memory copies of the named files (each `ANCHOR` must match exactly once), re-parses the copies and builds the after graph from them. Kinds: `replace` (anchor text becomes the replacement), `insert-after` (the row is inserted after the single line that starts with the anchor), `append-gate` (in every unit block, an `| External gate |` row that contains `WHEN` gets `APPEND` added). Nothing is written to the real files.

## AM-01 Register `INTELLIGENCE-X` in the global roadmap

**File:** `docs/project/maintainers/plans/PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md` (`450c54a22b19`). **Ratifier:** the Operator (section 2.2 of the roadmap requires Operator authorization for a new canonical stage row) and the roadmap owner (D-2).

The row goes **after** `SCENARIO-GATE`, so no "all mandatory rows above" quantifier covers it. Model (master plan sections 6.1 and 12): W0 documentation work does not depend on `ARCH-FREEZE`; `FOUNDATION-ACCEPTED` requires `II-W0-06`, `ARCH-FREEZE` and scoped EC evidence (`EC-EVIDENCE-SCOPED`, the REQUIRED and SCOPED classes of the D-3 binding; full EC closure is owner decision D-3a); `GATE-II-ENTRY` requires `AUTH-W1` and `FOUNDATION-ACCEPTED`; `INTELLIGENCE-X` (W1 and later) requires `GATE-II-ENTRY`.

```amend
AM: AM-01
FILE: docs/project/maintainers/plans/PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md
KIND: insert-after
ANCHOR: | **SCENARIO-GATE** |
ROW: | **INTELLIGENCE-X** | Integrax Intelligence program | **Post-freeze capability program** (owner roadmap: `docs/project/maintainers/qualification/intelligence_x/INTELLIGENCE_X_ROADMAP.md`; master plan `governance/tickets/plans/INTELLIGENCE-X-MASTER-PLAN.md`). **Depends on:** `GATE-II-ENTRY` (W1 and later; W0 documentation work, including II-W0-06, has no ARCH-FREEZE dependency). **Foundation binding** (II-W0-06 overlay): `FOUNDATION-ACCEPTED` requires `II-W0-06`, `ARCH-FREEZE` and `EC-EVIDENCE-SCOPED` (scoped EC evidence per the D-3 binding, not full `EC-CLOSURE`); `EC-EVIDENCE-SCOPED` requires `EQO-C01`, `EQO-C02`, `EQO-C03`, `EQO-C04`, `EQO-C05`, `EQO-C07`, `EQO-C08`, `EQO-C09`, `EQO-C10`, `EQO-C11`, `EQO-C12`, `EQO-C13`, `EQO-C14`, `EQO-C15`, `EQO-C16`, `EQO-C17`, `EQO-C18`, `EQO-C19`, `EQO-C20`, `EQO-C21`, `EQO-C22` and `EQO-C23` (the REQUIRED and SCOPED classes; C06 and C24 are inherited from `ARCH-FREEZE`, C25 is not a gate); `GATE-II-ENTRY` requires `AUTH-W1` and `FOUNDATION-ACCEPTED` (master plan section 12, unchanged). **Not** a predecessor of `ARCH-FREEZE`, `SCENARIO-READINESS-X`, `SEF-X` or `SCENARIO-GATE`, and excluded from the mandatory-stage quantifiers of `ARCH-FREEZE` and `SCENARIO-GATE`. Its gate `GATE-INTELLIGENCE-CONSUME` is an additional entry condition of every SFX unit that carries `GATE-SFX-ENTRY` (AM-05, AM-08) and of scoped SEF consumption (AM-06, AM-11). Intelligence gates: `GATE-II-ENTRY`, `GATE-II-ARCH`, `GATE-II-CORE`, `GATE-II-ADAPTIVE`, `GATE-II-ENTERPRISE`, `GATE-INTELLIGENCE-CONSUME`. | **[ ] PLANNED / NOT_ADOPTED** |
```

Ledger row (section 2.2 / near line 2250):

```amend
AM: AM-01
FILE: docs/project/maintainers/plans/PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md
KIND: insert-after
ANCHOR: | SCENARIO-READINESS-X | — |
ROW: | INTELLIGENCE-X | — | PLANNED / POST-FREEZE (not a mandatory stage for the ARCH-FREEZE or SCENARIO-GATE quantifiers); see the section 3 row |
```

## AM-02 Header quantifier (line 7)

```amend
AM: AM-02
FILE: docs/project/maintainers/plans/PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md
KIND: replace
ANCHOR: post-freeze product tooling, not a predecessor of `SCENARIO-GATE`; §3.0.7b)
REPLACE: post-freeze product tooling, not a predecessor of `SCENARIO-GATE`; §3.0.7b; **`INTELLIGENCE-X`** excepted — post-freeze program, not a predecessor of `ARCH-FREEZE` or `SCENARIO-GATE`)
```

## AM-03 ARCH-FREEZE quantifiers (lines 267 and 582)

Ratifier: ARCH-FREEZE owner and roadmap owner (D-1, D-2). No predecessor of `ARCH-FREEZE` is added, removed or reworded.

```amend
AM: AM-03
FILE: docs/project/maintainers/plans/PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md
KIND: replace
ANCHOR: all mandatory stages **CLOSED** except **`PROD-Q`** when **OPEN/BLOCKED only** for live slice
REPLACE: all mandatory stages **CLOSED** except **`PROD-Q`** when **OPEN/BLOCKED only** for live slice; `INTELLIGENCE-X` is not a mandatory stage for this quantifier
```

```amend
AM: AM-03
FILE: docs/project/maintainers/plans/PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md
KIND: replace
ANCHOR: mandatory roadmap `OPEN` = 0 and `BLOCKED` = 0 **except** **`PROD-Q`** may remain **`OPEN`/`BLOCKED` solely for the live-integration qualification slice** (§2.0.3)
REPLACE: mandatory roadmap `OPEN` = 0 and `BLOCKED` = 0 **except** **`PROD-Q`** may remain **`OPEN`/`BLOCKED` solely for the live-integration qualification slice** (§2.0.3); `INTELLIGENCE-X` is not a mandatory stage for this quantifier
```

## AM-04 SCENARIO-GATE quantifier and II-FIND-12 wording (line 586)

Ratifier: roadmap owner (D-2, D-6). The row keeps every other predicate (quoted verbatim in section 3.2 of the package).

```amend
AM: AM-04
FILE: docs/project/maintainers/plans/PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md
KIND: replace
ANCHOR: Gate CLOSED only when all mandatory rows above (**`SCENARIO-FACTORY-X` excepted** — not a predecessor, §3.0.7b)
REPLACE: Gate CLOSED only when all mandatory rows above (**`SCENARIO-FACTORY-X` excepted** — not a predecessor, §3.0.7b; **`INTELLIGENCE-X`** is not a predecessor, AM-01)
```

```amend
AM: AM-04
FILE: docs/project/maintainers/plans/PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md
KIND: replace
ANCHOR: only **`SCENARIO-READINESS-X` = CLOSED** enables entry to the formal scenario program opened by this gate
REPLACE: **`SCENARIO-READINESS-X` = CLOSED** is required (not the only condition; see the other predecessors listed in this row) to enable entry to the formal scenario program opened by this gate
```

## AM-05 SCENARIO-FACTORY-X dependency (line 583 and section 3.0.7b)

Ratifier: SFX owner and roadmap owner (D-4). Section 3.0.7b `**Position:**` stays as written.

```amend
AM: AM-05
FILE: docs/project/maintainers/plans/PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md
KIND: replace
ANCHOR: **Depends on:** **`ARCH-FREEZE` = CLOSED** for implementation (SFX-P5+);
REPLACE: **Depends on:** **`ARCH-FREEZE` = CLOSED** for implementation (SFX-P5+); every SFX unit that carries `GATE-SFX-ENTRY` additionally requires `GATE-INTELLIGENCE-CONSUME` (additive; the 37 units listed in AM-08);
```

```amend
AM: AM-05
FILE: docs/project/maintainers/plans/PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md
KIND: replace
ANCHOR: **Dependencies:** **`ARCH-FREEZE` = CLOSED** + **GATE-SFX-ENTRY** for SFX-P5+
REPLACE: **Dependencies:** **`ARCH-FREEZE` = CLOSED** + **GATE-SFX-ENTRY** for SFX-P5+, and **`GATE-INTELLIGENCE-CONSUME`** for every unit that carries `GATE-SFX-ENTRY` (additive)
```

## AM-06 SEF-X dependency (line 584)

Ratifier: the SEF owner and the roadmap owner (D-5).

```amend
AM: AM-06
FILE: docs/project/maintainers/plans/PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md
KIND: replace
ANCHOR: **Depends on:** **`ARCH-FREEZE` = CLOSED** only.
REPLACE: **Depends on:** **`ARCH-FREEZE` = CLOSED** only for independent SEF engineering. Scoped consumption of shared Intelligence capabilities additionally requires `GATE-INTELLIGENCE-CONSUME`; independent engineering never does, and scoped consumption does not require `GATE-SEF-CONSUME`.
```

## AM-07 SFX roadmap: gate record (blob `43de946b31f2`)

**File:** `docs/project/maintainers/qualification/SCENARIO_FACTORY_ROADMAP.md`. Ratifier: SFX owner (D-4).

```amend
AM: AM-07
FILE: docs/project/maintainers/qualification/SCENARIO_FACTORY_ROADMAP.md
KIND: replace
ANCHOR: A further accepted but not yet adopted dependency is recorded in section 3.4
REPLACE: A further adopted external gate, GATE-INTELLIGENCE-CONSUME, applies to every unit that carries GATE-SFX-ENTRY (section 3.4)
```

Also in the same file (prose, owner completes the cells in the existing table format):
- Add a section 3.2 gate-table row `GATE-INTELLIGENCE-CONSUME`: external gate of every unit that carries GATE-SFX-ENTRY; opened by the W9 closure order of INTELLIGENCE-X (master plan section 5); not part of GATE-SFX-ENTRY.
- Section 3.4: retitle to `### 3.4 Adopted dependency: GATE-INTELLIGENCE-CONSUME` and replace `Its status is **proposed, owner acceptance recorded, adoption not executed**.` with the adoption record (date, ratifier, link).
- Register SC-10 (line 1136): `CLOSED_ON_ADOPTION` only on the owner's record; today it stays `RETAINED_OPEN`.
- `GATE-SFX-FULL` (evaluated by SFX-U36, never an entry condition) is untouched.

## AM-08 SFX roadmap: the 37 unit rows (same file)

The rule is applied by the script to every unit block whose `| External gate |` row contains `GATE-SFX-ENTRY`; the SFX owner applies it to the real file.

```amend
AM: AM-08
FILE: docs/project/maintainers/qualification/SCENARIO_FACTORY_ROADMAP.md
KIND: append-gate
WHEN: GATE-SFX-ENTRY
APPEND: GATE-INTELLIGENCE-CONSUME
```

**Units changed (37):** SFX-U01..SFX-U37. U13, U19, U22, U23, U25, U29, U30, U31, U32, U35, U36 also carry `GATE-SEF-CONSUME` (combination: both gates are required, F-2). **SFX-U38** (`| External gate | none |`) is unchanged.
**Open decision F-1 (units that mix pre-P5 and later historical items):** SFX-U01 (`P2-02`, `P5-01..04`, `R2-W3-01`), SFX-U28 (`P4-A01`, `P4-A02`, `P4-B01`, `P4-B02`, `P10-08`) and SFX-U32 (`P3-02`, `P12-04`, `R2-W7-04`). The amendment applies the gate to each whole unit; a split is the SFX owner's call (D-4a) and would change the accepted unit structure.
**Historical IDs:** the `Historical` rows are not edited; SFX-P0..P4 documentation work keeps its pre-freeze exceptions.

## AM-09 Wave 6 packet: fast-start wording (II-FIND-12)

**File:** `docs/project/maintainers/qualification/scenario_factory_x/SFX_WAVE6_ENTRY_DECISION_PACKET.md` (`17c47bb46341`), section 4 item 4 (line 72). Ratifier: roadmap owner and SFX owner (D-6).

```amend
AM: AM-09
FILE: docs/project/maintainers/qualification/scenario_factory_x/SFX_WAVE6_ENTRY_DECISION_PACKET.md
KIND: replace
ANCHOR: to immediately start the sole mandatory predecessor of **`SCENARIO-GATE`** in parallel with `SEF-X` W1 and `SFX-W3`.
REPLACE: to immediately start `SCENARIO-READINESS-X`, a required (not the only) predecessor of **`SCENARIO-GATE`**, in parallel with `SEF-X` W1 and the SFX work that `GATE-SFX-ENTRY` and `GATE-INTELLIGENCE-CONSUME` permit (`SFX-W3` is a historical wave label; see the SFX roadmap units).
```

## AM-10 Implementation handoff: historical annotation (optional)

**File:** `docs/project/maintainers/qualification/scenario_factory_x/SFX_IMPLEMENTATION_HANDOFF.md` (`0a1b52802f61`), rows `W3 (P5) ... After ARCH-FREEZE CLOSED + GATE-SFX-ENTRY` (line 93) and "Minimal sequence (historical)" (line 117). Add one sentence: `After adoption of II-W0-06, GATE-INTELLIGENCE-CONSUME is additionally required (historical section; see the SFX roadmap).` No predicate changes. Ratifier: SFX owner (D-6).

## AM-11 SEF: scoped consumption rule

**File:** `governance/tickets/plans/ASF-SEF-MASTER-PLAN.md` (`2bb03394ad2f`), section `### SEF-X vs ARCH-FREEZE / SCENARIO-READINESS-X (operator — OD-SEF-02)`, after the bullet that starts `- **Forbidden by default:**` (line 148). Ratifier: SEF owner (D-5). Consistent with SFX roadmap line 141 ("SEF-X does not depend on SFX") and master plan section 6.1 (`G --> SEFA`, `SEF --> SEFA`).

```amend
AM: AM-11
FILE: governance/tickets/plans/ASF-SEF-MASTER-PLAN.md
KIND: insert-after
ANCHOR: - **Forbidden by default:**
ROW: - **Intelligence consumption (II-W0-06 overlay):** independent SEF engineering has **no** Intelligence prerequisite and no graph edge from Intelligence into it. `SEF-INTELLIGENCE-ADOPTION-SCOPED` requires `GATE-INTELLIGENCE-CONSUME` and `SEF-ENGINEERING-INDEPENDENT`; it does not require `GATE-SEF-CONSUME`, which keeps its existing SFX predicates and receives no Intelligence edge. OD-SEF-02 Option 3 is unchanged; HO-2 stays until OD-SEF-R2 and SEF acceptance.
```

Open decisions F-3 (`C-SEF-01` vs `C-SEF-01..03`) and F-4 (SEF-X membership in the SCENARIO-GATE set) are not settled by this amendment.

## AM-12 II-FIND-11 reconciliation (`T-IGX-070-C`)

**File:** `governance/tickets/T-IGX-070-C.md` (`5bcbbb85ef42`). Ratifier: governance owner and SFX owner (D-7). **Separate batch.**
The six-point contract (proposal 7.1) applies: reconcile the digest `5b15f41e` against `7c039ad2` in one authorized change; keep both digests visible; write no date earlier than the change date (no backdating); record the before and after blob in the batch record; touch no other ticket. This package supplies no edit.

## AM-13 Owner records (new files by the owners, no edit of AF or EQO documents)

- **ARCH-FREEZE owner record** (D-1): the Operator and the ARCH-FREEZE owner ratify the 46 RM499 rows as the mandatory AF predicates preserved in Foundation S1 and that `INTELLIGENCE-X` is outside N1-N13. The AF program files are not edited.
- **EQO / EC owner record** (D-3): ratifies the 25 classes (section 2.2 of the package) and the finite SCOPED manifest by its sha256 `120267ce9d82eec9ce4eae0eac1439925a12c90d9101f83a3d28dbfbc31647af`, citing `ENTERPRISE_CAMPAIGN_CLOSURE_CRITERIA.md` (`e60b65b1dd54`) as the criteria source. The EQO matrix and the campaign roadmap are not edited.
- Each record states S1 only: it is not S2 and not `FOUNDATION-ACCEPTED`.

## Not proposed

- No edit to `INTELLIGENCE-X-MASTER-PLAN.md` (already states the binding; its blob stays `03ed43dc12f3`).
- No edit to `SFX-MASTER-PLAN.md`, to the R1/R2 approval records or to the R2 amendment documents (historical; the SFX source register keeps the master plan bytes unchanged).
- No edit to the capability register `docs/project/capabilities/plan/INTEGRAX_INTELLIGENCE.md` (row II-W0-06 stays `plan_approved`, adoption not executed) until an owner records the adoption.
- No edit to the delivery specification (operator_reserved).
