# REF-1 assisted sandbox POC - path cards

**DRAFT — NOT IMPLEMENTATION_AUTHORIZED**

Status: planning artifact only. No card below may be implemented until the operator/orchestrator removes this header and a ticket `T-IGX-<NN>-<L>` exists per card (AGENTS.md "Delivery DevOS"). No copied prose: every fact is an ID plus file:line.

Abbreviations. DAG = `docs/project/maintainers/qualification/scenario_factory_x/r2/SFX_R2_WBS_DAG_AMENDMENT.md`. WBS = `.../scenario_factory_x/SFX_WBS.md`. RDM = `.../r2/SFX_R2_IMPLEMENTATION_READINESS_MATRIX.md`. HO = `.../SFX_IMPLEMENTATION_HANDOFF.md`. REFP = `.../r2/SFX_R2_REF_GEN_EVALUATION_PLAN.md`. PLAN = `docs/project/capabilities/plan/SCENARIO_FACTORY.md`. GAPREG = `SFX_GAP_REGISTER.md`. GAPAN = `SFX_GAP_ANALYSIS.md`.

Gate vocabulary (DAG:39-44, RESOLVED): the DAG **GATE column is the CERTIFICATION gate** (programme checklist that must be green before the task's evidence counts toward wave certification). **Entry preconditions** are the DEPENDENCIES column plus entry gates named in HO:88 / DAG:30 / RDM:14. Every card below therefore lists "Entry preconditions" and "Cert gate (DAG col)" separately.

## 1. Path and precondition

- Path (assisted, first sandbox POC): DAG:34 ; HO:109. No R2-W5-03 driver (DAG:34 ; HO:109).
- Sequence: W3 -> R2-W4-01..04 (W4-CORE) -> R2-W4-06 -> R2-W5-01 -> R2-W7-01.
- Hard dependency: W3 as a whole (DAG:34); R2-W3-01 is the direct edge (DAG:59, DAG:61). W3 cards are referenced by ID only in `agent-env/plans/sfx/W3_TASK_CARDS.md`. R2-W3-04 (DAG:63) only feeds R2-W4-05, which is off-path.
- Gate GATE-SFX-ENTRY: PLAN:45. GATE-SEF-CONSUME: PLAN:46 - NOT MET. C-SEF-01..04: OPEN (GAPREG:40-43).
- Write set rule (Option-B, all cards): Tier-2 `agents/scenario_factory/` (WBS:20) and Tier-3 `applications/scenario_studio_application/`. No `intergrax/` (Tier-0/1) edits; no import-boundary violations (AGENTS.md hard boundaries). All module paths below are PROPOSED (DAG "PROPOSED", RDM:53-61).
- Proof bundle root: `.tmp/proof/sfx/ref-1/<run-id>/`; per-card subdir `<CARD-ID>/` (intergrax-core "Session artifacts").

## 2. Summary: SEF independence

| Card | Entry preconditions | Cert gate (DAG col) | SEF-independent? |
|---|---|---|---|
| R2-W4-01 | R2-W3-01, GATE-SFX-ENTRY (DAG:59) | GATE-SFX-ENTRY (DAG:59) | YES |
| R2-W4-02 | R2-W4-01 (DAG:60) | GATE-SFX-ENTRY (DAG:60) | YES |
| R2-W4-03 | R2-W3-01 (DAG:61) | GATE-SFX-ENTRY (DAG:61) | YES |
| R2-W4-04 | R2-W4-03 (DAG:62) | GATE-SFX-ENTRY (DAG:62) | YES (GAPAN:62) |
| R2-W4-06 | R2-W4-04,01,02,03 (DAG:64) + GATE-SEF-CONSUME (HO:88; DAG:30; RDM:14) | GATE-SEF-CONSUME (DAG:64) | NO - BLOCKED (PLAN:46 not met) |
| R2-W5-01 | R2-W4-02 (DAG:67) | GATE-SFX-FULL (DAG:67) | YES (no SEF edge; HO:109 consistent) |
| R2-W7-01 | R2-W5-01, R2-W4-06 (DAG:79) | GATE-SFX-FULL (DAG:79) | NO - BLOCKED transitively via R2-W4-06 |

SEF-independent set that can run after GATE-SFX-ENTRY alone: R2-W4-01..04, plus R2-W5-01 once R2-W4-02 is done. OD-SEF-R2 is NOT required on this path (it gates only R2-W4-07, DAG:66; DAG:35).

## 3. Cards

### R2-W4-01 - goal-first discovery and spec
- IDs: R2-W4-01 (DAG:59, RDM:53); WBS SFX-P6-01 (WBS:77), SFX-P6-02 (WBS:78).
- Scope: intake/goal/spec for the invoice-vs-PO goal; spec validator rejects invalid specs with pointer (WBS:78).
- Write set: `agents/scenario_factory/discovery/`, `agents/scenario_factory/specification/` (WBS:77-78); fixtures `tests/fixtures/scenario_factory/discovery/` (WBS:77). Tier-3: Studio intake view under `applications/scenario_studio_application/` (PROPOSED).
- Entry preconditions: R2-W3-01 (DAG:59); GATE-SFX-ENTRY (PLAN:45). Cert gate (DAG col): GATE-SFX-ENTRY. SEF: independent.
- Oracles: none directly; supplies goal/spec that R2-W4-02 binds REF1-O-01..08 to (REFP:13-20).
- Tests: replay fixtures + eval, blocking validation (DAG:59); validator unit + replay (WBS:78). Target: completeness vs OD-SFX-07 (WBS:77).
- Proof: `.tmp/proof/sfx/ref-1/<run-id>/R2-W4-01/` (eval report, validator log).

### R2-W4-02 - business oracles in test plan
- IDs: R2-W4-02 (DAG:60, RDM:54); WBS SFX-P9-01 (WBS:92).
- Scope: encode REF1-O-01..08 as deterministic, independently-negative oracles in the test plan; oracle definition only, no verdict (verdict is R2-W5-01).
- Write set: `agents/scenario_factory/testing/` (WBS:92, DAG:60 PROPOSED); oracle fixtures `tests/fixtures/scenario_factory/ref1/` (PROPOSED).
- Entry preconditions: R2-W4-01 (DAG:60). Cert gate (DAG col): GATE-SFX-ENTRY. SEF: independent.
- Oracles: define O-01, O-05, O-06 (business, REFP:13,17,18); O-03 definition only (REFP:15); O-04, O-07 (security/injection, REFP:16,19); O-02 fixture-level only (counter definition; full proof deferred to R2-W7-01, REFP:14); O-08 evidence-ref schema (REFP:20).
- Tests: oracle unit + golden, independent negatives (DAG:60); REF-1 plan runs L2 (WBS:92).
- Proof: `.tmp/proof/sfx/ref-1/<run-id>/R2-W4-02/` (oracle-golden log).

### R2-W4-03 - goal-aware blueprint
- IDs: R2-W4-03 (DAG:61, RDM:55); WBS SFX-P7-01..04 (WBS:80-83).
- Scope: capability resolver, blueprint/profile composer (L2: LAB, fixture adapters, egress deny, WBS:81), semantic diff, secret-refs-only setup (WBS:82).
- Write set: `agents/scenario_factory/resolution/`, `.../blueprint/`, `.../integration/` (WBS:80-83).
- Entry preconditions: R2-W3-01 (DAG:61). Cert gate (DAG col): GATE-SFX-ENTRY. SEF: independent.
- Oracles: none directly (supports O-04, O-07 via egress-deny profile, WBS:81).
- Tests: golden digest, deterministic (DAG:61); golden blueprints, no-secret-value scan, diff tests (WBS:80-83).
- Proof: `.tmp/proof/sfx/ref-1/<run-id>/R2-W4-03/` (blueprint digest log).

### R2-W4-04 - DETERMINISTIC_SCAFFOLD baseline
- IDs: R2-W4-04 (DAG:62, RDM:56); WBS SFX-P8-01 ONLY (WBS:84). SFX-P8-02 is OUT of this card and out of the minimal path (section 4).
- Scope: `EngineeringHandoffPort` + deterministic scaffold adapter; label must not be presented as the POC itself (DAG:62 "!= POC label").
- Write set: `agents/scenario_factory/handoff/{port.py,scaffold_adapter.py}` (WBS:84).
- Entry preconditions: R2-W4-03 (DAG:62; WBS:84 P7-02). Cert gate (DAG col): GATE-SFX-ENTRY. SEF: independent (GAPAN:62).
- Oracles: none (consumed by R2-W4-06 and R2-W7-01 as the baseline tree).
- Tests: same blueprint -> same tree digest; `scenario_architecture_conformance` (WBS:84; DAG:62).
- Proof: `.tmp/proof/sfx/ref-1/<run-id>/R2-W4-04/` (tree digest).

### R2-W4-06 - SEF assisted handoff (HO-2 human submit)  [BLOCKED]
- IDs: R2-W4-06 (DAG:64, RDM:58, REQ-R2-012 RDM:36); WBS SFX-P8-03 (WBS:86).
- Scope: intent draft, human submit, SEF record tracking, bundle verification HO-1..7; no auto-submit (DAG:64).
- Write set: `agents/scenario_factory/handoff/sef_adapter.py` (WBS:86), flag-gated; Tier-3 submit UI under `applications/scenario_studio_application/` (PROPOSED).
- Entry preconditions: R2-W4-04, R2-W4-01, R2-W4-02, R2-W4-03 (DAG:64); GATE-SEF-CONSUME (HO:88; DAG:30; RDM:14) - NOT MET (PLAN:46). WBS:86 also lists P8-02 as a dep - reversed vs DAG:65, section 5 item 2.
- Cert gate (DAG col): GATE-SEF-CONSUME (DAG:64). BLOCKED by: GATE-SEF-CONSUME and C-SEF-01..04 (GAPREG:40-43). Not blocked by OD-SEF-R2.
- Oracles: O-02, O-03 (handoff path) - **inferred** (REFP:14-15 gives evidence types only: effect counter, escalation record; neither names R2-W4-06).
- Tests: contract tests vs SEF schemas; HO tests; HO-1..7 green (WBS:86; DAG:64).
- Proof: `.tmp/proof/sfx/ref-1/<run-id>/R2-W4-06/` (HO bundle).

### R2-W5-01 - business outcome evaluator
- IDs: R2-W5-01 (DAG:67, RDM:61, REQ-R2-007 RDM:31); WBS SFX-P9-01 (WBS:92).
- Scope: verdict view over independently pinned oracles; code-pass is not business-pass (DAG:67).
- Write set: `agents/scenario_factory/testing/eval_view` (DAG:67 PROPOSED); Tier-3 verdict view under `applications/scenario_studio_application/` (PROPOSED).
- Entry preconditions: R2-W4-02 (DAG:67; RDM:61). Cert gate (DAG col): GATE-SFX-FULL (DAG:67) - evidence counts toward certification only after FULL; not an entry gate (DAG:39-44). SEF: independent; does NOT consume R2-W4-06.
- Oracles: evaluates O-01, O-05, O-06 (business); O-08 evidence_refs / verdict digest (REFP:13,17,18,20).
- Tests: oracle injection (DAG:67; RDM:31); verdict digest as proof.
- Proof: `.tmp/proof/sfx/ref-1/<run-id>/R2-W5-01/` (verdict digest).

### R2-W7-01 - REF-1 replay  [BLOCKED]
- IDs: R2-W7-01 (DAG:79, RDM:73, REQ-R2-013 RDM:37); WBS SFX-P12-01 (WBS:119).
- Scope: end-to-end REF-1 replay (invoice vs existing PO), assisted mode, sandbox only, no real ERP (DAG:79; HO:124 STOP).
- Write set: `tests/qualification/scenario_factory_x/ref1/` and fixtures (PROPOSED, DAG:79 "fixtures+qual"). **EXPLICIT EXCEPTION** to the Option-B `tests/unit` placement rule; precedent WBS:93-96, WBS:99 (`tests/qualification/scenario_factory_x/...`). Needs ticket write-set approval before use. Driver code under `agents/scenario_factory/` only if needed.
- Entry preconditions: R2-W5-01, R2-W4-06 (DAG:79; RDM:73). WBS:119 additionally lists W6 (section 5 item 3). BLOCKED transitively by GATE-SEF-CONSUME via R2-W4-06 (PLAN:46 "agentic runs in W7"; HO:109).
- Cert gate (DAG col): GATE-SFX-FULL (DAG:79) - certification only, not entry (DAG:39-44). PLAN:47 note: GATE-SFX-FULL itself requires REF-1..3 verified in agentic mode; certification-only requirement, does not gate the assisted POC.
- Oracles: replays all REF1-O-01..08 (REFP:13-20; HO:103-126). Owns the full proof of O-02 (idempotency/effect counter) and O-03 (escalation record).
- Tests: REF1-O-* bundle (DAG:79; RDM:37).
- Proof: `.tmp/proof/sfx/ref-1/<run-id>/` (ref-1 bundle root; includes sub-bundles of the cards above).

## 4. Excluded from the minimal path

| ID | Reason |
|---|---|
| SFX-P8-02 / R2-W4-08 | DAG:65: W4-SEF, depends on R2-W4-06; not in DAG:34 path. Blocked and out of path (coordinator decision PF-4). |
| R2-W4-05 | Planner projection; not in DAG:34 path. |
| R2-W4-07, R2-W5-03, OD-SEF-R2 | Autonomous POC only (DAG:35, DAG:66, DAG:69; HO:109). |
| R2-W8-02 | SEF grant evidence (DAG:87), W8 closure. |

## 5. Resolved items and open ambiguities

1. **W5-01 / W7-01 gate - RESOLVED (taxonomy DAG:39-44).** The DAG GATE column is the certification gate; entry preconditions are the DEPENDENCIES column. GATE-SFX-FULL on R2-W5-01 (DAG:67) and R2-W7-01 (DAG:79) only means their evidence counts toward certification after FULL. No contradiction with HO:109 (assisted minimal sequence) or HO:89 (full certification uses GATE-SFX-FULL), and no circularity. Retained note: PLAN:47 defines GATE-SFX-FULL as REF-1..3 + GEN verified in agentic mode - a certification-only requirement.
2. **P8-02 / P8-03 dependency direction is REVERSED between sources.** WBS:85-86: SFX-P8-03 depends on SFX-P8-02. DAG:65: R2-W4-08 (= P8-02) depends on R2-W4-06 (= P8-03). Decision (coordinator, PF-4): P8-02 out of minimal path; direction mismatch left for the canonical owner.
3. WBS:119 gives SFX-P12-01 deps "W6 + GATE-SEF-CONSUME"; DAG:79 lists only R2-W5-01 and R2-W4-06. PLAN:49 critical path also includes W6. W6 cards out of scope here.
4. R2-W4-06 depends on GATE-SEF-CONSUME (PLAN:46), whose conditions lie outside SFX (e.g. OD-SFX-10, SEF GATE-SEF-FULL); status of each unverified here.
5. O-02/O-03 split (definitions in R2-W4-02, full proof in R2-W7-01, handoff mapping in R2-W4-06) is inferred, not stated in sources.
6. All module paths are PROPOSED (RDM:53-61); names beyond WBS:77-86 are placeholders.

## 6. Verification budget per card (implementation phase, later)

One `uv run pytest` per step with multiple paths (intergrax-core "Test budget"); `uv run ruff` once; ticket gate `uv run python -m scripts.governance.igx_gov ticket` before push; commit trailer `Ref: governance/tickets/T-IGX-<NN>-<L>.md`.
