# SCENARIO-FACTORY-X: consolidated Operator decision package

| Field | Value |
|---|---|
| Date | 2026-12-13 |
| Baseline | `origin/development` @ `522558f4ec453c3a52dc800a176dd391f87b921c` |
| State | **ANSWERED IN PART on 2026-12-13.** Groups A and B, OD-SFX-R2-03 and OD-SFX-R2-04 accepted as recommended ([register](../SCENARIO_FACTORY_OPERATOR_DECISION_REGISTER.md), section 2.3). The answer decides no other row: F-3 was decided separately under `OD-II-W0-06-G6-CLOSURE-01`; the rest stay open. The text below is kept as it was answered |
| Replaces for use | [`SFX_WAVE6_ENTRY_DECISION_PACKET.md`](SFX_WAVE6_ENTRY_DECISION_PACKET.md) (2026-11-27) stays as history and as the longer rationale; where the two differ, this package is newer |
| Source of decision state | [Operator decision register](../SCENARIO_FACTORY_OPERATOR_DECISION_REGISTER.md) |

This package signs nothing, accepts no ADR, opens no gate and authorizes no implementation. Accepting every row does not open GATE-SFX-ENTRY: its other conditions are listed in [`SFX_ENTRY_READINESS.md`](SFX_ENTRY_READINESS.md).

## 1. How to answer

One answer in chat is enough. Name the rows accepted as recommended and every deviation, for example:

```text
SFX entry package @ <merge SHA of this file>:
Group A: accept as recommended. Group B: accept as recommended.
<ID>: <your deviation>.
```

An agent then writes one record per decision with that text as its provenance and updates the decision register (elevated tier). A row that is not named stays open. The signatures may be given before ARCH-FREEZE closes; the gate evaluation then checks whether the freeze changed anything they rely on.

## 2. Group A: conditions of GATE-SFX-ENTRY

| ID | Decision | Recommendation | Consequence of no answer |
|---|---|---|---|
| OD-SFX-05 | Node toolchain, lockfile and its IIAC treatment | Node LTS and `npm`; committed `applications/scenario_studio_application/web/package-lock.json` as an enumerated IIAC neutral row; path-filtered workflow `scenario-studio-web.yml`; `unit-tests.yml` stays free of Node | Entry gate cannot open; blocks SFX-U03 and SFX-U17 |
| OD-SFX-06 | Accept ADR-SFX-001..006 and settle their open questions | Accept all six **as amended** (section 3), with the answers of section 3.1 | Entry gate cannot open |
| OD-SFX-09 | Scope and rhythm of the post-freeze re-bind | Re-bind after every reporting wave: ECAP A1-A8 and D1-D6 with the product-path step ACT-N11 | Entry gate cannot open; later also blocks each wave exit |
| OD-SFX-14 | SAST and dependency scanning (`semgrep`, `ruff S`, `pip-audit`, `npm audit`) | SFX-scoped jobs first, on generated packages and the Studio web client; global pull-request gates unchanged | Entry gate cannot open; blocks SFX-U10 and SFX-U17 |

Two further entry conditions needed no signature, PF-3 and PF-4. Both are settled: PF-3 by a `SIMULATED` walkthrough under [OD-SFX-26](operator_decisions/OD-SFX-26.md), PF-4 by [OD-SFX-23](operator_decisions/OD-SFX-23.md) ([readiness record](SFX_ENTRY_READINESS.md), sections 3 and 4).

## 3. What OD-SFX-06 accepts

The [independent review record](SFX_ADR_001_006_INDEPENDENT_REVIEW_RECORD.md) covers the ADR text before decision D1 (verdict `ACCEPT_WITH_MINOR_DOC_PATCH`, 0 BLOCKER, CRITICAL or HIGH; all 12 patches applied). The change that adds this package also adds to each ADR a marked section "Amendment 2026-12-13". Section 5 of the review record covers those amendments. The other two checks that the gap analysis (OD-SFX-06 row) asks for also hold: `check_harness_adr.py` reports no finding about ADR-SFX (it still exits 1 on findings about other ADRs), and the GAP-23 citation is in ADR-SFX-006.

| ADR | Amendment |
|---|---|
| ADR-SFX-004 | **Material.** Applies D1: the IDE toolkit is an isolated SFX product component. Section 6 "v1, post-freeze" is superseded: SFX-P4-B01 and SFX-P4-B02 are not implemented, and SFX-U28 carries SFX-P10-08 without the shared-skill rewiring. Offline files enter through an import operation (UX-Q-04), which covers the R2 mission read models |
| ADR-SFX-001 | Applies D1 to Decision item 3 and to the ownership row for IDE rules; notes that R2 mission records stay Tier-2 product |
| ADR-SFX-002 | Adds the R2 artifact kinds, through Collaborative Work only. The proposal names four (mission, envelope, iteration, verdict). The amendment also adds source intake manifest and candidate comparison, which the R2 contract catalog defines in the same way; this goes beyond the proposal |
| ADR-SFX-006 | Dossier export also requires a `ScenarioEvaluationVerdict` PASS of the exported candidate (the champion, where candidates were compared). Aligns HO-2 and the GATE-SEF-CONSUME list with the roadmap |
| ADR-SFX-003, ADR-SFX-005 | Reference note only |

The R2 rows come from [`SFX_R2_ADR_AMENDMENTS_PROPOSED.md`](proposals/SFX_R2_ADR_AMENDMENTS_PROPOSED.md). A separate ADR-SFX-007 is not proposed, because the R2 records fit ADR-SFX-002. All six ADRs stay `Proposed`.

### 3.1 Open questions settled by the acceptance

| Question | Proposed answer |
|---|---|
| C-ECAP-01 (OD-ECAP-16) | ECAP section 16 does not apply to SFX as a Tier-2 product module under Option B; no ECAP revision. The per-wave duties stay |
| C-OD-02 ("Scenario Registry" in OD-SFX-01) | A catalog metadata sidecar (ADR-SFX-005), not a new registry |
| ME-1 (class of a new `applications/` host after the freeze) | Class A by definition; each wave's actual diff is still classified. Independent audit is mandatory for waves that touch authentication, persistence or security gates |
| ME-2 (own ADR for the JavaScript toolchain) | No; ADR-SFX-003 covers it |
| ME-3 (Phase K precondition) | Not needed; the Tier-3 host branch applies |
| OQ-002-1 | Scaffold output path `applications/<slug>_scenario_application/`; no Tier-0 change |
| OQ-002-2 | Extend the conformance check through a `scripts/` entry point |
| OQ-002-3 | SFX-computed `generated_tree_digest`, equal to a non-empty distribution checksum |
| OQ-002-4 | Log artifact revisions in the lifecycle stream |
| OQ-002-5 | Report FAILED with `failure.code = sfx.job.retry_budget_exhausted` until a dead-letter state exists |
| OQ-002-6 | In-repository RFC 8785 implementation, cross-checked in tests |
| Catalog layout (ADR-SFX-005 leaves it to ADR-SFX-002, which does not settle it) | Confirm: one workspace-scoped "SFX catalog" `WorkItem` |
| SFX-computed digest in place of an empty package checksum (ADR-SFX-005) | No; an entry with an empty checksum stays rejected. The OQ-002-3 digest does not change this |
| UX-Q-04 (offline files into the shared store) | An import operation on the API and MCP doors that validates and canonicalizes again; the CLI never writes shared stores |
| UX-Q-05 (change after approval) | Any change of the blueprint digest invalidates the approval |

## 4. Group B: not entry conditions, needed before the first contracts are accepted

| ID | Decision | Recommendation | Needed by |
|---|---|---|---|
| OD-SFX-17 (proposed) | Which doors may record approvals | Any door, only with a human-attributable principal; API-key callers stay at L0 and L1 | SFX-U01 contracts; SFX-U06, U13, U14 |
| OD-SFX-18 (proposed) | Self-approval | Forbidden on gated transitions; a separate human decision for dossier export | SFX-U01 contracts; SFX-U06, U27 |
| OD-SFX-19 (proposed) | Document upload in version 1 | Synthetic documents only | SFX-U04, U15 |
| OD-SFX-20 (proposed) | Hand platform findings to their owners | Record the handover now | none inside SFX |
| OD-SFX-10 | One-way edge SFX to SEF-X, SFX as named intake consumer | Sign now; human submission stays | GATE-SEF-CONSUME; SFX-U13 |

## 5. Group C: cross-programme questions

| ID | Question | Recommendation | Owner |
|---|---|---|---|
| F-3 | Which dispositions GATE-SEF-CONSUME names: `C-SEF-01` only, or `C-SEF-01..03` | (b) `C-SEF-01..03`, the stricter reading and the one the SFX roadmap already uses ([record](../intelligence_x/w0/II-W0-06_OPERATOR_ADOPTION_DECISION.md), D-5a) | Operator as SEF owner |
| C-SEF-01 | Register SFX as an intake consumer | Under OD-SEF-07 with OD-SFX-10 | Operator as SEF owner |
| C-SEF-02 | Network restriction (`T-P5-004`) is optional in SEF | Make it mandatory for GATE-SEF-CONSUME | Operator as SEF owner |
| C-SEF-03 | `CON-E-04` has no SEF task | Assign one | Operator as SEF owner |
| C-SEF-04 | SEF-X and the READINESS kit are coupled | No decision needed from SFX: it stays on the existing scaffold tools and defines no kit templates | SEF-X and READINESS |
| ADR-SEF-001, OD-SEF-04 | Acceptance; engineering state binding | Decide in the SEF-X programme; SFX only waits | Operator as SEF owner |
| OD-SEF-R2 with OD-SFX-R2-01 | Delegated submission and the autonomy envelope | Decide together when SEF-X delivers its package | Operator |

None of these blocks the start. They block the SEF-dependent tasks; OD-SFX-R2-01 also blocks SFX-U21, which has no SEF gate.

## 6. Group D: later decisions, listed so that none is a surprise

| ID | Recommendation | Needed by |
|---|---|---|
| OD-SFX-07 numeric targets | Decide after round 0 (SFX-U38) gives a baseline | Acceptance of SFX-U05; SFX-U29..U33 |
| OD-SFX-08 REF-2 and REF-3 | Include both, with the C-RDY-01 non-overlap guard | SFX-U30, SFX-U31 |
| OD-SFX-R2-03 REF-1 as first commercial slice | Yes | Commercial use; no unit |
| OD-SFX-R2-04 internal demonstration before full qualification | Allow, labelled `NOT PRODUCTION` | Any such demonstration |
| OD-SFX-13 production admission owner | Agent Runtime Governance | Production admission, outside SFX |
| OD-SFX-11 closure | After SFX-U36 | SFX-U37 |
| OD-SFX-12 | No subject left after D1; mark closed | none |
| OD-SFX-21, OD-SFX-R2-GOV-01 | Recorded, but without a formal signature. Optional: sign as recorded | none |

## 7. Housekeeping decisions

| ID | Subject | Recommendation |
|---|---|---|
| H-1 | `PRE_IMPLEMENTATION_READY_SHA`. The ladder defines it as `origin/development` when all of P0-P4-A are published. The documents are published (closeout `7d1d89415eb234531b6f6592160c1bcbd236b859`), but the walkthrough PF-3 (since OD-SFX-26 by independent sessions; result recorded on 2026-12-30) is an acceptance item of P4-A01 and OD-SFX-21 did not waive it | Grant `SFX_PRE_IMPLEMENTATION_READY` together with the PF-3 result, at the merge commit that publishes that result. It is not a condition of GATE-SFX-ENTRY and may stay unset without blocking the start |
| H-2 | Roadmap sections 1.2 (`MANUAL` row) and 5.2, the requirement trace and some state texts still name only GATE-SFX-ENTRY, although GATE-INTELLIGENCE-CONSUME now also gates SFX-U01..U37 | Order one wording correction by the SFX owner. The per-unit gate rows are already right, so nothing waits for this |
| H-3 | `GEN_SET.json` was not at its recorded location on 2026-12-13 ([readiness record](SFX_ENTRY_READINESS.md), section 4) | Confirm the location. If the file is lost, decide whether a new independent author writes a new set |

## 8. Not prepared as a decision

- Opening GATE-SFX-ENTRY or GATE-INTELLIGENCE-CONSUME: their conditions are not met.
- The start order for implementation: given only after both gates ([conditional mandate](SFX_CONDITIONAL_EXECUTION_MANDATE.md)).
