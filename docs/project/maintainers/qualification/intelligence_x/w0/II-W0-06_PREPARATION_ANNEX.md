# II-W0-06 - Preparation annex (DRAFT)

**DRAFT preparation only. This annex adopts nothing, executes nothing and closes nothing.** It amends no source, opens no
gate, grants no acceptance and is not the independent check. Ticket: `T-IGX-240-B` (mandate M-005). It is not part of the
`PLAN_T-IGX-079-F` execution write set. "P" is [`II-W0-06_DEPENDENCY_ADOPTION_PROPOSAL.md`](II-W0-06_DEPENDENCY_ADOPTION_PROPOSAL.md);
"MP" is `INTELLIGENCE-X-MASTER-PLAN.md`. Scope: the gaps against MP section 4.2.

## 1. Source pins (git blob at HEAD `33c9ce0760fbd42c36d37df955b9a46ee48f3e6f`)

| Source | Blob at HEAD | P pin | Result |
| --- | --- | --- | --- |
| `docs/project/maintainers/plans/PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md` | `58935c06094a84452bad61bb0e096752ea5b7e4a` | `804a0c64b42e748ff4e878245985c06e85323f21` (P:72) | **MISMATCH** |
| `governance/tickets/plans/INTELLIGENCE-X-MASTER-PLAN.md` | `03ed43dc12f3c6d1a73e97f6ef26178f50cfd841` | `ce7d248cd43fe2dace182fb6eedf7cdc65b82622` (P:73) | **MISMATCH** |
| `governance/tickets/plans/SFX-MASTER-PLAN.md` | `41650185164180480763dd58dad20da3a9c71624` | same (P:74) | match |
| `governance/tickets/plans/ASF-SEF-MASTER-PLAN.md` | `2bb03394ad2f0974db24d297898a0fa0e46b4d36` | same (P:75) | match |
| `.../enterprise_quality_oversight/eqo_closure/EQO_MASTER_CLOSURE_MATRIX.md` | `aa51b849dfcae2581b40583fd7541fbe0aa12f58` | `cdca8296fab82f2e2a313e18373f919821495ddd` (P:76) | **MISMATCH** |
| `.../arch_freeze_program/RM499_ENTRY_MAP.md` | `cfff60abd317562c705ad8c1b75a9cecc64ef741` | same (P:77) | match |
| `.../arch_freeze_program/MEP-AF2_v2.1.md` | `25e9b65023b5c9bb385828ff8977449f58288e96` | `4a58e89a5325e04d504ed0375b54aa90debef24b` (P:78) | **MISMATCH** |
| `.../arch_freeze_program/ARCH_FREEZE_NODE_LEDGER.md` | `42fae6d35fe62304c2996ae2cb2fba5486d68cd9` | `ba3b58163342b11313dcfb85be286cdb3dc3f134` (P:79) | **MISMATCH** |
| `governance/tickets/plans/PLAN_T-IGX-079-F.md` | `ab8227f3756f8e4b30005a11003b44cba2094d15` | `88cfdf51933f44cd07a1a72e73e6c3996e6d6043` (P:1121) | **MISMATCH** |
| `.../scenario_factory_x/SFX_WAVE6_ENTRY_DECISION_PACKET.md` | `17c47bb46341f4d9d8807489870b0302e0159975` | none | recorded |
| `.../scenario_factory_x/r2/SFX_R2_WBS_DAG_AMENDMENT.md` | `69e8c86c97af70caf3cc5fecbb14baf179a4433f` | none | recorded |
| `.../intelligence_x/INTELLIGENCE_X_MANDATE_AUTHORIZATION_RECORD.md` | `f6ded4b9c8fbe5142dfa78afde78a2b7ac2c1880` | none | recorded |
| `governance/tickets/T-IGX-079-F.md` | `1961188dff11d910d234f3679e810dc15b754984` | none | recorded |
| `governance/tickets/T-IGX-070-C.md` | `5bcbbb85ef424b25182d08969412b3ee3e619ecc` | none | recorded |
| P itself | `9584309d9331762864a070c5286f22dca42886e3` | n/a | recorded |

- P:81 states `SOURCE_DRIFT: none`; that is no longer true at HEAD. P is not edited here; re-pinning belongs to execution.
- Roadmap drift: the section 3 stage ID list (rows and order) of `804a0c64` and `58935c06` is identical (compared by
  script). HEAD adds, among other text, a section 2.2 identifier taxonomy saying subordinate packages are not standalone
  section 3 predecessors. The sets below are derived from the **pinned** blob `804a0c64`.
- **Plan digest:** P:1121 cites `23a1c98dbc9ae0baa6a0d8e4c652943910642f70b983b5710497e24c51f7b5ff`; decision D5 (record line 40)
  binds `c89c189c543164a4270392d86386fb39ff552fb0b4af1d0af21673d20a7086f0`. Recorded facts, not resolved here: `plan_digest.py`
  on the HEAD plan returns `c89c189c...`; `T-IGX-079-F` carries `Approved:` for `c89c189c...` and its note
  II-W0-C-PLAN-CORRECTION-BEFORE-APPROVAL-01 records `23a1c98d...` -> `717351f6...` -> `c89c189c...` with P left for a later
  rebind. P section 9 still describes the plan as `plan_pending`; the ticket says `plan_approved`.

## 2. Per-source amendment matrix (proposed; nothing applied)

"Row" is the `PLAN_T-IGX-079-F` execution write-set row.

| Source (row) | Before | After (proposed) |
| --- | --- | --- |
| Global roadmap (2): stage registration | No `INTELLIGENCE-X` stage | Post-`ARCH-FREEZE` stage `INTELLIGENCE-X` (P section 1.1). Row position and status wording: UNRESOLVED |
| Global roadmap (2): header "Scenario gate" sentence | All mandatory stages closed, `SCENARIO-FACTORY-X` excepted | `INTELLIGENCE-X` also excepted |
| Global roadmap (2): section 2.0.3 and section 3 `ARCH-FREEZE` rows | "all mandatory stages CLOSED"; "mandatory roadmap OPEN = 0 and BLOCKED = 0" (except `PROD-Q` live slice) | Both quantifiers exclude `INTELLIGENCE-X`; set unchanged |
| Global roadmap (2): section 3 `SCENARIO-GATE` row | "all mandatory rows above (`SCENARIO-FACTORY-X` excepted)" | `INTELLIGENCE-X` also excepted (needed if its row is placed above the gate); set unchanged |
| Global roadmap (2): `SCENARIO-FACTORY-X` dependency (section 2.0.3, section 3 row, section 3.0.7b) | `ARCH-FREEZE` (+ `GATE-SFX-ENTRY`) for SFX-P5+; "first product priority" | UNRESOLVED: whether the roadmap itself repeats the additive `GATE-INTELLIGENCE-CONSUME` condition and how "first product priority" reads. Plan row 2 names stage registration only |
| SFX master plan (3): "Gate: GATE-SFX-ENTRY", gate table, critical path, wave diagram | `ARCH-FREEZE -> GATE-SFX-ENTRY -> W3 -> ... -> W8` | Gate predicates unchanged; versioned overlay: SFX-P5+ also requires `GATE-INTELLIGENCE-CONSUME` (P section 2). R1/R2 records and digests preserved |
| SFX **W3 / P4-B / P5 entry** | W3 = SFX-P4-B01, B02 and SFX-P5-01..07, all behind `GATE-SFX-ENTRY` | W3 splits: P4-B01/B02 keep `GATE-SFX-ENTRY` only (literal "SFX-P5+"); P5 units, and R2 units mapped to SFX-P5+, also need the consume gate. SFX owner to confirm the P4-B reading in the overlay text |
| SEF master plan (4) | OD-SEF-02 Option 3; no Intelligence condition | Versioned overlay: scoped consumption of shared Intelligence capabilities requires `GATE-INTELLIGENCE-CONSUME`; independent engineering unchanged (P section 3) |
| Wave 6 packet (5), section 4 item 4: **fast-start handoff** | On `ARCH-FREEZE = CLOSED` start `SCENARIO-READINESS-X`, "the sole mandatory predecessor of `SCENARIO-GATE`", in parallel with `SEF-X` W1 and `SFX-W3` | (a) READINESS is a required, not the only, predecessor (II-FIND-12). (b) `SFX-W3` can no longer be read as a whole-wave start at `ARCH-FREEZE` closure: only P4-B01/B02 remain eligible then; P5 waits for the consume gate. READINESS and SEF fast start unchanged |
| Wave 6 packet (5), section "post-W3" note (line 46) | W3..W6 do not wait on `GATE-SEF-CONSUME` | Still true for the SEF gate; must not read as "wait on no other gate" |
| SFX R2 WBS DAG amendment (not in write set) | ENTRY column `GATE-SFX-ENTRY` | UNRESOLVED: whether the master-plan overlay is sufficient; no write authority for this file |
| Intelligence register (6), P (1), FIND record (7), ticket (8) | Not adopted | Internal records of execution; they change no external predicate |
| `SCENARIO-READINESS-X`, independent `SEF-X` | Depend on `ARCH-FREEZE` only | Unchanged |

**Consequence to confirm at adoption:** `GATE-INTELLIGENCE-CONSUME` follows II-W9-07 and acceptance, so after adoption all
SFX-P5+ work (and therefore SFX closure) waits for the whole Intelligence program. The rule was accepted as R8 in
`T-IGX-079-F`; the roadmap and fast-start wording above does not yet reflect it.

## 3. Predecessor sets, before and after (pinned roadmap `804a0c64`)

**Set Q** - the 159 section 3 table rows above `ARCH-FREEZE` (file lines 340-498), in table order. The pinned blob does not
classify which rows are parent stages and which are subordinate packages; no row is dropped here.

```text
EBH-2E; ADR3-IMP-03-R1; ADR3-IMP-03 / M4; ADR3-IMP-04-R1; ADR3-IMP-04; ADR3-IMP-05; HARNESS-01-R5-W3-R1-Q2; EBH-2F;
EBH-2F-R2; EBH-2F-R2-R2; EBH-2F-R2-R1; EBH-2F-R2-R1-R1; EBH-2F-R2-R1-R1-R1; EBH-2F-R2-R1-R1-R1-R1;
EBH-2F-R2-R1-R1-R1-R1-R1; EBH-2F-R1; EBH-2F-R1-R1; EBH-2G; EBH-2G-R1; EBH-2G-R2; EBH-2G-R2-R1; EBH-2G-R2-R2; EBH-2H;
EBH-2I; HARNESS-QINF-01; HARNESS-W4; HARNESS-W5; HARNESS-W6; GOV-X1; INT-EXTCOMP-X; S24-GAP-04-P1-R1; S24-GAP-04-P2;
S24-GAP-04-P2-R1; S24-GAP-04-P2-R1-R1; S24-GAP-04-P2-R2; S24-GAP-04-P2-R2-R1; S24-GAP-04-CERT; INT-CONFIG-REAL-X;
INT-CONFIG-REAL-X-P0; INT-CONFIG-REAL-X-P0-R1; INT-CONFIG-REAL-X-P0-R2; INT-CONFIG-REAL-X-P0-R2-I1;
INT-CONFIG-REAL-X-P1-R1; INT-CONFIG-REAL-X-P1; INT-CONFIG-REAL-X-P2; INT-CONFIG-REAL-X-CERT; AW-7C; EBH-3; EBH-4;
HARNESS-W7; HARNESS-W8; HARNESS-RESIDUAL / SCHED-01; HARNESS-RESIDUAL / CE-01; HARNESS-FINAL; GOV-X2; CTRL-X; STATE-X;
TRACE-X; TRACE-X-P5-R2-P3-R1-R1-R1-R1; TRACE-X-P5-R2-P3-R1-R1-R1-R1-R1; TRACE-X-P5-R2-P3-R1-R1-R1-R1-R1-R1;
TRACE-X-P5-R2-P3-R1-R1-R1-R1-R1-R1-R1; TRACE-X-P5-R2-P3-R2; TRACE-X-P5-R2-P3-R2-R1; TRACE-X-P5-R2-P4;
TRACE-X-P5-R2-P4-R1; TRACE-X-P5-R2-P4-R1-R1; TRACE-X-P5-R2-P4-R1-R1-R1; TRACE-X-P5-R2-P4-R1-R1-R1-R1;
TRACE-X-P5-R2-P4-R1-R1-R1-R1-R1; TRACE-X-P5-R2-P4-R1-R1-R1-R1-R1-R1; TRACE-X-P5-R2-P4-R2; TRACE-X-P5-R2-P4-R2-R1;
TRACE-X-P5-R2-P4-R2-R1-R1; TRACE-X-P5-R2-P4-R2-R1-R1-R1; TRACE-X-P5-R2-CLOSED-WORLD; TRACE-X-CERT; TRACE-X-P6; CONFIG-X;
CONFIG-X-FINAL-R1; CONFIG-X-FINAL-R1-R1; CONFIG-X-FINAL-R1-R1-R1; CONFIG-X-R1; CONFIG-X-R1-R1; CONFIG-X-R1-R1-R1;
COMPAT-X; COMPAT-X-P0; COMPAT-X-P0-R1; COMPAT-X-P0-R2; COMPAT-X-P0-R3; COMPAT-X-R1; COMPAT-X-R1-R1; COMPAT-X-R1-R2;
COMPAT-X-R1-R3; COMPAT-X-R1-R4; COMPAT-X-R1-R5; COMPAT-X-R2-P0; COMPAT-X-R2-P0-R1; COMPAT-X-R2-P0-R2; COMPAT-X-R2;
COMPAT-X-R2-R1; COMPAT-X-R2-R1-R1; COMPAT-X-R2-R2; COMPAT-X-R2-R2-R1; COMPAT-X-R2-R2-R1-R1; COMPAT-X-R2-R2-R1-R1-R1;
COMPAT-X-R2-FINAL; COMPAT-X-R2-FINAL-R1; COMPAT-X-R3; COMPAT-X-R3-P0; COMPAT-X-R3-P0-R1; COMPAT-X-R3-P0-R1-R1;
COMPAT-X-R3-R1; COMPAT-X-R4; COMPAT-X-R4-R1; COMPAT-X-R4-R1-R1; COMPAT-X-R5; COMPAT-X-R5-P0; COMPAT-X-R5-P0-R1;
COMPAT-X-R5-P0-R1-R1; COMPAT-X-R5-P0-R1-R1-R1; TENANT-X-P0; TENANT-X-R1; TENANT-X-R2; TENANT-X-R3; TENANT-X-R4;
TENANT-X-R4-R1; TENANT-X-R4-R1-R1; TENANT-X-R4-R1-R1-R1; TENANT-X-FINAL; TENANT-X-FINAL-R1; TENANT-X-FINAL-R1-R1;
PROD-Q-P0; PROD-Q-P0-R1; PROD-Q-P0-R1-R1; PROD-Q-P0-R1-R1-R1; PROD-Q-P0-R1-R1-R1-R1; PROD-Q-P0-R1-R1-R1-R1-R1;
PROD-Q-P0-R1-R1-R1-R1-R1-R1; PROD-Q-P0-R1-R1-R1-R1-R1-R1-R1; PROD-Q-P0-R1-R1-R1-R1-R1-R1-R1-R1; PROD-Q-P2; PROD-Q-P3;
TENANT-X; PROD-Q; QUAL-X-P0; QUAL-X; SKILL-X; TOOL-LIFE-X; DIST-SCALE-X; EBH-5; EBH-6; DUP-X; ROADMAP-REPLAY-X; EBH-7;
EVOL-X; ENT-AUDIT-X; MCP-SERVER-X; PDC-X
```

| Affected node | Before | After |
| --- | --- | --- |
| `INTELLIGENCE-X` (new) | node absent | {`ARCH-FREEZE` = CLOSED, bound Foundation criteria accepted (`GATE-II-ENTRY`)}; internal order per MP section 5 |
| `ARCH-FREEZE` | Q (`PROD-Q` live slice may stay open), plus the row's mechanical entry criteria | identical; `INTELLIGENCE-X` not a member |
| `SCENARIO-GATE` | Q + {`ARCH-FREEZE`, `SEF-X`, `SCENARIO-READINESS-X`} (162 rows); plus enterprise audit baseline, freeze-SHA audit PASS, zero READINESS-discovered platform blockers, no known enterprise blocker; `PROD-Q` live slice before production rollout | identical; `INTELLIGENCE-X` and `SCENARIO-FACTORY-X` not members |
| SFX-P5+ (`SCENARIO-FACTORY-X` implementation) | {`ARCH-FREEZE` = CLOSED, ADR-SFX-001..006 Accepted (OD-SFX-06), OD-SFX-05, OD-SFX-09, OD-SFX-14, inventory re-pinned at `FREEZE_CERTIFICATION_SHA`, GEN set sealed} | before + {`GATE-INTELLIGENCE-CONSUME`} |
| SFX-P4-B01/B02 | the `GATE-SFX-ENTRY` set above (B02 also P4-B01) | identical |
| Scoped SEF consumption of Intelligence (new) | node absent | {`GATE-INTELLIGENCE-CONSUME`, independent SEF engineering work and authority (MP section 6.1, line 203)} |
| `SEF-X` independent engineering | {`ARCH-FREEZE` = CLOSED} | identical |
| `SCENARIO-READINESS-X` | {`ARCH-FREEZE` = CLOSED} | identical |
| `GATE-SEF-CONSUME` | {ADR-SEF-001 Accepted, OD-SEF-04, CON-N-01..05 and CON-E-01/02/04/05, `GATE-SEF-FULL`, SEF scoped B6, OD-SFX-10, C-SEF-01; C-SEF-02/03 dispositions UNRESOLVED (below)} | identical |

Edges added: `GATE-INTELLIGENCE-CONSUME` -> SFX-P5+; `GATE-INTELLIGENCE-CONSUME` -> scoped SEF consumption; independent SEF engineering -> scoped SEF consumption (MP section
6.1; not in the section 4 preparer run). Removed: none.

**UNRESOLVED - source tension:** the SFX gate summary (blob `41650185`, `GATE-SEF-CONSUME` row) says "incl.
C-SEF-01..03 dispositions", while the SFX section 3.3 bullets name only C-SEF-01. Neither reading is picked here.

**UNRESOLVED - source tension:** the `SCENARIO-GATE` row quantifies over all mandatory rows above except SFX, which
includes `SEF-X`; section 3.0.7 says the `SEF-X` track is independent of the gate "unless explicitly coupled in ticket".
`SEF-X` is kept in the set as the row text states. Roadmap authority decides; adoption must not change it silently.

## 4. Cycle check (self-check, NOT the independent check)

- Script (session artifact, not tracked): `.tmp/session/ix-w0-annex/check_dag.py`. Method: topological sort (Kahn); any
  node left over is on or behind a cycle.
- Inputs: section 3 rows of roadmap `804a0c64` (quantifier edges into `ARCH-FREEZE` and `SCENARIO-GATE`, plus the stated
  late-stage chain); SFX waves, `GATE-SFX-ENTRY` and section 3.3; SEF gates; all 69 MP packages (blob `03ed43dc`) with 163
  explicit dependency edges, wave entries/exits (section 5.2) and consumer closure order (section 5.1).
- Result: before proposed edges 274 nodes / 702 edges, **no cycle**; with proposed edges 275 nodes / 704 edges, **no cycle**.
- Negative controls (each correctly reports a cycle): `SCENARIO-FACTORY-X -> GATE-II-ENTRY`; `INTELLIGENCE-X ->
  ARCH-FREEZE` (shows the quantifier exclusion is necessary).
- Limits: SFX is modelled by wave and SEF by gate, not by task; the SEF consume gate is attached to all of SFX-W4
  (over-approximation; the packet says W4-CORE does not wait on it); Foundation/EQO criteria are not expanded. Edges were
  encoded by the preparer. Plan check Q06 on the adoption candidate and the independent check remain required.
- Node and edge counts depend on modelling granularity and are not comparable across models.
- Second check: a second agent of the same orchestrator rebuilt the graph at task level (402 nodes / 988 edges before,
  403 / 1033 with 44 added SFX-P5+ edges and 1 added scoped SEF edge) and found no cycle. This is not the formal
  independent qualification.

## 5. Open items and who decides

| Open item | State at HEAD | Decides |
| --- | --- | --- |
| SFX, SEF and roadmap owner agreement (P section 9.5 rows 4-11) | Recorded 2026-12-04 (`T-IGX-079-F`, II-W0-C-OWNER-ACCEPTANCES-01); one person holds all roles, so independence is still owed. Does not cover rows 1-3 or the UNRESOLVED points of sections 2-3 | SFX owner, roadmap authority (confirm or extend) |
| II-FIND-11 | Reconciliation contract accepted (R10); `T-IGX-070-C` still `plan_pending` with digest `5b15f41e...`; reconciliation not performed | SFX and governance, in a separately authorized batch; no backdating |
| II-FIND-12 | Clarification accepted (R11); packet wording and record (plan row 7) not written; `SEF-X` tension above | Roadmap authority and SFX owner |
| II-W0-05 closure | Open (dependency of II-W0-06 per MP and D5) | Domain owners, independent auditor, Operator |
| P re-pin and digest rebind (section 1) | Stale pins and old digest remain in P | II-W0-06 execution under `T-IGX-079-F` |
| Formal adoption | Not executed | Execution under `T-IGX-079-F` and M-005; publication of protected paths by the Operator |
| Independent qualification / G6 | Not run; needs a qualified candidate first | Independent auditor and Operator |
