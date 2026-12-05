# ARCH-FREEZE remaining requirements accounting (2026-12-05)

Snapshot for the existing roadmap (MEP-AF2 v2.1, RW_PLAN, PLAN_T-IGX-076-A). It adds no scope.
Method: static read of code and records at `development` 7b31cddc0; no tests run. The register `landed` flags are stale and were not used as state.
Independent verification found for **no** RW ticket and no CODE_FIX row, so nothing is ACCEPTED. VERIFIED_NOT_ACCEPTED below rests on implementer records only. The 043 and 051 ticket groups were rated with different strictness (043 counted implementer green runs as verified).

## 1. CODE_FIX rows (39): NOT 2, PARTIAL 13, VNA 24, ACCEPTED 0

Update after the scan: branch `af-opb-last3b` @7e322a808 (not pushed, not reviewed) settles TYP-05 and BND-06; DEBT-04 is blocked (extraction `2f570d476` only).

### 1.1 Unrealised product behaviour

| Row | State | Owner ticket | Missing platform behaviour | Depends on | Confirming test |
|---|---|---|---|---|---|
| BND-06 | on branch, unreviewed (was NOT) | 043-J | transport inventory and gate | review, merge | test_rw_gates_transport_semantics.py |
| PRD-08 | NOT | 043-J | production-only-bypass gate, CREATE provenance inventory, strict-graph evidence | write-set amendment, PT-G01, PT-D10 | test_rw_gates_production_only_bypass.py (to write) |
| DEBT-02 | PARTIAL | 051-H | transitional-authority entries and shims not closed (169 seams) | OWN-02/05, PT-Q02 | test_rw_deps_core_ownership_declared.py |
| DEBT-04 | PARTIAL | 051-F | zero-PARTIAL proof | PDC-D6-R024 owned exception (Operator, variant A, 2026-12-05); validator behaviour stays open under 051-B, before FCS | test_rw_gates_partial_inventory.py |
| FRZ-10 | PARTIAL | 052-I/J | post-freeze policy not active | G2, Operator (post-G2 by design) | test_pfp_post_freeze_policy_gate.py |
| OWN-02 | PARTIAL | 043-J | contract census gate, duplicate ratification | PT-Q05 | test_rw_gates_contract_census.py (to write) |
| OWN-03 | PARTIAL | 043-H | GR-12 strict composition (PDC-D4-R020), no fix record found | PT-Q02 | test_nt_ent_iso_red_first_probes.py |
| OWN-05 | PARTIAL | 043-H | 4 of 5 duplicate mechanisms unscanned | 043-J, PT-Q05 | test_rw_own05_duplicate_mechanisms.py |
| PLG-01 | PARTIAL | 043-J | single evaluator contract with refusal | PT-D07 | test_rw_gates_plugin_contracts.py (to write) |
| PLG-02 | PARTIAL | 043-J | absence gate and N/A evidence | PT-G02 | NT-PLG-02-1/2 |
| PLG-06 | PARTIAL | 043-J | tool/skill/MCP/integration package inventory gate | write-set amendment | test_nt_plg_red_first_probes.py |
| PLG-07 | PARTIAL | 043-J | package cannot exceed manifest; `allowed_tools=None` path unverified | none seen | NT-PLG-07-1 (to write) |
| PRD-05 | PARTIAL | 043-H | direct `uvicorn.run` in several applications; entrypoint census gate | PT-B01 | test_wb_serving_bind_defaults.py, NT-PRD-05 |
| SEC-06 | PARTIAL | 051-B | PRODUCT profile admits plugins without provenance (only STRICT refuses) | 043-A provenance amendment | test_rw_supply_defense_plugin_provenance_required.py |
| TEN-10 | PARTIAL | 051-A | `tenant_id="default"` on serving surfaces; missing tenant not rejected | write-set amendment, 043-J G-09 | test_nt_ten_red_first_probes.py |

### 1.2 VERIFIED_NOT_ACCEPTED (needs independent verification and acceptance at the freeze SHA)
BND-04, BND-05, CFG-02, CFG-06, CFG-08 (Operator approval pending), CTR-01, CTR-02, CTR-06, DEBT-03 (OD-AF-23 signature pending), EXE-02, PLG-05, PRD-03, REG-09, REL-07, REL-09, REL-10, RPL-04, SEC-04, TEN-01, TEN-02 (static gate only), TEN-07, TYP-01, TYP-03 (Nexus seam only), TYP-05 (now settled on branch).

## 2. RW Train tickets (29): PARTIAL 3, IN_FLIGHT 2, IMPLEMENTED_NOT_VERIFIED 13, VNA 11, ACCEPTED 0
- PARTIAL: 043-A, 043-J, 051-B.
- IN_FLIGHT at scan: 051-F (now blocked), 051-G (A2 green `6127b4814` on branch).
- INV: 043-H, 046-G, 051-A, C, D, E, H, I, N, 052-I, 078-C, D, E.
- VNA: 043-B, C, D, E, F, G, I, M, N, 044-F, 046-D.

Product work still open inside tickets:
- 043-A: integration and context entry-point plugins load without provenance; strict host authority residual; strict persistence wiring test reds/hang.
- 043-J: E2, E3, E4 (E4 beyond tenant checks blocked on Campaign B-1); queue `RuntimeEvent` boundary; PLG/OWN/PRD rows above.
- 051-B: host retention composition (no shipped caller of artifact retention); sandbox wiring gate state unverified.
- Gaps seen outside write sets, must be reconfirmed: 051-N EX-D1-02 on shipped strict path (Q-AB-06/07); 043-H three reds of 12-04 without a seen rerun; 043-N two reds in nexus loop finalization hook.

## 3. PLAN_T-IGX-076-A (foundation product plan, ticket in_progress, no owner field)

| Item | State | Missing behaviour / confirmation |
|---|---|---|
| A3 | PARTIAL (?) | opened client must never yield injected or in-memory store (`milvus/opens.py` keeps `store` parameter) |
| B2 | PARTIAL (?) | refusal of process-memory CAS task store |
| B4 | PARTIAL (?) | ack only after settle, redelivery, no eager fallback |
| B6, B7 | UNVERIFIED | Kafka refusal; worker opens ledger, checkpoint, pin itself |
| C4 | PARTIAL | LTM/org durability gate, Mongo refusal; recorded failure test_ten_08b |
| D4 | PARTIAL (?) | same prompt with different version refuses |
| D5 | PARTIAL (?) | tool add, tenant widening, deny-to-allow refused |
| E4 | PARTIAL | `local_workspace/mcp/server.py` and `canonical_host_templates.py` still default to non-strict |
| F3 | PARTIAL | undeclared external call in a queue handler is not blocked |
| A1, A2, B1, B3, B5, C1, C5, D1-D3, D6, E1-E3, F2, F7, G events | INV | run named acceptance tests, independent check |
| C2, C3, C7 | VNA | acceptance |
| Test/doc: C6, E5, F1, F4-F6, F8, G1-G4 | INV or UNVERIFIED | run the plan's full gate once, record it |

## 4. MEP-AF2 product obligations outside RW and CODE_FIX (list may be incomplete)

| Item | State | Missing behaviour | Ticket / owner | Confirmation |
|---|---|---|---|---|
| EX-D7-03 | PARTIAL | queued TaskRequest without producer identity (3 call sites) | none; ruling Q-RC-04 | test_rw_recovery_producer_identity.py |
| EX-G-01 / D7-R012 | PARTIAL | SQLite single writer, multi-instance fail closed | T-AF2-VBN-DOSSIER (050-H/052-C) | PT-Q09 |
| KR-07 | NOT (static) | Mongo document store lacks conditional write (CAS) | UNASSIGNED | CAS contract test |
| KR-23 | UNVERIFIED | MCP scaffold vs strict agent-contract authority | UNASSIGNED | 11 named tests |
| KR-24 | NOT (register) | scaffold MCP opt-in default strict | 039-A draft, no owner | strict xfail turns green |
| KR-19 | UNVERIFIED | second import cycle in observability export | UNASSIGNED | import gate |
| KR-17, KR-18, KR-27 | INV | independent check | UNASSIGNED | register tests |
| EX-D4-05, EX-D4-03 (PRD-07) | UNVERIFIED | separation gate | DS-EXC / T-AF2-MANIFESTS | gate test |
| EC tickets 076-A, 080-A | in progress | see section 3 | own tickets | own criteria |
| EC tickets 077-A/B/C | plan approved | per plans | gated | own criteria |

Not product work (do after code is final): documentation nodes (10), test/tooling nodes (16), audit and requalification nodes, certification and Operator nodes (PT-S01-S06, RB-2, G2, FCS, M3, ENTRY, FRZ-FRZ, DS-ADM, B7/B8 promotions, OD-AF items).

## 5. Shortest safe path (existing tickets only)

Rule: every product change lands before FCS fixes the freeze SHA; verification and acceptance then run once, at that SHA.

1. Finish OP-B: record PDC-D6-R024 as an owned exception (variant A approved), finish 051-F, fix the FRZ-BND-06 review finding, independent review of `af-opb-last3b`, merge-commit PR, `--pre-g2` 12/12. Handle the PT-Q02 re-audit verdict (FAIL reopens W3).
2. Product lane 1, serial on `applications/_shared/*_wiring.py`: 076-A partial and unverified items, then 043-A provenance, then 051-B (SEC-06, retention, PDC-D6-R024 strict validator for F-D6-10).
3. Product lane 2, parallel to lane 1 where files do not overlap: 051-A (TEN-10), 043-H (OWN-03, OWN-05, PRD-05), 043-J (OWN-02, PLG-01/02/06/07, PRD-08).
4. Product lane 3: 051-H (DEBT-02, needs OD-AF-23), section 4 items, 080-A, 077-A/B/C. UNASSIGNED rows get an amendment on the nearest existing ticket before work starts.
5. One consolidated independent verification of sections 1-4 on one SHA; fix only what fails.
6. Documentation and test nodes, then G2, W4 (PT-Q02, RB-2, R, FCS), W5-W8 (M3, ENTRY, CLOSED). 052-J / FRZ-10 activates after G2.

Concurrency (T-IGX-152-B, MEP-AF2 Appendix V7 N12): the lanes above are content order only; execution limits (one implementer, one active pytest) are set by [`AF_EXECUTION_AUTHORIZATION_RECORD.md`](../../docs/project/maintainers/qualification/arch_freeze_program/AF_EXECUTION_AUTHORIZATION_RECORD.md); content dependencies are RW_PLAN §9 edges.
Whether G2 may precede lanes 2-4 is set by the canonical wave order and was not re-derived here; FCS may not.

## Correction (delta review of b2358bc0e)
F-D6-10 / PDC-D6-R024: the strict-config validator already refuses weak or disabled settings (`applications/_shared/security_assembly_resolver.py:216-327`; T-IGX-051-B NT-RW-SUP-09 a-e PASS, implementer record). The open product gap is composition: no product caller found (SUP-08 / G-09, EX-D6-02, owner 051-B). Read any "validator behaviour must be implemented" line above and the EX-D6-05 text accordingly. Static scan statements taken from RW_PLAN "at HEAD" may be stale in other rows too.
