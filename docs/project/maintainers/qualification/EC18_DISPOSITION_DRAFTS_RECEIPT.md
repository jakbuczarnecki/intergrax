# EC-18 / R18 disposition drafts and blockers (mandate M-003)

Recorded 2026-12-09 on `development` `6107dc26f`. Checker: `scripts/qualification/ec_requirement_completeness.py`, unchanged. Not an independent audit; certifies nothing; no BLOCKS impact, owner or exception is decided here. Gaps before: 171 (51 `DISPOSITION_MISSING`, 119 `NOT_SETTLED`, 1 `STATUS_EXCEEDS_EVIDENCE`). Gaps after: 161 (41 `DISPOSITION_MISSING`, 119 `NOT_SETTLED`, 1 `STATUS_EXCEEDS_EVIDENCE`). Work-item (151) and criterion (25) results are unchanged.

## Drafted (10 gaps closed)

Format and location are the ones the checker already reads: `eqo_closure/c/<id>/CLOSURE.md` (`**Finding:**`, `**Disposition:**`), under `docs/`. Each record cites `EC17_W2_CAMPAIGN_B_RECEIPT.md` (sha256 `7e2f5cb2b6454df2ac325d8968b6727a8caf9cbeb8b912501100e915ddb22955`, state `MET`, probe revision `3df4f2851`) and the specific test, gate or static probe named in that row; each finding appears once.

| Finding | Disposition | Specific evidence |
|---|---|---|
| EQOA-A4-015 | ALREADY_CORRECTED_VERIFIED | no `RuntimeContext` construction in `agents/`; W2-01 171 passed |
| EQOA-A4-044 | ALREADY_CORRECTED_VERIFIED | `test_fc1_host_task_routing_posture.py`; W2-01 |
| EQOA-A4-006 | ALREADY_CORRECTED_VERIFIED | `check_runtime_event_tenant_propagation.py` OK on `uaep_executor.py`; WB02 74 passed |
| EQOA-A3-027 | ALREADY_CORRECTED_VERIFIED | `test_skill_execution_pinning_wiring_store_precedence.py`; W2-04 |
| EQOA-A4-026 | ALREADY_CORRECTED_VERIFIED | verifier factory fails closed; WB03 39 passed |
| EQOA-A4-037 | ALREADY_CORRECTED_VERIFIED | `test_od_037_guard_human_decision_persistence.py`; WB03 |
| EQOA-A2-009 | ALREADY_CORRECTED_VERIFIED | no `integrations._shared` import in `agents/`, `applications/`; W2-03 98 passed |
| EQOA-A3-011 | ALREADY_CORRECTED_VERIFIED | static probe (no `hasattr` under `intergrax/rag`); not a test run |
| EQOA-A4-007 | ALREADY_CORRECTED_VERIFIED | #1312; `EC24_BASELINE_RECEIPT.md` section A4-007 (sha256 `f8c024a6cda26edfa7e287e4eef010aa3d7cab602decf95d118d77ceb2a4c11e`); W2-10 21 passed |
| EQOA-A4-020 | ALREADY_CORRECTED_VERIFIED | `test_rw_bnd05_provider_switch_gate.py`; W2-03 |

Blocker note, EQOA-A4-008 (`STATUS_EXCEEDS_EVIDENCE`, not changed): the evidence exists but its destination, the `evidence_refs` of the `EQOA-A4-008` row in `eqo_closure/runs/ec_acceleration_03_4dc76c0e/W4_186_ACCOUNTING.jsonl`, is excluded by M-003. Destination and decision: Operator. Evidence to cite: `w4/W4-05_NONE_JUSTIFICATION.md` line 22 (sha256 `bdcc13e1c3591ea502119bba6ebceccd6840c277c3406e70f1ba77beaf24e972`), DEV-01 with 0 commits since `DOC_PIN`, `arch_freeze_impact=NONE`.

## Blockers: 41 `DISPOSITION_MISSING` not drafted

The source for all 41 is `EC17_W2_CAMPAIGN_B_RECEIPT.md` section Findings (51); a work-area pass does not back a finding disposition, so none is drafted without finding-specific evidence.

| Findings | Blocker | Needed |
|---|---|---|
| A2-043, A2-049, A2-027 | receipt cites only a generic WB07/WB09 pass (A2-043 requires a requalification record; A2-049 a restart-classifier gate; A2-027 a SKILL-X acceptance record) | finding-specific test or record; implementer can draft it next |
| A4-027 | serving routes MET, but lab/poc request models keep default `lab` tenant | Operator decision on the residual |
| A4-031 | OD-031=A open; fail-closed not authorized | Operator decision (OD-031) |
| A4-040 | ARCH-FREEZE holds the direct `uvicorn.run` | ARCH-FREEZE owner |
| A4-034, A4-045, A4-039 | consolidation work not done (retry budgets, vocabularies, two `ProofReceipt` models) | implementation package, then evidence |
| A1-021, A5-003, A7-030 (WB01); A7-021 (WB05); A4-025, A4-042, A5-002 (WB06); A2-047, A5-015, A7-013 (WB04) | work area not run (command over the tool limit) | background run of the area, then record |
| A2-019, A2-030, A5-012 | WB10 fails 3 replay gates (X1) | fix of the three gates |
| A1-008, A1-012, A1-015, A2-023, A2-024, A2-051, A6-007, A7-003, A7-007, A7-037 | WB11 not run; X2 (5 unclassified `compat_x` candidates); skip-marker and audit findings | WB11 run, X2 classification, independent audit (X5) |
| A7-009, A7-028, A7-031, A8-006, A2-031, A3-019, A5-010 | audit-type dispositions (N/A, skips, row-level replay, DUP-X) | independent audit (X5) |

## Blockers: 119 `NOT_SETTLED` (recorded status is not a disposition)

By recorded status: `OWNER_DECISION_REQUIRED` 80, `BLOCKED_EXACT_AUTHORITY` 12, `PARTIAL_OWNER_PATCH` 13, `REQUALIFY_BOUND_TO_FORMAL_GATE` 7, `EXACT_BLOCKER` 4, `PARTIAL` 2 (A3-004, A6-004 Campaign C bands), `BLOCKED_FORMAL_ACCEPTANCE` 1. Each is an Operator-reserved item (owner, accepted exception, BLOCKS impact, exact authority) or needs the owner patch or formal gate named in its row; ids and per-finding blockers are the checker output (`EC09_EC12_EC23_BLOCKER_RECEIPT.md`, `EC25_*`). An agent cannot settle them without a signed OD or the named gate; no row was changed.
