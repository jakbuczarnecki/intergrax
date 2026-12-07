# EC-09 / EC-12 / EC-23 blocker receipt (2026-12-07)

Evidence record only. It changes no finding status, impact or roadmap row. Checked on `e359eb985`.
Finding data: the W4 accounting and the campaign requirement trace.

## EC-09: delivered or verified since the accounting

| Finding | Result |
|---|---|
| EQOA-A3-018 | corrected for EC-10 (#1044, #1053; catalogue statuses in #1092, open) |
| EQOA-A4-005 | verified on e359eb985: `check_dependency_ownership.py` OK, `test_dependency_governance.py` 6 passed |
| EQOA-A4-018 | corrected (EC-11, #1044, #1053) |
| EQOA-A4-038 | corrected in #1053 |
| EQOA-A4-041 | corrected in #1053 |
| EQOA-A6-008 | corrected (EC-13, #1044) |
| EQOA-A7-006 | corrected in #1053 |
| EQOA-A8-019 | gate delivered in #1044 |

Reconciliation to 186: findings not listed here keep an earlier disposition in the requirement trace, including 31 marked
`MISSING_OWNER_AUTHORIZATION` there that are covered by earlier work (26 `OWNER_PATCH_DELIVERED`, 5 `ALREADY_CORRECTED_VERIFIED`).

## EC-09: corrections blocked on their owner (22)

Each needs the named owner to make or authorize the change; the campaign may not edit another owner's closed record.

| Finding | Owner | What it concerns |
|---|---|---|
| EQOA-A1-020 | PDC-X program owner | PDC-X roadmap row says product implementation not started while the dossier contains P6, P7 and P8 records |
| EQOA-A2-014 | ARCH-FREEZE | Roadmap ledger L1931 still reads READY FOR INDEPENDENT AUDIT while the handoff and closure matrix record scope |
| EQOA-A2-015 | ARCH-FREEZE | Independent-audit claims without a preserved audit record: ENTERPRISE-FREEZE-CONTROL-01 (none found) and wave  |
| EQOA-A2-026 | QUAL-X / SKILL-X / TOOL-LIFE-X owners | Independent-audit artefacts (AUD-QUALX, AUD-SKILLX, AUD-TOOLLIFE) and the delegation record exist only as giti |
| EQOA-A2-029 | EBH-6 stage owner / Operator | EBH-6 closure rests on an unnamed independent auditor; independence basis not stated |
| EQOA-A2-032 | ARCH-FREEZE | ARCH-FREEZE operator decision register contradicts roadmap closure of EVOL-X / ENT-AUDIT-X |
| EQOA-A3-001 | FRZ checklist owner (Operator) | FRZ checklist hygiene: 8 off-vocabulary PASS statuses, a stale 'FRZ-AUD-* remain OPEN' sentence, and a table b |
| EQOA-A3-002 | ARCH-FREEZE | ARCH_FREEZE_FRZ_ACCEPTANCE_MATRIX is stale vs the checklist on exactly 21 rows (FRZ-AUD-01..10, FRZ-EVOL-01..1 |
| EQOA-A3-003 | PDC-X | Row-count statements disagree: PDC_INDEX says 168 requirement rows but the JSON matrix has 172; the roadmap st |
| EQOA-A5-005 | Tools domain owner | ADR3-IMP-03-R1 and IMP-03/M4 cite cert SHAs that predate the consumer migration that rewrote the contract |
| EQOA-A5-008 | ARCH-FREEZE | Tier-0 to Tier-3 import existed at the EBH-5/6/7, DUP-X and REPLAY-X certified pins; hard-boundary gates did n |
| EQOA-A5-014 | PRE-ENT campaign owner (T-IGX-034-A) / Operator | PRE-ENT final matrix blocker OD-HIST04-A still reports EVOL-X formal B6 as PENDING_AUTHORITY although the road |
| EQOA-A6-005 | ENT-AUDIT-X | Ten check categories (CMP, DUP, EXE, GOV, OBS, PLG, REC, REL, SEC, STA) are mapped in frz_coverage.v1.json onl |
| EQOA-A7-002 | ARCH-FREEZE / Observability / platform | Stale currency in closed-world gap register, diagnostic ledger and architecture debt register |
| EQOA-A7-020 | TRACE-X / roadmap owner | Two lineage TRACE-X roadmap rows remain unchecked READY FOR AUDIT with publication pending |
| EQOA-A7-024 | HIST campaign / roadmap owner | HIST and stage-registry statements overtaken by baseline sources (TOOL-LIFE-X, EVOL-X, SKILL-X/PROD-Q P2-C, Q- |
| EQOA-A7-033 | Register owners (Operator) | 14 register or limitation entries have no owner (OWNER_MISSING) |
| EQOA-A7-034 | Register owners (Operator) | 405 OPEN or DEFERRED entries carry no severity (1298 entries analysed; mechanical limitation entries included) |
| EQOA-A7-035 | Register owners (Operator) | 122 register entries state a currency that a source at the baseline contradicts (snapshot registers) |
| EQOA-A8-001 | PDC-X D5 (reconciliation PDC-D5-R016) | CRITIC_VERIFICATION architecture hub is deleted but the pair is still claimed and linked |
| EQOA-A8-009 | AW stage owner | AUTONOMOUS_WORK architecture doc maturity frozen at AW-0 while AW-7C is CLOSED and the package has 72 modules |
| EQOA-A8-018 | EVOL-X / MCP-SERVER-X / SFX / PDC-X doc owners | Feature and dossier hubs lag the roadmap: closed stages described as planning, blocked or not closed |

## EC-09: reserved decisions (79) and formal-gate requalifications (7)

Owner decision required (prefix `EQOA-`): A0-001, A0-002, A0-003, A0-004, A0-005, A0-006, A0-007, A1-011, A1-017, A1-018, A2-001, A2-002, A2-004, A2-008, A2-017, A2-020, A2-022, A2-034, A2-037, A2-038, A2-040, A2-041, A2-042, A2-048, A2-050, A3-007, A3-008, A3-010, A3-014, A3-016, A3-021, A3-022, A3-025, A3-026, A4-002, A4-003, A4-004, A4-009, A4-011, A4-012, A4-013, A4-016, A4-017, A4-019, A4-024, A4-030, A4-032, A4-035, A4-036, A4-043, A4-046, A5-001, A5-006, A5-009, A6-001, A6-002, A6-006, A7-005, A7-008, A7-010, A7-014, A7-015, A7-017, A7-018, A7-019, A7-023, A7-025, A7-027, A7-029, A7-036, A8-002, A8-003, A8-004, A8-012, A8-013, A8-014, A8-017, A8-021, A8-022.

Requalification bound to a formal gate: A0-008, A2-035, A3-012, A3-013, A3-030, A5-007, A5-011.

Also open: the A5-008 independent audit.

## EC-12: blocked

- The audit manifest digest (`81c2635e...`) differs from the digest pinned in `ENTERPRISE_AUDIT_BASELINE.json` (`0fe966e4...`);
  the baseline file is unchanged since that comparison. Re-promotion needs the reserved IIAC step.
- The manifest holds 91 checks while the roadmap row says 85; no independent audit verdict exists.

## EC-23: blocked

It requires EC-01..22, EC-24 and EC-25. EC-09 and EC-12 are not met for the reasons above.
