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

## EC-09: re-check of the 22 owner-blocked corrections (2026-12-08, `20702f534`)

| Finding (`EQOA-`) | Result on this head |
|---|---|
| A8-009 | delivered: `AUTONOMOUS_WORK.md` maturity boundary now states the implemented AW phases |
| A3-003 | already corrected: `PDC_INDEX.md` states 172 rows, equal to the JSON `row_count` |
| A8-001 | already corrected: `CRITIC_VERIFICATION.md` tombstone exists; restating the FRZ-CTL-05 owner stays with the checklist owner |
| A8-018 | hubs carry roadmap-pointer or locked status (EVOL-X, MCP-SERVER, PDC); SFX plan hub defers to the SFX roadmap set |
| A5-014 | already corrected: supersession note on the PRE-ENT `OD-HIST04-A` row |
| A7-024 | already corrected: point-in-time note on the historical SHA registry |
| A5-008 | code part verified: the BND-03 gate scans dynamic imports in all of `intergrax/`; independent audit still open |
| A6-005 | mapping delivered (see EC-12) |

A5-008 scope of the boundary claims: the EBH-5, EBH-6 and EBH-7 boundary claims predate the removal of the Tier-0 to
Tier-3 import and hold only from `8bfee643f` (T-IGX-033-A); they do not hold at the earlier certified pins.

A5-008 freeze selection: `tests/unit/architecture/test_bnd03_tier0_upward_edges_gate.py` carries the `gate` marker, so
the manual full unit gate (`unit-tests.yml`, `-m "gate and not no_ci"`) selects it. The enterprise audit check manifest
does not list it in its `FREEZE` mode (`ENT-A-BND-03` runs `check_agents_no_tier3_imports.py`). Adding it changes the
manifest digest and belongs to the reserved IIAC re-promotion (see EC-12).

Remaining blockers (15 of the 22, counting A5-008):

| Finding (`EQOA-`) | Missing | Owner |
|---|---|---|
| A1-020 | roadmap row and ledger text (file excluded by M-003); the `PDC_INDEX.md` table already shows P8/P9 | Roadmap owner (Operator) |
| A2-014 | roadmap ledger status text (excluded file) | ARCH-FREEZE |
| A2-015 | preserved audit records that the claims cite | ARCH-FREEZE |
| A2-026 | audit artefacts and delegation record that are not in the repository | QUAL-X / SKILL-X / TOOL-LIFE-X |
| A2-029 | named auditor and independence basis for EBH-6 | EBH-6 owner / Operator |
| A2-032 | operator decision register text (excluded ARCH-FREEZE file) | ARCH-FREEZE |
| A3-001 | FRZ checklist hygiene | Operator |
| A3-002 | FRZ acceptance matrix refresh (excluded file) | ARCH-FREEZE |
| A5-005 | ADR3 ledger SHAs; they live only in the excluded completion roadmap | Roadmap owner (Operator) |
| A5-008 | independent audit; BND-03 gate entry in the audit manifest `FREEZE` selection | independent auditor; IIAC (Operator) |
| A7-002 | closed-world gap register currency (excluded file) | ARCH-FREEZE |
| A7-020 | two TRACE-X roadmap rows (excluded file) | Roadmap owner (Operator) |
| A7-033, A7-034, A7-035 | register owners, severities and stale currency (EC-14 triage, not changed here) | EC-14 / Operator |

## EC-09: reserved decisions (79) and formal-gate requalifications (7)

Owner decision required (prefix `EQOA-`): A0-001, A0-002, A0-003, A0-004, A0-005, A0-006, A0-007, A1-011, A1-017, A1-018, A2-001, A2-002, A2-004, A2-008, A2-017, A2-020, A2-022, A2-034, A2-037, A2-038, A2-040, A2-041, A2-042, A2-048, A2-050, A3-007, A3-008, A3-010, A3-014, A3-016, A3-021, A3-022, A3-025, A3-026, A4-002, A4-003, A4-004, A4-009, A4-011, A4-012, A4-013, A4-016, A4-017, A4-019, A4-024, A4-030, A4-032, A4-035, A4-036, A4-043, A4-046, A5-001, A5-006, A5-009, A6-001, A6-002, A6-006, A7-005, A7-008, A7-010, A7-014, A7-015, A7-017, A7-018, A7-019, A7-023, A7-025, A7-027, A7-029, A7-036, A8-002, A8-003, A8-004, A8-012, A8-013, A8-014, A8-017, A8-021, A8-022.

Requalification bound to a formal gate: A0-008, A2-035, A3-012, A3-013, A3-030, A5-007, A5-011.

## EC-12: blocked (mapping met, pin not met)

Checked on `20702f534`: all 91 manifest checks map at family level, strict mode refuses an unattributed check and a
certifying run blocks on it (`test_wd_frz_family_attribution.py`, `test_frz_coverage_matrix_complete.py`: 17 passed).
No code residue found.

- The manifest digest (`81c2635e...`) differs from the pin in `ENTERPRISE_AUDIT_BASELINE.json` (`0fe966e4...`).
  Re-promotion needs the reserved IIAC step (Operator).
- The roadmap row says 85 checks, the manifest holds 91; no independent audit verdict exists (independent auditor).

## EC-23: blocked

It requires EC-01..22, EC-24 and EC-25. EC-09 and EC-12 are not met for the reasons above.
