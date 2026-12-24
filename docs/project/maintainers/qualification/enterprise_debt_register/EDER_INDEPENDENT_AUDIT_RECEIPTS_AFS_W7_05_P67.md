# EDER independent re-check receipts - AFS-W7-05-P67

| Field | Value |
|---|---|
| Date | 2026-12-24 |
| Audited SHA | `cf15435d16a1d091b5390cdfd249f1e3aad565c8` (head of `origin/afs-w7-05-eder-ready-g6`) |
| Scope | EDER-D-0403, EDER-D-0449, EDER-D-0450 (the three rows with verdict FAIL in the AFS-W7-05-P64 receipts) |
| Specification | `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` |
| Independence | Independent auditor (`agent-env/rules/intergrax-independent-audit.md`); the same auditor as AFS-W7-05-P64; authored none of the repairs re-checked here (commit `cf15435d16`, AFS-W7-05-P65, another session) |

Path abbreviations: `Q` = `docs/project/maintainers/qualification`; `REG` = `Q/enterprise_debt_register/register.jsonl`; `RM` = `docs/project/maintainers/plans/PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md`; `INV` = `Q/QUAL_X_ENTERPRISE_QUALIFICATION_BASELINE_AND_GATE_INVENTORY.md`; `DEC` = `Q/CERT_CAMPAIGN_DELEGATED_DECISIONS_2026-11-07.md`; `AR` = `Q/enterprise_campaign/ECS-S4-02/AUDIT_REPORT.md`; `CHAOS` = `scripts/maintenance/check_architecture_boundary_chaos.py`.

## Method

Reading only, at the audited SHA; no test, pyright or script run. Every part of each literal `closure_condition` was checked again, not only the part that failed before. Line numbers cited inside a condition have moved; rows and paragraphs were located by content. The repair was compared with `a804d6593af265adb1da876f7bfa9343d6b3f91d` (`git diff`, the development base of the audited head). A missing or uncertain fact is not PASS.

What the repair range changed (`git diff --numstat a804d6593a cf15435d16`):

| File | Change | Effect on the three rows |
|---|---|---|
| RM | 1 line (RM:337): one "Annotation" passage appended; the earlier text of the paragraph is unchanged | D-0449, D-0450 |
| INV | 1 line (INV:3): one sentence added; the other text is unchanged | D-0403 |
| REG | 3 rows: EDER-D-0081 (REG:320), EDER-D-0237 (REG:476), EDER-D-0376 (REG:615) | none; REG:642, REG:688, REG:689 are unchanged |
| `Q/enterprise_debt_register/partial_inventory.jsonl` | 1 line added (EDER-D-0081) | none |
| P64 receipts file | added | none |

No roadmap status cell, checkbox or other roadmap row changed, and no inventory status line changed. The three REG rows that did change carry new lifecycle and audit fields citing the P64 receipts; applying those is not the subject of this file and is not verified here.

## Summary

| Row | P64 verdict | P67 verdict |
|---|---|---|
| EDER-D-0403 | FAIL | PASS |
| EDER-D-0449 | FAIL | PASS |
| EDER-D-0450 | FAIL | PASS |

Totals: PASS 3, FAIL 0, NOT DETERMINABLE 0.

## EDER-D-0403

Closure condition (REG:642): "Reviewer confirms the erratum (F-00, F-02, F-03; F-01 acknowledged) on RM:580 and inventory :3 and that the repaired chaos script resolves child paths (resolve_script, :30); a recorded run of the repaired script is attached or the row says none exists."

| # | Check | Where | Found | Result |
|---|---|---|---|---|
| 1 | Erratum F-00, F-02, F-03 and "F-01 acknowledged" on the QUAL-X-P0 roadmap row (RM:580 in the condition) | RM:582 | Status cell: "erratum F-00 / F-02 / F-03, F-01 acknowledged; no FRZ promotion" | met |
| 2 | Erratum F-00, F-02, F-03 on the inventory | INV:3 | "Erratum: Q01/Q03 gates red at a70b68cf9 (F-00); chaos script non-functional (F-02); Q03 path is ... (F-03)." | met |
| 3 | F-01 acknowledged on the inventory | INV:3 | "Erratum F-01 is acknowledged (added 2026-12-24, AFS-W7-05-P65; source: ... line 89, OD-QUALXP0-VERIFIED-2026-11-07: ...)" | met |
| 4 | The added sentence is true against its source | DEC:85, DEC:89 | DEC:85 is the decision id `OD-QUALXP0-VERIFIED-2026-11-07`; DEC:89 reads "Acknowledged: F-01 (P0's own gate "independent audit before P1" was bypassed; not retroactively repairable)." The quotation in INV:3 matches it word for word | met |
| 5 | The added sentence claims no more than the source | DEC:88, DEC:89, DEC:97 | It claims acknowledgement only, not acceptance, waiver or repair (DEC:97: "acknowledged and not waived") | met |
| 6 | The repaired script resolves child paths | CHAOS:16, CHAOS:30 | `from script_paths import resolve_script`; `script_path = str(resolve_script(script))` | met |
| 7 | A recorded run of the repaired script is attached | `Q/enterprise_debt_register/evidence/EDER_D0403_BOUNDARY_CHAOS_c153ffcd.log:1-8` | Command, SHA `c153ffcd6dfe9a598ae2f860dc5200fa8ec85179`, "exit code: 0", check output; file sha256 `1f1b6da906b980541e585078084aebef8f551ac7c7666149f6b675b29049bd9e`; the repair `4a2cc5466f` is an ancestor of that SHA, that SHA is an ancestor of the audited SHA, and CHAOS has no diff between them | met |

Observations, not parts of the condition:

- DEC lists F-01 under "Acknowledged:" (DEC:89), separately from "Erratum accepted:" (DEC:88: F-00, F-02, F-03). INV:3 calls it "Erratum F-01"; the closure condition itself groups it the same way ("the erratum (...; F-01 acknowledged)").
- INV:3 still says "see roadmap L479"; the QUAL-X-P0 row is at RM:582. This pointer is older than the repair.
- The row's `closure_evidence` (REG:642) describes INV:3 as recording "F-00/F-02/F-03 and deferred F-04" and does not mention F-01 on INV; its `independent_audit_ref` still points to an earlier receipt with verdict FAIL; `lifecycle_state` is `TRIAGED`.

**EDER-D-0403 receipt: PASS.** The erratum with "F-01 acknowledged" is on both RM:582 and INV:3, the script resolves child paths and a recorded run with exit 0 is attached.

## EDER-D-0449

Closure condition (REG:688): "RM L494 and L335 cite the ECS-S4-02 audit result (ACCEPTED @ a3ca48420) and the row status follows the status grammar."

At the condition's basis SHA `ef4d216c00`, L494 is the roadmap table row TRACE-X-P5-R2-P3-R1-R1-R1-R1-R1-R1-R1 (now RM:496) and L335 is the EQOA-A1-010 paragraph (now RM:337).

| # | Check | Where | Found | Result |
|---|---|---|---|---|
| 1 | The table row cites the ECS-S4-02 result | RM:496 | "ECS-S4-02 `AUDIT_REPORT.md` L96 verdict **ACCEPTED** @ `a3ca48420`" | met |
| 2 | The EQOA-A1-010 paragraph cites the ECS-S4-02 result | RM:337 | "`ECS-S4-02 AUDIT_REPORT.md` L96 gives **TRACE-X-P5-R2-P3-R1-R1-R1-R1-R1-R1-R1** the verdict **ACCEPTED** @ `a3ca48420`" | met |
| 3 | The citation is true and claims no more than the source | AR:96, AR:8 | Row A: "ACCEPTED", "justified no-action / supersession by P3-R2 and P3-R2-R1", revision `a3ca48420`; audited revision `a3ca484201a870039925a07d756c21c3fc34400a`, an ancestor of the audited SHA | met |
| 4 | The row status follows the status grammar | RM:306, RM:496 | "[ ] OPEN RESIDUAL — READY FOR AUDIT" with a parenthetical note; RM:306 lists `OPEN RESIDUAL — READY FOR AUDIT` among the markers that always carry `[ ]`; the status cell is unchanged by the repair | met |

**EDER-D-0449 receipt: PASS.** Both places cite ACCEPTED @ `a3ca48420` from ECS-S4-02 and the row status follows the grammar.

## EDER-D-0450

Closure condition (REG:689): "RM L503 and L335 cite the ECS-S4-02 verdict (PASS_SCOPED @ a3ca48420) and the Redis-variant limitation stays a stated condition."

At the condition's basis SHA, L503 is the roadmap table row TRACE-X-P5-R2-P4-R1-R1-R1-R1-R1-R1 (now RM:505).

| # | Check | Where | Found | Result |
|---|---|---|---|---|
| 1 | The table row cites the ECS-S4-02 verdict | RM:505 | "ECS-S4-02 `AUDIT_REPORT.md` L97 verdict **ACCEPTED SCOPED (PASS_SCOPED)** @ `a3ca48420`" | met |
| 2 | The EQOA-A1-010 paragraph cites the verdict and attributes it to ECS-S4-02 | RM:337 | "L97 gives **TRACE-X-P5-R2-P4-R1-R1-R1-R1-R1-R1** **ACCEPTED SCOPED (PASS_SCOPED)** @ `a3ca48420`" | met |
| 3 | The Redis-variant limitation stays a stated condition | RM:505, RM:337 | "Redis variants blocked on environment" in both; RM:337 adds "the Redis-variant limitation stays a condition" and "MEDIUM finding B-F1" | met |
| 4 | The citation is true and claims no more than the source | AR:97, AR:85, AR:89 | Row B: "ACCEPTED SCOPED (PASS_SCOPED)", "completed requalification; Redis variants blocked on environment", "MEDIUM (B-F1), LOW (B-F2, B-F3)", `a3ca48420`; AR:85 and AR:89 keep the Redis variants unverified. RM:337 keeps the SCOPED qualifier and states the limitation | met |

**EDER-D-0450 receipt: PASS.** Both places cite PASS_SCOPED @ `a3ca48420` from ECS-S4-02 and keep the Redis-variant limitation.

## Register facts for EDER-D-0449 and EDER-D-0450

Stated for the record; this file instructs nobody.

- Both rows are `CLOSED` / `CLOSED_VERIFIED` at the audited SHA, with no `independent_audit_ref` field (`needs_independent_audit` is "no"), `closed_at_sha` `3e1a49f3fe56c0a48ad836ee10ca61341123e85a` (REG:688, REG:689).
- D-0449 `closure_evidence`: "RM:496 cites the ... L96 verdict ACCEPTED @ a3ca48420; :337 keeps the row status per grammar." Both statements agree with what was verified, but the text does not say that RM:337 cites ECS-S4-02.
- D-0450 `closure_evidence`: "RM:505 cites the ECS-S4-02 verdict @ a3ca48420; Redis-variant limitation stays a stated condition." Both statements agree with what was verified, but the text does not mention RM:337.
- At `closed_at_sha`, the EQOA-A1-010 paragraph (RM:337 there too) contained neither "ECS-S4-02" nor "a3ca48420". The part of each condition that concerns this paragraph is met at the audited SHA, not at the recorded closing SHA.

## What this file does not claim

- It sets no register state, closes or reopens no row, and accepts neither AFS-W2-03 nor any stage.
- It re-checks no other row, and not the application of the P64 receipts to EDER-D-0081, EDER-D-0237 or EDER-D-0376.
- It re-runs no test or script; the recorded run for D-0403 was read, not repeated.
- It does not certify TRACE-X or QUAL-X-P0 and does not judge whether the ECS-S4-02 verdicts are correct, only that they are cited as written.
