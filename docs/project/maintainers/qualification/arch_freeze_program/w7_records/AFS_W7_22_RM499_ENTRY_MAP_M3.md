# AFS-W7-22: ARCH-FREEZE entry condition map at M3 (AFS-W7-22-P450)

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (AFS-W7-22, :1327-1335).

## Nature and basis

- Recorder's map. It rules on nothing, records no ENTRY, promotes no row and closes no stage. An independent auditor judges it.
- Replaces [`RM499_ENTRY_MAP.md`](../RM499_ENTRY_MAP.md) (base `332c5217c`), which stays as history.
- M3 = `af686cd497310f2133eae49caac86428a2a77546`. Records were read at HEAD `ec3fc98e59`.
- Paths: `Q` = `docs/project/maintainers/qualification`; `AFP` = `Q/arch_freeze_program`; `W7` = `AFP/w7_records`; `W6-13` = `AFP/w6_audits/AFS_W6_13_PREDECESSOR_CLOSURE_TABLE.md`; `Spec` = the specification above; `OD-109` = `AFP/operator_decisions/OD-AF-109-M3-PACKAGE-EIGHT-POINTS-AF686CD4-2026-12-30.md`; `OD-112` = the `OD-AF-112` record in the same folder; `Carry` = `W7/AFS_W7_05_M3_G9_ROW_CARRY_RECORD.md`; `Final`/`Second` = `W7/AFS_W7_05_FINAL_ROW_RULINGS_M3.md` / `W7/AFS_W7_05_SECOND_ROW_RULINGS_M3.md`; `W7-02`/`W7-03`/`W7-04` = `W7/AFS_W7_02_FREEZE_CERTIFYING_RUN_RECORD.md` / `W7/AFS_W7_03_ECAP_2C_M3_AF686CD4_RECORD.md` / `W7/AFS_W7_04_PT_VBN_M3_AF686CD4_EQUIVALENCE_RECORD.md`; `Checklist` = `Q/PLATFORM_ENTERPRISE_FREEZE_ACCEPTANCE_CHECKLIST.md`.

## Source row at M3

`docs/project/maintainers/plans/PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md`, line 596 at M3 (line 499 at `332c5217c`). `git diff --stat af686cd4 HEAD` reports no change to the roadmap file, so the row at HEAD is identical. The Path B predecessor row is line 269.

```text
| **ARCH-FREEZE** | Architecture Freeze Certification | **Provider-neutral platform architecture freeze** (Dimension **A**; §1.2, §2.0.3) after **`MCP-SERVER-X` = CLOSED** and **`PDC-X` = CLOSED** (requires **`EBH-7`**, **`EVOL-X`**, **`ENT-AUDIT-X` = CLOSED**, **`MCP-SERVER-X` = CLOSED**, and **`PDC-X` = CLOSED**). **Not** unrestricted production readiness or live provider qualification. Governed by [Platform Enterprise Freeze Acceptance Checklist](../qualification/PLATFORM_ENTERPRISE_FREEZE_ACCEPTANCE_CHECKLIST.md) (architecture-scoped criteria). **`ARCH-FREEZE` cannot close while any applicable `FRZ-TEN-*` criterion remains `OPEN` or `BLOCKED`.** Allowed final tenant criterion states: `PASS` or `N/A — WITH EVIDENCE` only. **Mechanical entry requirements (all must hold; `N/A` only with evidence):** mandatory roadmap `OPEN` = 0 and `BLOCKED` = 0 **except** **`PROD-Q`** may remain **`OPEN`/`BLOCKED` solely for the live-integration qualification slice** (§2.0.3); `INTELLIGENCE-X` is not a mandatory stage for this quantifier; freeze checklist **architecture-scoped** criteria: `OPEN` = 0 and `BLOCKED` = 0 (**live-scoped** `FRZ-PRD-*` and live portions of **`FRZ-SEC-04`** per checklist Path B table may remain **`OPEN`** — acceptance owner **`PROD-Q`** live gate); unresolved architecture debt inside frozen scope = 0; unresolved Harness invariant = 0; unresolved Top-Tier frozen-scope gap = 0; failing mandatory architecture gate = 0; docs/code semantic discrepancy = 0; unversioned frozen public contract = 0; unclassified compatibility seam = 0; **mandatory vendor/backend evidence artifacts accepted on current HEAD** (`VENDOR_BACKEND_DEPENDENCY_INVENTORY`, `CORE_HARDCODING_FINDINGS_REGISTER`, `CROSS_LAYER_REPLACEABILITY_MATRIX`, `ALLOWED_FIXED_SUBSTRATE_DECISIONS`, `VENDOR_SELECTION_REACHABILITY_EVIDENCE`, `ALTERNATIVE_BACKEND_BEHAVIORAL_PROOF`, `CURRENT_HEAD_VENDOR_NEUTRALITY_AUDIT` per [evidence spec](../qualification/VENDOR_BACKEND_NEUTRALITY_AND_REPLACEABILITY_EVIDENCE.md)); **`in-scope PROHIBITED-* vendor hardcoding unresolved` = 0**; **`promised extensibility without RPL qualification` = 0**; **`SKILL-X` = CLOSED** (independent exact-SHA evidence; scope per §3.0.4); **`TOOL-LIFE-X` = CLOSED** (independent exact-SHA evidence; lifecycle scope per §3.0.5); **`DIST-SCALE-X` = CLOSED** (independent exact-SHA evidence; certified capacity/failure envelopes documented per §3.0.6); **`DUP-X` = CLOSED**; **`ROADMAP-REPLAY-X` = CLOSED**; **`EBH-7` = CLOSED**; **`EVOL-X` = CLOSED**; **`reopened historical stages` = 0**; **`unresolved replay findings` = 0**; **`ENT-AUDIT-X` independently CLOSED**; **`MCP-SERVER-X` independently CLOSED**; **`PDC-X` independently CLOSED**; **exact-freeze-SHA enterprise audit:** enterprise audit completed = yes; audit internal failure = 0; new enterprise violations = 0; unclassified findings = 0; expired debt = 0; unresolved enterprise BLOCKER findings = 0; **enterprise audit baseline SHA recorded** (reference for post-freeze scenario development). **Enterprise / data-intensive production readiness must not be claimed without `DIST-SCALE-X` = CLOSED.** A complete **architecture-scoped** freeze checklist additionally requires explicit resolution of **data lifecycle/security responsibilities**, **capacity/overload/resource boundedness**, **backup/restore responsibility** and **production operability** via applicable **architecture-scoped** `FRZ-SEC-*`, `FRZ-REL-*`, `FRZ-REC-*`, and non-live-scoped subsets of `FRZ-PRD-*` and **`FRZ-TEN-*`** — **live-scoped** `FRZ-PRD-*` remain **`OPEN`** until **`PROD-Q`** live slice closure (not a waiver). Additionally: canonical contract/layer/ownership/composition manifests frozen; mandatory qualification suite green; non-blocking debt register frozen; post-freeze change policy (ADR + architecture review + freeze exception + targeted recertification + scenario-wave drift audit per §3.1). **Next stages after closure:** **`SCENARIO-FACTORY-X`** (first product priority, §3.0.7b), and **`SEF-X`** ∥ **`SCENARIO-READINESS-X`** in parallel (Option 3 — OD-SEF-02; §3.0.7a). There is **no** default READINESS ← SEF-X and **no** READINESS ← SFX dependency. | **[ ] FINAL / MANDATORY** |
```

Changes against the `332c5217c` text:

| Change | Effect on the condition list |
|---|---|
| `INTELLIGENCE-X is not a mandatory stage for this quantifier` added | M01 reworded; no condition added. |
| Duplicate clause `architecture debt inside frozen scope = 0` removed | M03 unchanged; now printed once (old observation O-3 no longer applies). |

No condition is added or removed. The 46 ids of the old map are kept (M10.A is the old map's annex row, not roadmap text).

## Status vocabulary

`EVIDENCED AT M3`; `EVIDENCED WITH DECLARED RESIDUAL (<OD id, point>)`; `NOT EVIDENCED AT M3`; `W8 SCOPE`. Condition texts are shortened from the row quoted above, which governs.

## Conditions

| Id | Condition | Evidence at M3 | Status |
|---|---|---|---|
| P1 | After `MCP-SERVER-X` and `PDC-X` CLOSED (requires `EBH-7`, `EVOL-X`, `ENT-AUDIT-X`, `MCP-SERVER-X`, `PDC-X` CLOSED) | W6-13:61, :126-129 | EVIDENCED WITH DECLARED RESIDUAL (OD-AF-109 point 4, point 5) |
| P2 | No applicable `FRZ-TEN-*` criterion `OPEN` or `BLOCKED` | Carry:346-357; Checklist:333-344; counters TEN 12 PASS | EVIDENCED AT M3 |
| M01 | Mandatory roadmap `OPEN` = 0 and `BLOCKED` = 0 except the `PROD-Q` live slice; `INTELLIGENCE-X` not mandatory (reworded) | Missing: no M3-bound record counts or classifies the mandatory roadmap rows. W6-13 covers only the named predecessors. Roadmap at M3 keeps unchecked rows, for example :486 (SCHED-01, ready for audit), :496 and :505 (`TRACE-X` residuals, ready for audit); `PROD-Q` :581 is excepted | NOT EVIDENCED AT M3 |
| M02 | Checklist architecture-scoped criteria: `OPEN` = 0, `BLOCKED` = 0 (live-scoped parts may stay `OPEN`) | Missing: the A sub-row status cells of the X-1 parents still read `OPEN` (Checklist:85-97), while Checklist:74 and Spec:60 require `PASS` or `N/A`; `W7/AFS_W7_21_PROMOTION_MAP_M3.md`:121 leaves them unchanged. M3 verdicts on the A parts exist but are not applied: SEC-01, REL-08, REL-10, PRD-11 STANDS (Carry); REG-08, SEC-04, SEC-09, REL-09, PRD-03, PRD-08 CLOSED (Final:18); PRD-12 CLOSED (Second:26); REL-03, REL-05, REL-11 (Final:28) and PRD-04 (Second:33) residual under OD-AF-107. Parent rows: see the counters section | NOT EVIDENCED AT M3 |
| M03 | Unresolved architecture debt in frozen scope = 0 | `W7/AFS_W7_21_PROMOTION_MAP_M3.md`:88-92, :101-107; `W7/AFS_W7_05_SEVENTH_ROW_RULINGS_M3.md`:11; OD-109:41, :43. DEBT-02 stays `OPEN` as an X-1 exclusion | EVIDENCED WITH DECLARED RESIDUAL (OD-AF-109 point 8.1, point 8.3) |
| M04 | Unresolved Harness invariant = 0 (read through `FRZ-HRN-01`, INV-1..INV-34; the roadmap defines no counter) | Final:18 (HRN-01 CLOSED); Checklist:290 | EVIDENCED AT M3 |
| M05 | Unresolved Top-Tier frozen-scope gap = 0 (read through `FRZ-HRN-02` and `-08`) | OD-109:42 (HRN-08); OD-112:33 (HRN-02); `W7/AFS_W7_05_SEVENTH_ROW_RULINGS_M3.md`:35-38 | EVIDENCED WITH DECLARED RESIDUAL (OD-AF-109 point 8.2; OD-AF-112 point 1) |
| M06 | Failing mandatory architecture gate = 0 | W7-02:235, :237-244 (limits :259) | EVIDENCED AT M3 |
| M07 | Docs/code semantic discrepancy = 0 | `W7/AFS_W7_21_PROMOTION_MAP_M3.md`:83-87; OD-112:35; OD-109:41 (DOC-06 `OPEN` as an X-1 exclusion) | EVIDENCED WITH DECLARED RESIDUAL (OD-AF-112 point 3; OD-AF-109 point 8.1) |
| M08 | Unversioned frozen public contract = 0 | Missing: no M3-bound record states this count. Nearest: residual verdicts on CMP-01..08 (Second) and CTR-04; the "public stable noncompliant 0" value in Checklist:210 is bound to a historical SHA | NOT EVIDENCED AT M3 |
| M09 | Unclassified compatibility seam = 0 | Carry:38, :319 (seam inventory gate OK, 169 listed entries with owners); Checklist:216 | EVIDENCED AT M3 |
| M10.1 | `VENDOR_BACKEND_DEPENDENCY_INVENTORY` accepted | W7-04:40 (by equivalence) | EVIDENCED AT M3 |
| M10.2 | `CORE_HARDCODING_FINDINGS_REGISTER` accepted | W7-04:41, limit :54 | EVIDENCED AT M3 |
| M10.3 | `CROSS_LAYER_REPLACEABILITY_MATRIX` accepted | W7-04:42 | EVIDENCED AT M3 |
| M10.4 | `ALLOWED_FIXED_SUBSTRATE_DECISIONS` accepted | W7-04:43 (scoped) | EVIDENCED WITH DECLARED RESIDUAL (OD-AF-26 R1, R2, R5) |
| M10.5 | `VENDOR_SELECTION_REACHABILITY_EVIDENCE` accepted | W7-04:44 | EVIDENCED AT M3 |
| M10.6 | `ALTERNATIVE_BACKEND_BEHAVIORAL_PROOF` accepted | W7-04:45 | EVIDENCED AT M3 |
| M10.7 | `CURRENT_HEAD_VENDOR_NEUTRALITY_AUDIT` accepted | W7-04:46, :50 | EVIDENCED AT M3 |
| M10.A | SQLite annex (map annex row) | W7-04:48 (scoped) | EVIDENCED WITH DECLARED RESIDUAL (OD-AF-26 R1, R4) |
| M11 | In-scope `PROHIBITED-*` vendor hardcoding unresolved = 0 | W7-04:41; limit :54 (register and rulings, not absence of unregistered silent fallbacks) | EVIDENCED AT M3 |
| M12 | Promised extensibility without RPL qualification = 0 | W7-04:42, :45; Carry:182-185; `W7/AFS_W7_21_PROMOTION_MAP_M3.md`:46-49 | EVIDENCED AT M3 |
| M13 | `SKILL-X` = CLOSED | W6-13:122 | EVIDENCED AT M3 |
| M14 | `TOOL-LIFE-X` = CLOSED | W6-13:123 | EVIDENCED AT M3 |
| M15 | `DIST-SCALE-X` = CLOSED | W6-13:124; OD-109:38 (no-database envelope) | EVIDENCED WITH DECLARED RESIDUAL (OD-AF-109 point 6) |
| M16 | `DUP-X` = CLOSED | W6-13:81, :131 | EVIDENCED AT M3 |
| M17 | `ROADMAP-REPLAY-X` = CLOSED | W6-13:147; Final:63-67; OD-109:35 | EVIDENCED WITH DECLARED RESIDUAL (OD-AF-109 point 3) |
| M18 | `EBH-7` = CLOSED | W6-13:61, :131 | EVIDENCED AT M3 |
| M19 | `EVOL-X` = CLOSED | W6-13:126 | EVIDENCED AT M3 |
| M20 | Reopened historical stages = 0 | W6-13:136, :147 (run `52265229407`) | EVIDENCED AT M3 |
| M21 | Unresolved replay findings = 0 | W6-13:136, :147; OD-109:35 (rows 12, 52, 53). DF-285 stays open and no cited decision covers it (Final:67) | EVIDENCED WITH DECLARED RESIDUAL (OD-AF-109 point 3) |
| M22 | `ENT-AUDIT-X` independently CLOSED | W6-13:127; OD-109:37 (waiver) | EVIDENCED WITH DECLARED RESIDUAL (OD-AF-109 point 5) |
| M23 | `MCP-SERVER-X` independently CLOSED | W6-13:128 | EVIDENCED AT M3 |
| M24 | `PDC-X` independently CLOSED | W6-13:129; OD-109:36 | EVIDENCED WITH DECLARED RESIDUAL (OD-AF-109 point 4) |
| M25a | Exact-freeze-SHA enterprise audit completed = yes | W7-03:61, :69-70; Carry:334 | EVIDENCED AT M3 |
| M25b | Audit internal failure = 0 | W7-03:69-70 | EVIDENCED AT M3 |
| M25c | New enterprise violations = 0 | W7-03:69-70 | EVIDENCED AT M3 |
| M25d | Unclassified findings = 0 | W7-03:36, :69-70 | EVIDENCED AT M3 |
| M25e | Expired debt = 0 | W7-03:36; limit :80-82 (not taken from the debt register) | EVIDENCED AT M3 |
| M25f | Unresolved enterprise BLOCKER findings = 0 | W7-03:36 | EVIDENCED AT M3 |
| M26 | Enterprise audit baseline SHA recorded | Missing: no M3-bound accepted baseline SHA. `Q/ARCH_FREEZE_SHA_LADDER.md`:18 holds the earlier `480550d8`; `AFP/AFS_W5_11_PRE_FREEZE_BASELINE_RECORD.md`:74, :89 leave `ACCEPTED_BASELINE_SHA` pending. The separate post-freeze baseline is AFS-W8-02 (Spec:1364-1370); the roadmap text does not say it means that one | NOT EVIDENCED AT M3 |
| M27 | Explicit resolution of data lifecycle/security, capacity/overload, backup/restore and operability through the applicable architecture-scoped SEC, REL, REC, PRD and TEN rows | Parent rows: counters section; TEN and REC all PASS. Missing: the same X-1 A sub-row cells as M02 (Checklist:85-97 read `OPEN`) | NOT EVIDENCED AT M3 |
| M28 | Contract, layer, ownership and composition manifests frozen | `W7/AFS_W7_21_PROMOTION_MAP_M3.md`:95-98; Carry:38 (manifest drift OK); OD-109:44 (FRZ-08: EX-L-04, EX-L-14) | EVIDENCED WITH DECLARED RESIDUAL (OD-AF-109 point 8.4) |
| M29 | Mandatory qualification suite green | `W7/AFS_W7_05_FOURTH_ROW_RULINGS_M3.md`:13 (FRZ-03 CLOSED); `W7/AFS_W7_05_FINAL_CERT_RUN_RESULTS_M3.md`; known reds tolerated by OD-AF-107, OD-AF-111 point 2 and OD-AF-112 point 6 | EVIDENCED WITH DECLARED RESIDUAL (OD-AF-111 point 2; OD-AF-107) |
| M30 | Non-blocking debt register frozen (`FRZ-FRZ-09`) | Spec:106 places FRZ-FRZ-09 in the W8 set | W8 SCOPE |
| M31 | Post-freeze change policy (`FRZ-FRZ-10`) | Spec:106, :1354-1362 (AFS-W8-01 verifies). Activation: `Q/AFS_W5_07_PFP_ACTIVATION_RECORD.md`:5 (not M3-bound, claims no verification) | W8 SCOPE |
| PB1 | Path B predecessor (roadmap :269): mandatory stages CLOSED except the `PROD-Q` live slice; architecture-scoped criteria `PASS` or `N/A` | Restates M01 and M02; both are not evidenced | NOT EVIDENCED AT M3 |

## Counters

`uv run python -m scripts.governance.arch_freeze_counters --expect entry` (read-only, HEAD `ec3fc98e59`, exit 1): 225 rows; PASS 200, N/A — WITH EVIDENCE 1, OPEN 24, BLOCKED 0; malformed none. Violations, exactly two: `FRZ-DEBT-02 is OPEN outside the sets allowed at entry`, `FRZ-DOC-06 is OPEN outside the sets allowed at entry`. Both rows are covered by the X-1 exclusions of OD-AF-82 point 2 / OD-AF-109 point 8.1, which the script's fixed list does not know. The script is unchanged because its test pins the list to specification Appendix A.

## Summary

| Status | Count |
|---|---|
| EVIDENCED AT M3 | 25 |
| EVIDENCED WITH DECLARED RESIDUAL | 13 |
| NOT EVIDENCED AT M3 | 6 |
| W8 SCOPE | 2 |
| Total | 46 |

NOT EVIDENCED AT M3:

- M01: an M3-bound count of mandatory roadmap `OPEN`/`BLOCKED` rows.
- M02: the X-1 A sub-row statuses in the checklist.
- M08: an M3-bound count of unversioned frozen public contracts.
- M26: an M3-bound accepted enterprise audit baseline SHA.
- M27: the same X-1 A sub-row statuses as M02.
- PB1: follows M01 and M02.
