# AFS-W7-22: ARCH-FREEZE entry condition map at M3 (AFS-W7-22-P450)

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (AFS-W7-22, :1327-1335).

## Nature and basis

- Recorder's map. It rules on nothing, records no ENTRY, promotes no row and closes no stage. An independent auditor judges it.
- Replaces [`RM499_ENTRY_MAP.md`](../RM499_ENTRY_MAP.md) (base `332c5217c`), which stays as history.
- M3 = `af686cd497310f2133eae49caac86428a2a77546`. Records were read at HEAD `ec3fc98e59`.
- First L499 check: NOT PASS, [`AFS_W7_22_L499_CHECK_FIRST_VERDICT_M3.md`](AFS_W7_22_L499_CHECK_FIRST_VERDICT_M3.md). The corrections that need no Operator decision are applied below (addendum A4, AFS-W7-22-P454, read at `b05b56dc9f`).
- Update (AFS-W7-22-P455): OD-AF-114 is applied to rows M01, M08, M10.4, M10.A and M21 and to the counts.
- Second L499 check: NOT PASS with one refusal (M04), [`AFS_W7_22_L499_CHECK_SECOND_VERDICT_M3.md`](AFS_W7_22_L499_CHECK_SECOND_VERDICT_M3.md). Update (AFS-W7-22-P457): OD-AF-115 is applied to row M04 and to the counts.
- Update (AFS-W7-22-P459): OD-AF-116 is applied, and rows whose label hid a declared limit now name it; see the update at the end.
- L499 check: third check PASS (1 CONFIRMED, 42 CONFIRMED-WITH-RESIDUAL, 3 W8 scope, 0 refused), [`AFS_W7_22_L499_CHECK_THIRD_VERDICT_M3.md`](AFS_W7_22_L499_CHECK_THIRD_VERDICT_M3.md), read at `daad0178b3`. Advisory; not a G6 pass and not ENTRY.
- Status: **ENTRY recorded** for M3 by the Operator on 2026-12-31 (AFS-W7-22-P462), [`AFS_W7_22_ENTRY_RECORD_M3.md`](AFS_W7_22_ENTRY_RECORD_M3.md). Statements below that ENTRY is not recorded or not given describe the time of their writing.
- Paths: `Q` = `docs/project/maintainers/qualification`; `AFP` = `Q/arch_freeze_program`; `W7` = `AFP/w7_records`; `W6-13` = `AFP/w6_audits/AFS_W6_13_PREDECESSOR_CLOSURE_TABLE.md`; `Spec` = the specification above; `OD-109` = `AFP/operator_decisions/OD-AF-109-M3-PACKAGE-EIGHT-POINTS-AF686CD4-2026-12-30.md`; `OD-112` = the `OD-AF-112` record in the same folder; `OD-113` = the `OD-AF-113` record in the same folder; `OD-AF-114` = the `OD-AF-114` record in the same folder; `Carry` = `W7/AFS_W7_05_M3_G9_ROW_CARRY_RECORD.md`; `Final`/`Second` = `W7/AFS_W7_05_FINAL_ROW_RULINGS_M3.md` / `W7/AFS_W7_05_SECOND_ROW_RULINGS_M3.md`; `W7-02`/`W7-03`/`W7-04` = `W7/AFS_W7_02_FREEZE_CERTIFYING_RUN_RECORD.md` / `W7/AFS_W7_03_ECAP_2C_M3_AF686CD4_RECORD.md` / `W7/AFS_W7_04_PT_VBN_M3_AF686CD4_EQUIVALENCE_RECORD.md`; `Checklist` = `Q/PLATFORM_ENTERPRISE_FREEZE_ACCEPTANCE_CHECKLIST.md`.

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
| P2 | No applicable `FRZ-TEN-*` criterion `OPEN` or `BLOCKED` | Carry:346-357; Checklist:335-346; counters TEN 12 PASS | EVIDENCED AT M3 |
| M01 | Mandatory roadmap `OPEN` = 0 and `BLOCKED` = 0 except the `PROD-Q` live slice; `INTELLIGENCE-X` not mandatory (reworded) | Count of the section 3 ledger at M3 (addendum A3): 167 rows; the only rows with `OPEN` or `BLOCKED` in the status outside the exceptions are :496 and :505, accepted as closed with declared residual (OD-113 point 3); PROD-Q :578, :579, :581 excepted, post-freeze rows outside the counter, :486 does not block (OD-113 point 4). :582 (`QUAL-X-P0`) is not `CLOSED` and does not block the counter (OD-AF-114 point 5) | EVIDENCED WITH DECLARED RESIDUAL (OD-AF-113 point 3, point 4; OD-AF-114 point 5) |
| M02 | Checklist architecture-scoped criteria: `OPEN` = 0, `BLOCKED` = 0 (live-scoped parts may stay `OPEN`) | A status cells of the 15 X-1 rows read `PASS`, four with declared residual (Checklist, per-row classification table; OD-113 point 2). Parent and B cells stay `OPEN` (live part); DEBT-02 and DOC-06 stay `OPEN` as X-1 exclusions: counters section | EVIDENCED WITH DECLARED RESIDUAL (OD-AF-113 point 2; OD-AF-107) |
| M03 | Unresolved architecture debt in frozen scope = 0 | `W7/AFS_W7_21_PROMOTION_MAP_M3.md`:88-92, :101-107; `W7/AFS_W7_05_SEVENTH_ROW_RULINGS_M3.md`:11; OD-109:41, :43. DEBT-02 stays `OPEN` as an X-1 exclusion | EVIDENCED WITH DECLARED RESIDUAL (OD-AF-109 point 8.1, point 8.3) |
| M04 | Unresolved Harness invariant = 0 (read through `FRZ-HRN-01`, INV-1..INV-34; the roadmap defines no counter) | Final:18 (HRN-01 CLOSED); Checklist:292 (row `FRZ-HRN-01`; its "M3 `026479a8`" is the earlier pin, not this M3). Three INV-27 no-answer paths have no test node at M3 (`W7/AFS_W7_D1_HARNESS_FINAL_RECORDS.md`:555, :637-639); probes on tree `c9eeb21e3a`, non-docs tree equal to M3: 13 + 17 + 5 passed (:595-603, :620-622; section 8 awaits independent confirmation); invariant limits not re-derived at M3 (:592). OD-AF-47 ruling 7 applies at M3 by OD-AF-115. All limits of the harness final records stand: :431-433 (INV-4 hash only; INV-15 no proof for every `register_*`; INV-17 single-round exception; INV-23 import statements and five prefixes; INV-27 three absence paths without a node; INV-30 two accepted controls), the partial 7.5 items (:435-455), rows B, J, Q (:542, :550, :557), the unread vector-store adapters (:582-583) and the errors and skips (:629-630). OD-AF-116 point 2 applies OD-AF-42 rulings 3-9, OD-AF-44 point 1 and OD-AF-29 R21g, R21h (R21h is a STATE-X ruling, see the OD-AF-116 notes); point 7 newly accepts INV-15, the INV-23 reach, the limits on rows B, J, Q, R and the unread adapters. The 13 + 17 + 5 probe result of section 8.6 (tree `c9eeb21e3a`, equal to M3 outside docs) still awaits independent confirmation | EVIDENCED WITH DECLARED RESIDUAL (OD-AF-115; OD-AF-116 point 2, point 7) |
| M05 | Unresolved Top-Tier frozen-scope gap = 0 (read through `FRZ-HRN-02` and `-08`) | OD-109:42 (HRN-08); OD-112:33 (HRN-02); `W7/AFS_W7_05_SEVENTH_ROW_RULINGS_M3.md`:35-38 | EVIDENCED WITH DECLARED RESIDUAL (OD-AF-109 point 8.2; OD-AF-112 point 1) |
| M06 | Failing mandatory architecture gate = 0 | W7-02:235, :237-244 (limits :259). Residual: a scoped equivalence, not one certifying run on one SHA; four reds are class OUT (W7-02 section 10.6) | EVIDENCED WITH DECLARED RESIDUAL (OD-AF-107) |
| M07 | Docs/code semantic discrepancy = 0 | `W7/AFS_W7_21_PROMOTION_MAP_M3.md`:83-87; OD-112:35; OD-109:41 (DOC-06 `OPEN` as an X-1 exclusion) | EVIDENCED WITH DECLARED RESIDUAL (OD-AF-112 point 3; OD-AF-109 point 8.1) |
| M08 | Unversioned frozen public contract = 0 | `tests/qualification/compat_x/test_compat_x_versioning_r1_gates.py`:58-60 (public stable missing version identity = 0, noncompliant = 0); JUnit of the M3 certifying run 52758776104: 32 of 32 nodes of that file passed; `check_contract_schema_versions.py` OK. Scope limit and reading points: addendum A1; gate set against the contract manifest: addendum A4. At M3 the Operator adopts the narrower reading: the gate covers only the registered `PUBLIC_STABLE` contracts; the rest of the frozen manifest, including the 7 `VERSION_REQUIRED_BUT_MISSING` surfaces left unrepaired, is a declared residual (OD-AF-114 point 4; DF-302). No versioning proof exists for most manifest contracts | EVIDENCED WITH DECLARED RESIDUAL (OD-AF-114 point 4) |
| M09 | Unclassified compatibility seam = 0 | Carry:38, :319 (seam inventory gate OK, 169 listed entries with owners); Checklist:218. Limits: the durable seam surfaces are kept by ratification, which ratifies no SHA and no verdict (OD-AF-60; OD-AF-63; OD-AF-35 O4, O7, O8), carried to M3 by OD-AF-116 point 3 | EVIDENCED WITH DECLARED RESIDUAL (OD-AF-116 point 3) |
| M10.1 | `VENDOR_BACKEND_DEPENDENCY_INVENTORY` accepted | W7-04:40. Limits: by equivalence, not a full audit (W7-04:10); the dependency comparison covers imports, two call names and four keyword names only (:57); auditor independence (:58) is accepted by OD-AF-116 point 6 | EVIDENCED WITH DECLARED RESIDUAL (limit declared by the record; no Operator decision cited; OD-AF-116 point 6 for auditor independence) |
| M10.2 | `CORE_HARDCODING_FINDINGS_REGISTER` accepted | W7-04:41, limit :54. Limits: by equivalence, not a full audit (W7-04:10); silent `LLMProfile.lab()` fallback outside the claim (OD-AF-26 R3, DF-055); multi-process SQLite use outside the claim and the L3-R8 cause not established (:54); the independence of the AI auditor is accepted by OD-AF-116 point 6 | EVIDENCED WITH DECLARED RESIDUAL (OD-AF-116 point 1, point 6) |
| M10.3 | `CROSS_LAYER_REPLACEABILITY_MATRIX` accepted | W7-04:42. Limits: by equivalence, not a full audit (W7-04:10); extensibility promise withdrawn for the two sites of OD-AF-26 R5; the independence of the AI auditor is accepted by OD-AF-116 point 6 | EVIDENCED WITH DECLARED RESIDUAL (OD-AF-116 point 1, point 6) |
| M10.4 | `ALLOWED_FIXED_SUBSTRATE_DECISIONS` accepted | W7-04:43 (scoped). Rests on OD-AF-26, which has no SHA clause; its scopes R1, R2, R4, R5 apply at M3 by OD-AF-114 point 1 | EVIDENCED WITH DECLARED RESIDUAL (OD-AF-114 point 1) |
| M10.5 | `VENDOR_SELECTION_REACHABILITY_EVIDENCE` accepted | W7-04:44. Limits: by equivalence, not a full audit, inputs not identical (W7-04:10, :14, :44); the dependency comparison covers imports, two call names and four keyword names only (:57); the independence of the AI auditor is accepted by OD-AF-116 point 6 | EVIDENCED WITH DECLARED RESIDUAL (limit declared by the record; no Operator decision cited; OD-AF-116 point 6 for auditor independence) |
| M10.6 | `ALTERNATIVE_BACKEND_BEHAVIORAL_PROOF` accepted | W7-04:45. Limits: by equivalence, not a full audit (W7-04:10, :45); the semantic wrapper matrix was not run (:55); the L3-R8 cause is not established (:54); the independence of the AI auditor is accepted by OD-AF-116 point 6 | EVIDENCED WITH DECLARED RESIDUAL (limit declared by the record; no Operator decision cited; OD-AF-116 point 6 for auditor independence) |
| M10.7 | `CURRENT_HEAD_VENDOR_NEUTRALITY_AUDIT` accepted | W7-04:46, :50. Limits: by equivalence, not a new full audit (W7-04:10, :46, :50); `LLMProfile.lab()` fallback outside the claim (OD-AF-26 R3); the independence of the AI auditor is accepted by OD-AF-116 point 6 | EVIDENCED WITH DECLARED RESIDUAL (OD-AF-116 point 1, point 6) |
| M10.A | SQLite annex (map annex row) | W7-04:48 (scoped). Rests on OD-AF-26, which has no SHA clause; its scopes R1, R2, R4, R5 apply at M3 by OD-AF-114 point 1 | EVIDENCED WITH DECLARED RESIDUAL (OD-AF-114 point 1) |
| M11 | In-scope `PROHIBITED-*` vendor hardcoding unresolved = 0 | W7-04:41; limit :54 (register and rulings, not absence of unregistered silent fallbacks). OD-AF-116 point 1 carries R3, which covers the `LLMProfile.lab()` fallback only; the wider limit of :54 is a limit declared by the record with no Operator decision cited | EVIDENCED WITH DECLARED RESIDUAL (OD-AF-116 point 1) |
| M12 | Promised extensibility without RPL qualification = 0 | W7-04:42, :45; Carry:182-185; `W7/AFS_W7_21_PROMOTION_MAP_M3.md`:46-49. Limits: extensibility promise withdrawn for the two sites of OD-AF-26 R5; durable seam surfaces and `FRZ-EVOL-07` under LIM-05 (OD-AF-35 O7) | EVIDENCED WITH DECLARED RESIDUAL (OD-AF-116 point 1, point 3) |
| M13 | `SKILL-X` = CLOSED | W6-13:122. Limits (W6-13:98, :122): the delta before `91a3b0bad3` was not re-read; RECHECK_2 residuals stay open (handoff operation store in memory by default); a manifest wording change without a version bump was not checked for digest effect | EVIDENCED WITH DECLARED RESIDUAL (limit declared by the record; no Operator decision cited) |
| M14 | `TOOL-LIFE-X` = CLOSED | W6-13:123. Limits (W6-13:99, :123): G5 and the production-entry file shown by marker selection and a shard with no skip, not per node; Docker PostgreSQL L3 not run; a tenant violation inside the retry loop would reach the generic handler | EVIDENCED WITH DECLARED RESIDUAL (limit declared by the record; no Operator decision cited) |
| M15 | `DIST-SCALE-X` = CLOSED | W6-13:124; OD-109:38 (no-database envelope). Limits (W6-13:124): PostgreSQL and RabbitMQ workloads, 2 red P4 and P6 batch nodes and skips for missing services RESIDUAL; `test_p5_j_current_entries_resolve_in_this_clone_or_are_not_run` NOT RUN (OD-AF-116 point 4); DF-286 stands and does not itself record that node | EVIDENCED WITH DECLARED RESIDUAL (OD-AF-109 point 6; OD-AF-116 point 4) |
| M16 | `DUP-X` = CLOSED | W6-13:81, :131. Limits (W6-13:81): the JUnit of the shards of run 52233897973 was not opened; reviewer independence: OD-AF-109 point 2 names rows 1-3 and 6-10, not row 4 | EVIDENCED WITH DECLARED RESIDUAL (limit declared by the record; no Operator decision cited) |
| M17 | `ROADMAP-REPLAY-X` = CLOSED | W6-13:147; Final:63-67; OD-109:35 | EVIDENCED WITH DECLARED RESIDUAL (OD-AF-109 point 3) |
| M18 | `EBH-7` = CLOSED | W6-13:61, :131. Limits (`Q/EBH_7_B6_G9_VERDICT_RECORD.md`:48-53): one run of the EBH-7 Protocol 03 L3 profile only, no full CI and no other profile; the earlier full CI run stays red (DF-253); the G2 pin and FCS declaration not re-audited | EVIDENCED WITH DECLARED RESIDUAL (limit declared by the record; no Operator decision cited) |
| M19 | `EVOL-X` = CLOSED | W6-13:126. Limits (W6-13:126): product-wide delta and closure publication preflight delta not reviewed; IIAC audit not repeated | EVIDENCED WITH DECLARED RESIDUAL (limit declared by the record; no Operator decision cited) |
| M20 | Reopened historical stages = 0 | W6-13:136, :147 (run `52265229407`). Limit: the p233 dispositions (315 rows) are not independently replayed (DF-285), so "counter 0" is over dispositions not independently verified; accepted for this condition by OD-AF-116 point 4 | EVIDENCED WITH DECLARED RESIDUAL (OD-AF-116 point 4) |
| M21 | Unresolved replay findings = 0 | W6-13:136, :147; OD-109:35 (rows 12, 52, 53). DF-285 stays open: 315 p233 dispositions `IMPLEMENTED - PENDING VERIFICATION`, without an independent replay (Final:67), accepted as a declared residual (OD-AF-114 point 2): consent to the absence of verification, not a substitute for it | EVIDENCED WITH DECLARED RESIDUAL (OD-AF-114 point 2) |
| M22 | `ENT-AUDIT-X` independently CLOSED | W6-13:127; OD-109:37 (waiver) | EVIDENCED WITH DECLARED RESIDUAL (OD-AF-109 point 5) |
| M23 | `MCP-SERVER-X` independently CLOSED | W6-13:128. Limits (W6-13:128): no executed node found for the changed line; `test_mcp_server_engine.py` not run | EVIDENCED WITH DECLARED RESIDUAL (limit declared by the record; no Operator decision cited) |
| M24 | `PDC-X` independently CLOSED | W6-13:129; OD-109:36. Limits (W6-13:129): three red impact-map nodes (DF-234) not PASS; product-wide delta not reviewed; `pdc_x_inventory.py --check` not run. The fourth red node (DF-280) and the original exceptions of OD-PDC-X-CLOSE are declared residuals by OD-AF-116 point 4 | EVIDENCED WITH DECLARED RESIDUAL (OD-AF-109 point 4; OD-AF-116 point 4) |
| M25a | Exact-freeze-SHA enterprise audit completed = yes | W7-03:61, :69-70; Carry:334. Limits (W7-03:69-83): 189 opt-in skips in the suite step; the gate ran with an empty classification register because the report has no finding; no section 14 report; limitations L1, L3, L4, L5 of the earlier record hold; DF-275 open; the independence of the AI auditor is accepted by OD-AF-116 point 6 | EVIDENCED WITH DECLARED RESIDUAL (limit declared by the record; no Operator decision cited; OD-AF-116 point 6 for auditor independence) |
| M25b | Audit internal failure = 0 | W7-03:69-70. Limits: as in M25a (W7-03:69-83); the independence of the AI auditor is accepted by OD-AF-116 point 6 | EVIDENCED WITH DECLARED RESIDUAL (limit declared by the record; no Operator decision cited; OD-AF-116 point 6 for auditor independence) |
| M25c | New enterprise violations = 0 | W7-03:69-70. Limits: as in M25a (W7-03:69-83); the independence of the AI auditor is accepted by OD-AF-116 point 6 | EVIDENCED WITH DECLARED RESIDUAL (limit declared by the record; no Operator decision cited; OD-AF-116 point 6 for auditor independence) |
| M25d | Unclassified findings = 0 | W7-03:69-70. Limits: as in M25a (W7-03:69-83); the independence of the AI auditor is accepted by OD-AF-116 point 6 | EVIDENCED WITH DECLARED RESIDUAL (limit declared by the record; no Operator decision cited; OD-AF-116 point 6 for auditor independence) |
| M25e | Expired debt = 0 | W7-03:61, :76. Limits: the gate does not read the debt register and the register was not audited (W7-03:80); auditor independence is accepted by OD-AF-116 point 6 | EVIDENCED WITH DECLARED RESIDUAL (limit declared by the record; no Operator decision cited; OD-AF-116 point 6 for auditor independence) |
| M25f | Unresolved enterprise BLOCKER findings = 0 | W7-03:61, :76. Limits: limitations L1, L3, L4, L5 of the earlier record hold (W7-03:81); auditor independence is accepted by OD-AF-116 point 6 | EVIDENCED WITH DECLARED RESIDUAL (limit declared by the record; no Operator decision cited; OD-AF-116 point 6 for auditor independence) |
| M26 | Enterprise audit baseline SHA recorded | AFS-W8-02, `FRZ-FRZ-13`, OD-AF-16b (post-freeze baseline, open). Context, pre-freeze baseline: `tests/qualification/ent_audit_x/ENTERPRISE_AUDIT_BASELINE.json` in the M3 tree: `accepted_baseline_sha` `38db01540ecb797108ae6d9a054f23205f96f675`; `Q/ent_audit_x/ENT_AUDIT_X_SHA_LADDER.md`:76; delegated decision `OD_ENT_01_AFS_W5_11.json` (addendum A2) | W8 SCOPE |
| M27 | Explicit resolution of data lifecycle/security, capacity/overload, backup/restore and operability through the applicable architecture-scoped SEC, REL, REC, PRD and TEN rows | Parent rows: counters section; TEN and REC all PASS. The X-1 A sub-row cells as in M02 (OD-113 point 2) | EVIDENCED WITH DECLARED RESIDUAL (OD-AF-113 point 2; OD-AF-107) |
| M28 | Contract, layer, ownership and composition manifests frozen | `W7/AFS_W7_21_PROMOTION_MAP_M3.md`:95-98; Carry:38 (manifest drift OK); OD-109:44 (FRZ-08: EX-L-04, EX-L-14) | EVIDENCED WITH DECLARED RESIDUAL (OD-AF-109 point 8.4) |
| M29 | Mandatory qualification suite green | `W7/AFS_W7_05_FOURTH_ROW_RULINGS_M3.md`:13 (FRZ-03 CLOSED); `W7/AFS_W7_05_FINAL_CERT_RUN_RESULTS_M3.md`; known reds tolerated by OD-AF-107, OD-AF-111 point 2 and OD-AF-112 point 6 | EVIDENCED WITH DECLARED RESIDUAL (OD-AF-111 point 2; OD-AF-107) |
| M30 | Non-blocking debt register frozen (`FRZ-FRZ-09`) | Spec:106 places FRZ-FRZ-09 in the W8 set | W8 SCOPE |
| M31 | Post-freeze change policy (`FRZ-FRZ-10`) | Spec:106, :1354-1362 (AFS-W8-01 verifies). Activation: `Q/AFS_W5_07_PFP_ACTIVATION_RECORD.md`:5 (not M3-bound, claims no verification) | W8 SCOPE |
| PB1 | Path B predecessor (roadmap :269): mandatory stages CLOSED except the `PROD-Q` live slice; architecture-scoped criteria `PASS` or `N/A` | Restates M01 and M02; the reading and limits of those two rows apply | EVIDENCED WITH DECLARED RESIDUAL (OD-AF-113 points 2-4) |

## Counters

`uv run python -m scripts.governance.arch_freeze_counters --expect entry` (read-only, HEAD `ec3fc98e59`, exit 1): 225 rows; PASS 200, N/A — WITH EVIDENCE 1, OPEN 24, BLOCKED 0; malformed none. Violations, exactly two: `FRZ-DEBT-02 is OPEN outside the sets allowed at entry`, `FRZ-DOC-06 is OPEN outside the sets allowed at entry`. Both rows are covered by the X-1 exclusions of OD-AF-82 point 2 / OD-AF-109 point 8.1, which the script's fixed list does not know. The script is unchanged because its test pins the list to specification Appendix A.

## Summary

| Status | Count |
|---|---|
| EVIDENCED AT M3 | 1 |
| EVIDENCED WITH DECLARED RESIDUAL | 42 |
| NOT EVIDENCED AT M3 | 0 |
| W8 SCOPE | 3 |
| Total | 46 |

NOT EVIDENCED AT M3: none. M08, M10.4, M10.A and M21 (refused by the first L499 check) moved on 2026-12-31 by OD-AF-114 (AFS-W7-22-P455); this is not a second L499 check and not ENTRY. M01, M02, M27 and PB1 moved on 2026-12-31 by OD-AF-113 (AFS-W7-22-P453); this is not ENTRY.

## Evidence located after first issue (2026-12-31)

Recorder's addendum (AFS-W7-22-P451). It updates rows M08 and M26 and the summary counts only, and rules on nothing. The first issue had M08 and M26 as `NOT EVIDENCED AT M3`. Facts were read at HEAD `65502fdd48`; `git diff --stat af686cd4 HEAD -- scripts intergrax tests` is empty.

Superseded 2026-12-31 (AFS-W7-22-P454): the statuses that A1 and A2 led to (M08 and M26 `EVIDENCED AT M3`) no longer stand. M08 is `NOT EVIDENCED AT M3` (A4) and M26 is `W8 SCOPE`. The facts of A1 and A2 are kept.

### A1. M08

- Gate: `tests/qualification/compat_x/test_compat_x_versioning_r1_gates.py`:58-60 asserts `public_stable_without_version_obligation` = 0, `public_stable_missing_version_identity` = 0 and `public_stable_noncompliant_version_identity_count` = 0.
- M3 run: GitHub Actions 52758776104, tested tree `af686cd497` (`W7/AFS_W7_05_FINAL_CERT_RUN_RESULTS_M3.md`:11, :14, :54). Suite `compat_x`: 333 tests, 332 passed, 1 failed. The failed node is `test_ec04_compat_exact_delta_negative_controls.py::test_ec04_fixture_matches_ec03_exact_accepted_membership` (:104), in another file (class OUT by OD-AF-111 point 2 and OD-AF-112 point 6).
- Committed per-file result: `W7/AFS_W7_05_FINAL_CERT_RUN_52758776104_digest.json`:667-675, 32 tests, 32 passed, 0 failed, 0 errors, 0 skipped.
- JUnit XML (not committed): artifact `w7-final-m3-qual-prod-af686cd497310f2133eae49caac86428a2a77546`, file `tests_qualification_compat_x.xml`, sha256 `be08f982d5d6b69d05356406a924af51b53f41c034791f409e1cc17baae69672`. Downloaded 2026-12-31; the digest matches the committed one. Retention of the artifact is limited (`W7/AFS_W7_05_FINAL_CERT_RUN_RESULTS_M3.md`:154).
- Testcases in it (classname `tests.qualification.compat_x.test_compat_x_versioning_r1_gates`): 32, none with a failure, error or skip element, among them `test_cx_r1_inventory_fully_classified`, `test_cx_r1_adversarial_a_public_stable_missing_version_fails`, `test_cx_r1_r3_adversarial_l_public_inherited_unresolved_fails`, `test_cx_r1_r2_adversarial_m_proof_receipt_production_surface`, `test_cx_r1_adversarial_b_persisted_without_version_remains_blocker`.
- `uv run python scripts/maintenance/check_contract_schema_versions.py`: `Contract schema versions: OK`, exit 0. It covers the entries of `CONTRACT_SCHEMA_REGISTRY` only.

Points for the auditor (scope reading):

- The gate counts the `PUBLIC_STABLE` surfaces of the COMPAT-X inventory. No record found states that this set equals "frozen public contract" in the roadmap row.
- The `FRZ-CTR-01..06` row titles do not speak of versioning. The nearest link is `FRZ-CMP-01` ("frozen contracts inventory exists", PASS), which cites the COMPAT-X inventory.
- `AFP/manifests/contract_manifest.json` (`public_surface_rule`) marks modules `PUBLIC_CANDIDATE` by naming and states that a hand-reviewed public/internal split is not part of the manifest. The gate does not check the manifest's set.
- The inventory holds persisted-without-version findings (20 rows of `PERSISTED_SCHEMA_FINDING_RECONCILIATION` in `_compat_x_persisted_schema_reconciliation.py`; `Q/AFS_W3_22_P27_PHASE_A_RECORD.md` section 7.1 records them as assessed `not_a_persisted_schema`). They are not counted by the `PUBLIC_STABLE` counters above.

### A2. M26

- `tests/qualification/ent_audit_x/ENTERPRISE_AUDIT_BASELINE.json`: `accepted_baseline_sha` `38db01540ecb797108ae6d9a054f23205f96f675`; the file is the same git blob (`17c1984942`) at M3 and HEAD.
- Promoted by commit `b55990fa3b` (ancestor of M3). `38db01540` is also an ancestor of M3.
- `Q/ent_audit_x/ENT_AUDIT_X_SHA_LADDER.md`:76 records the same value and the archive of the earlier `480550d8...`.
- Decision: `Q/iiac_evidence/ENT-AUDIT-X/operator_decisions/OD_ENT_01_AFS_W5_11.json`, present at M3, `record_origin` `operator-delegate` (delegated signature, delegation `DELEGATION_ENT_OD_ENT_01_AFS_W5_11.md`).
- This is the pre-freeze accepted baseline. The post-freeze baseline (AFS-W8-02, OD-AF-16b; `FRZ-FRZ-13`) is still open, W8 scope.
- Stale statements in `Q/ARCH_FREEZE_SHA_LADDER.md` (row `ACCEPTED_BASELINE_SHA`) and `AFP/AFS_W5_11_PRE_FREEZE_BASELINE_RECORD.md` carry dated correction notes in the same change.
- Not edited (outside this item): the `FRZ-FRZ-13` annotation at `Checklist`:322 still cites `480550d8...`.
- Correction note (2026-12-31, AFS-W7-22-P461): the bullet above is stale. The `FRZ-FRZ-13` cell is at `Checklist`:324 and carries a correction note of AFS-W7-22-P454 that names `38db01540ecb797108ae6d9a054f23205f96f675` and marks `480550d8...` as archived. The row status stays `OPEN`.

Superseded 2026-12-31 (AFS-W7-22-P454): the reading in the next paragraph is not kept; the first L499 check reads the clause as the post-freeze baseline.

Points for the auditor: the baseline SHA is not M3; the roadmap clause stands inside "exact-freeze-SHA enterprise audit" and says "reference for post-freeze scenario development". The map reads it as recording the accepted pre-freeze baseline, not the AFS-W8-02 one.

## Update after OD-AF-113 (2026-12-31)

Recorder's addendum (AFS-W7-22-P453). It updates rows M01, M02, M27, PB1 and the summary counts, adds the I-2 note, and rules on nothing.

### A3. M01 count of the section 3 ledger

Parsed from the roadmap at M3 (table rows of section 3, lines 431-602), classified by the status cell; `git diff --stat af686cd4 HEAD` reports no change to the file.

| Status in the cell | Rows | Lines | Reading |
|---|---|---|---|
| `CLOSED` | 119 | - | closed |
| `REJECTED` | 27 | - | not mandatory work |
| `SUPERSEDED` | 8 | - | not mandatory work |
| `BLOCKED` | 4 | 578, 579, 581, 600 | PROD-Q-P1, PROD-Q-R1, PROD-Q: roadmap PROD-Q exception; SCENARIO-GATE: post-freeze (OD-113 point 4) |
| `OPEN RESIDUAL` | 2 | 496, 505 | accepted as closed with declared residual (OD-113 point 3) |
| `SCOPED EVIDENCE` | 1 | 486 | SCHED-01: not literally `OPEN` or `BLOCKED`, does not block; no independent acceptance stamp (OD-113 point 4) |
| `INDEPENDENTLY VERIFIED - SCOPED` | 1 | 582 | QUAL-X-P0: see below |
| `PLANNED` | 4 | 597, 598, 599, 601 | post-freeze (OD-113 point 4) |
| `FINAL / MANDATORY` | 1 | 596 | ARCH-FREEZE, the stage under certification |
| Total | 167 | | |

Points for the auditor:

- :582 (`QUAL-X-P0`) has an unchecked status, is not `CLOSED` and is named by none of the OD-AF-113 points. Its cell says "not a stage closure", PASS_SCOPED at `a70b68cf94`, accepted as separate verification by `OD-QUALXP0-VERIFIED-2026-11-07` (operator-delegate). It reads neither `OPEN` nor `BLOCKED`; the map rests on that literal reading for this row, and no Operator decision confirms it.
- Roadmap line 335 (EQOA-A1-010) says counters treat :496 and :505 as open until signed closure publication or supersession with SHA. OD-AF-113 point 3 is recorded in the decision register; the roadmap text is corrected after CLOSED (DF-301).

### I-2 note (OD-AF-113 point 1)

The seven documentation paths that `executable_identity_violations(M3, HEAD)` returns (DF-296; listed in OD-113) stay at ENTRY as a declared, explained difference. No new G2; the EBH-7 allowlist is corrected after CLOSED (DF-301); PR 2424 is closed unmerged. This supersedes the route of OD-AF-112 point 4. The note does not say that the check returns no violation.

## Corrections after the first L499 check (2026-12-31)

Recorder's addendum (AFS-W7-22-P454). It applies the corrections that need no Operator decision and rules on nothing. Rows changed: M06, M08, M10.4, M10.A, M21, M25d, M25e, M25f, M26, and the summary counts.

### A4. M08: gate set against the contract manifest

Read-only join, 2026-12-31, at `b05b56dc9f`: the `modules` list of `AFP/manifests/contract_manifest.json` joined by module path with `COMPAT_X_INVENTORY` and `COMPAT_X_R1_CLASSIFICATIONS` of `tests/qualification/compat_x/`.

| Fact | Value |
|---|---|
| Manifest modules marked `PUBLIC_CANDIDATE` | 853 |
| Inventory surfaces classed `PUBLIC_STABLE` (`_compat_x_inventory.py`:119-121, :145-147) | 10: 8 in 6 manifest modules (`acp_state`, `agent_run`, `agent_run_trace`, `artifact_ref`, `org_policy`, `side_effect`), 2 (`ProofReceipt`, `intergrax/proofs/receipts/contracts.py`) in a module the manifest does not list |
| Manifest modules in the inventory only under other classes | 278, with 825 surfaces |
| Of those surfaces, classed `VERSION_REQUIRED_BUT_MISSING` | 7; the `PUBLIC_STABLE` counters skip them (`_compat_x_versioning_gates.py`:171-175) |
| Manifest modules not in the inventory | 569: not assessed, not shown defective |

- The seven are version-field surfaces: `SerializedSuspendedOperationEnvelope.payload_schema_version`, `_LegacySuspendedExecutionOperationDescriptor.schema_version`, `ExecutionBoundCatalogToolOperationPayload.payload_schema_version`, `ExecutionDeadlineAuthoritySnapshot.schema_version`, `PersistedTraceEvent.payload_schema_version`, `AutonomyEvaluationAuditTrailEntry.contract_version`, `AutonomyEvaluationResult.contract_version` (all under `intergrax/contracts/`). The classification was read as recorded; each field was not examined.
- The gate does not read the manifest: no file of `tests/qualification/compat_x/` names it.
- `Q/ENTERPRISE_CONTINUOUS_ARCHITECTURE_ASSURANCE_PROTOCOL.md`:1127 defines a "public contract" (in its sections 16, 2.C and 15) as a module the manifest lists as public.
- The gap is recorded as DF-302 in `AFP/ARCH_FREEZE_DEFERRED_FINDINGS.md`.

## Update after OD-AF-114 (2026-12-31)

Recorder's addendum (AFS-W7-22-P455). It updates rows M01, M08, M10.4, M10.A, M21 and the summary counts, and rules on nothing. Record: [OD-AF-114](../operator_decisions/OD-AF-114-ENTRY-CONDITIONS-SIX-POINTS-AF686CD4-2026-12-31.md).

- The statements above that M10.4, M10.A and M21 are pending an Operator decision, that M08 is `NOT EVIDENCED AT M3`, and that no Operator decision covers :582 (`QUAL-X-P0`) no longer stand. The facts of A1-A4 are unchanged.
- Point 3 of the decision (form of the L499 check, OD-AF-82 point 12 at M3) changes no row.
- Counters script output and the manual reconciliation at M3: [`AFS_W7_21_COUNTERS_RECORD_M3.md`](AFS_W7_21_COUNTERS_RECORD_M3.md).

## Update after OD-AF-115 (2026-12-31)

Recorder's addendum (AFS-W7-22-P457). It updates row M04 and the summary counts, and rules on nothing. Record: [OD-AF-115](../operator_decisions/OD-AF-115-M04-OD-AF-47-RULING-7-AT-AF686CD4-2026-12-31.md).

- The second L499 check refused M04; this update is not a further check and not ENTRY.
- The earlier cite `Checklist`:290 of row M04 was stale (row `FRZ-HRN-01` is at :292). The checklist is not edited.

## Update after OD-AF-116 (2026-12-31, AFS-W7-22-P459)

[OD-AF-116](../operator_decisions/OD-AF-116-CARRY-PACKAGE-SEVEN-POINTS-AF686CD4-2026-12-31.md) is applied. This is not an L499 check, not ENTRY and not admission; the second L499 verdict stays NOT PASS as recorded.

- Rows M09, M10.2, M10.3, M10.5, M10.6, M10.7, M11, M12, M13, M14, M18, M19, M20, M23 and M25a-d moved from `EVIDENCED AT M3` to `EVIDENCED WITH DECLARED RESIDUAL` (18 rows); M04, M15 and M24, already residual, now name their limits.
- The status text "limit declared by the record; no Operator decision cited" marks a limit that the record declares and that no Operator decision found by the recorder accepts. It is not an acceptance. It concerns M10.5, M10.6, M13, M14, M18, M19, M23 and M25a-d, and the part of M11 named in the row.
- Counts after this change: EVIDENCED AT M3 5 (P2, M10.1, M16, M25e, M25f), EVIDENCED WITH DECLARED RESIDUAL 38, NOT EVIDENCED 0, W8 SCOPE 3, total 46. Earlier narrative above keeps the earlier wording.
- Not moved, though their records also carry limits: M10.1 (by equivalence, W7-04:40), M25e and M25f (W7-03:80-83). They were not in the scope of this change.
- Cites corrected: P2 `Checklist`:335-346; M09 `Checklist`:218.

## Update after the third L499 check (2026-12-31, AFS-W7-22-P461)

Recorder's addendum. It updates rows M10.1, M16, M25e, M25f, the summary counts and the statement on the `FRZ-FRZ-13` annotation, and rules on nothing. Record: [`AFS_W7_22_L499_CHECK_THIRD_VERDICT_M3.md`](AFS_W7_22_L499_CHECK_THIRD_VERDICT_M3.md).

- The four rows moved from `EVIDENCED AT M3` to `EVIDENCED WITH DECLARED RESIDUAL`, as the third check found them mislabelled.
- Counts after this change: EVIDENCED AT M3 1 (P2), EVIDENCED WITH DECLARED RESIDUAL 42, NOT EVIDENCED 0, W8 SCOPE 3, total 46. Earlier narrative above keeps the earlier wording.
- This records no ENTRY. ENTRY is the Operator's act and has not been given.

## Update after OD-AF-118 (2026-12-31, AFS-W8-P464)

Recorder's addendum. It changes no row, status or count and rules on nothing. Record: [OD-AF-118](../operator_decisions/OD-AF-118-CLOSURE-PACKAGE-EIGHT-POINTS-AF686CD4-2026-12-31.md).

- The status text "no Operator decision cited" on the ten rows M10.5, M10.6, M13, M14, M19, M23 and M25a-d is superseded by OD-AF-118 point 5 **to the extent the Operator was shown the limit**. The limits not shown are listed in that record as not covered.
- Point 5 also names line 54 of the AFS-W7-04 record; the clause on unregistered silent fallbacks was not shown and stays not covered (M11 and the register rows).
- The same status text on M10.1, M16, M18, M25e and M25f is not addressed by point 5.

## Update after OD-AF-119 (2026-12-31, AFS-W8-02-P467)

Recorder's addendum: [OD-AF-119](../operator_decisions/OD-AF-119-W8-02-BUNDLE-INDEPENDENCE-AND-RESIDUALS-AF686CD4-2026-12-31.md) accepts, as shown, declared residuals of rows M10.1, M10.2, M10.5, M10.6, M10.7, M11, M13, M14, M16, M18, M19, M23 and M25a-f and of harness row G; limits not shown are listed there as not covered; no row, status or count changes.
