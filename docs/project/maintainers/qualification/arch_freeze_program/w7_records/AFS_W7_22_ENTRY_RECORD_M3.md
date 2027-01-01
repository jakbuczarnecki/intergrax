# AFS-W7-22: ARCH-FREEZE ENTRY record at M3 af686cd4 (AFS-W7-22-P462)

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (AFS-W7-22, :1327-1336).

## ENTRY

**ENTRY recorded for M3 af686cd497310f2133eae49caac86428a2a77546**

| Field | Value |
| --- | --- |
| Deciding authority | Operator |
| Decision record | [OD-AF-117](../operator_decisions/OD-AF-117-ENTRY-AT-M3-AF686CD4-2026-12-31.md) |
| Date (UTC) | 2026-12-31 |
| Time of day | not recorded |
| Recorded by | goal item AFS-W7-22-P462 (recorder; rules on nothing) |

## Basis

| Item | Value |
| --- | --- |
| L499 check | Third independent check **PASS**: [`AFS_W7_22_L499_CHECK_THIRD_VERDICT_M3.md`](AFS_W7_22_L499_CHECK_THIRD_VERDICT_M3.md). Advisory; not a G6 pass. Form: documented manual check from records (OD-AF-82 point 12, confirmed for M3 by OD-AF-114 point 3). |
| Earlier checks | [First](AFS_W7_22_L499_CHECK_FIRST_VERDICT_M3.md) NOT PASS; [second](AFS_W7_22_L499_CHECK_SECOND_VERDICT_M3.md) NOT PASS. |
| Verdict counts | 46 conditions: CONFIRMED 1, CONFIRMED-WITH-RESIDUAL 42, REFUSED 0, W8-SCOPE 3. |
| [Map](AFS_W7_22_RM499_ENTRY_MAP_M3.md) labels after the check | EVIDENCED AT M3 1, EVIDENCED WITH DECLARED RESIDUAL 42, NOT EVIDENCED 0, W8 SCOPE 3 (corrected from the 5 / 38 / 0 / 3 before the check). |
| Counters | [`AFS_W7_21_COUNTERS_RECORD_M3.md`](AFS_W7_21_COUNTERS_RECORD_M3.md). **The script exits 1** on `FRZ-DEBT-02` and `FRZ-DOC-06`, reconciled by Operator decisions (OD-AF-82 point 2; OD-AF-109 point 8.1). This is **not** a script PASS. |

## State at ENTRY

Re-run at `fa7fbd10d99d9a8983c4a1f214c0b9184c75c8ee` by this recorder: `uv run python -m scripts.governance.arch_freeze_counters --expect entry`, exit **1**; 225 rows, 26 families; PASS 200, N/A — WITH EVIDENCE 1, OPEN 24, BLOCKED 0; violations exactly `FRZ-DEBT-02` and `FRZ-DOC-06`.

| Status | Count | Rows |
| --- | --- | --- |
| BLOCKED | 0 | - |
| OPEN, X-1 | 17 | permitted set |
| OPEN, W8 | 5 | `FRZ-FRZ-01`, `-02`, `-09`, `-10`, `-13` |
| OPEN, excluded by decision | 2 | `FRZ-DEBT-02`, `FRZ-DOC-06`; both stay `OPEN`, neither is a PASS |

The 17 X-1 rows are listed in the third verdict. No checklist status is changed by this record.

## Reservations of the act

1. AI-auditor independence for the AFS-W7-03 and AFS-W7-04 audits at M3 is a **new** acceptance. OD-AF-116 point 6 presented it wrongly as a carry.
2. ENTRY **does not state enterprise or data-intensive production readiness**. M15 (`DIST-SCALE-X`) is closed only within the no-database envelope. Roadmap row :596 (`plans/PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md`): "Enterprise / data-intensive production readiness must not be claimed without `DIST-SCALE-X` = CLOSED."
3. The I-2 list of seven documentation paths is re-read at the ENTRY head (below).

## I-2 re-read at the ENTRY head

ENTRY head read: `fa7fbd10d99d9a8983c4a1f214c0b9184c75c8ee` (`development` before the change that publishes this record; that change holds files under `docs/project/maintainers/qualification/` only).

`git diff --name-only af686cd497310f2133eae49caac86428a2a77546 HEAD -- . ':!docs'`: **empty output**.

`executable_identity_violations(M3, HEAD)` (`tests/qualification/ebh_7/_ebh7_f10_canonical_inputs.py`, called directly, no test run): **7 paths**.

- `docs/project/architecture/satellites/INTEGRATIONS_provider_catalog.md`
- `docs/project/architecture/satellites/LLM_ADAPTERS_providers_catalog.md`
- `docs/project/architecture/satellites/PLATFORM_FOUNDATION_extended_depth.md`
- `docs/project/capabilities/plan/SCENARIO_FACTORY.md`
- `docs/project/maintainers/delivery-specifications/SCENARIO_FACTORY_DELIVERY_SPECIFICATION.md`
- `docs/project/technical/guides/AGENT_CREATION_GUIDE.md`
- `docs/project/technical/guides/HARNESS_ENVIRONMENT.md`

These are the same seven paths as in the counters record, accepted at ENTRY by OD-AF-113 point 1 as a declared, explained difference. No extra path. The result is not "no violation": the specification's I-2 text says the list is empty, and it is not.

## Before CLOSED (from the third verdict; not ENTRY blockers)

- The W8 rows.
- The SCOPED labels (conflict with the "SCOPED is never final" rule).
- DF-302, DF-301.
- DF-294 and the stale `FRZ-FRZ-13` annotation statement in the map.
- The counters exclusion list / specification Appendix A.
- DF-235, DF-239, DF-285, DF-280, DF-286, DF-275, DF-055.
- Independent confirmation of harness final records section 8.
- The SEC-05 / SEC-06 wording.
- The cite corrections in OD-AF-116 (DF-286, R3 scope).
- The undecided record limits of M10.5, M10.6, M13, M14, M19, M23 and M25a-d.

## Ladder and AFS-W7-23

The [SHA ladder](../../ARCH_FREEZE_SHA_LADDER.md) gets the `ENTRY` row. The three AFS-W7-23 rows (`AUDIT_EXECUTION_SHA`, `EVIDENCE_PUBLICATION_SHA`, `CERTIFICATION_PUBLICATION_SHA`) were written by AFS-W7-05-P412 and are unchanged. Their values precede M3, so `executable_identity_violations(M3, SHA)` is not empty for them, against the literal AFS-W7-23 acceptance text (specification :1344); the trees outside `docs/` equal M3 (re-read here for `4d605cc0ce` and `5fb67accd5`: empty diff), and OD-AF-109 point 8 item 8 accepts them (DF-270).

## Not covered

Not admission (OD-ARCH-FREEZE-01), not OD-AF-15, not OD-AF-16b, not CLOSED. No PASS for anything unrun. No CI.
