# T-IGX-098-D - batch B1+B3 plan (EC stream S6)

Authority: ticket write set (OD-EC-02-03 A) plus this per-batch plan file (OD-S6-01, decided by the EC orchestrator, Operator chat 2026-12-04). Docs only; no product behaviour.

## Write set

- governance/tickets/T-IGX-098-D.md
- governance/tickets/plans/PLAN_T-IGX-098-D-B1.md
- docs/project/maintainers/qualification/PLATFORM_ENTERPRISE_FREEZE_ACCEPTANCE_CHECKLIST.md
- docs/project/maintainers/qualification/enterprise_quality_oversight/eqo_closure/runs/ec_acceleration_04_delta_02/PACKAGE_D_W4_OWNER_DELIVERY_EVIDENCE.jsonl
- docs/project/maintainers/qualification/enterprise_quality_oversight/eqo_closure/runs/ec_acceleration_04_delta_02/PACKAGE_D_W4_OWNER_DELIVERY_SUMMARY.json

## Steps

1. B1: time-boxed re-verification of open residuals against current `development`.
2. A3-018: correct the FRZ-REC-09 test citation in the checklist; status unchanged.
3. Documentary commit, then evidence commit with `tested_sha` = documentary SHA.
4. B3: record non-convergence and owner routing in the ticket (OD-S6-04).

## Decisions

- OD-S6-02 defer EQOA-A7-020. OD-S6-03 EQOA-A2-014/015 go to ARCH-FREEZE, no edits. OD-S6-05 EQOA-A3-001 stays PARTIAL.

## Verification

- Evidence JSONL: parses, 57 rows, unique ids, histogram equals the summary.
- `python -I scripts/docs/check_docs_domain_pairs.py`; diff names equal the write set.
- Non-author read-only review. No pytest without the EC slot.

## Out of scope

New tickets, product code or tests, ARCH-FREEZE artifacts, G6/IIAC/FRZ attestations.
