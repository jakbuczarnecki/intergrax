# ECS-S1-16: current R19 owner table (finding V4-2)

- Specification: docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md (ECS-S1-16)
- Scope: the owner table only. No verdict, status or other evidence of EVIDENCE.md, EVIDENCE_V2.md, EVIDENCE_V3.md or the independent statements is changed; this note is not an independent statement.
- `EC19_EVIDENCE_RECEIPT.md` is not edited: it is a historical receipt bound by a digest (`ECS-S0-01/BASELINE_RECORD.md`, `0d7726c54061b0e0`). Its W4 row `EC-09 / B2 owner` and the same row in EVIDENCE.md are history.

| Area | Accountable owner (exactly one) | Source |
|---|---|---|
| Observability | `DOMAIN:OBSERVABILITY` | receipt, "Owner bindings" |
| Compatibility / replay | `COMPAT-X` | receipt, "Owner bindings" |
| W4 | `ARCH-FREEZE` | OPD-04 (`OPERATOR_DECISIONS_2026-12-14.md`); `OPD_04_W4_OWNER.md` |
| Evidence debt | `QUAL-X` | receipt, "Owner bindings" |
| Strict GCA | `PROD-Q` | receipt, "Owner bindings" |
