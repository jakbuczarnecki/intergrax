# ECS-S3-14 Evidence-debt impact and exceptions

Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md` (ECS-S3-14, decision D-2). Register at 4cc2afcb9: 1073 rows, `register.jsonl` unchanged by this item.

## Reproduce

- `uv run python docs/project/maintainers/qualification/enterprise_campaign/ECS-S3-14/derive_impact_exceptions.py` writes `row_table.jsonl` (per row: impact and the fields used, exception state, decision-record references, lifecycle, holds), `summary.json`, `open_for_ecs_s3_15.json`.
- `... derive_impact_exceptions.py --check` exits 1 on an accepted exception with unknown impact, an accepted exception without a resolving decision record (both checked on the live register), or outputs that differ from the recomputation on the pinned register blob `PIN_BLOB` (the register at `PIN_COMMIT` b0350ca2f; later register edits do not make them stale; the pin moves only by an explicit regeneration). Test with negative controls: `tests/unit/governance/test_ecs_s3_14_exceptions.py`.

## Result

| Measure | Count |
|---|---|
| Impact known (`frz_arch_freeze_impact` in BLOCKS/CONDITIONS/NONE; basis in `frz_impact_basis`) | 584 (BLOCKS 112, CONDITIONS 325, NONE 147) |
| Impact UNKNOWN | 489 |
| Accepted exceptions (lifecycle `EXCEPTION_ACCEPTED`) | 0 |
| Accepted exceptions with unknown impact | 0 |
| Exception candidates (source states acceptance, disposition `ACCEPTED_AS_STATED_RECORD_REQUIRED` / class `EXCEPTION_CANDIDATE`; record required) | 334 (102 with unknown impact) |
| Holds: DP-02 meta-link (EQOA-A7-034) / W4-05 | 434 / 5 |

Acceptance: 0 rows with an accepted exception and unknown impact (there is no accepted exception at all). "Every exception has a decision record" holds vacuously: no row is `EXCEPTION_ACCEPTED`, and no acceptance record exists to cite, so none is correct to claim. The 334 candidates stay candidates; their cited source files (83 resolve in the repository and contain the row's source id, for example the delegated decisions file `CERT_CAMPAIGN_DELEGATED_DECISIONS_2026-11-07.md`) are source pointers, not Operator acceptance records. Creating or signing one, a new accepted exception and any BLOCKS change are D-2 (Operator).

## Unknown impact

Not derivable from the row's own sources or the triage records: the register rule is the strictest of the components with UNKNOWN dominating (aggregate rows: UNKNOWN if any covered entry is UNKNOWN), and EC03 triage rules R1-R4 do not classify impact. The missing input for all 489 rows is the ARCH-FREEZE owner's classification confirmed by the Operator (register README section 6; DP-01, DP-02). No exception is claimed on any of them; none is TRIAGED on that basis by this item.

## Open for ECS-S3-15 (report only)

`eder_freeze_counters --check`: exit 1, 1042 undisposed, 25 DEFERRED, 6 FIXED. Undisposed by disposition: TRIAGE_PENDING 312, ACCEPTED_AS_STATED_RECORD_REQUIRED 199, DOC_PATCH_PENDING 178, CURRENCY_UNVERIFIED 161, DECISION_PENDING 74, VERIFICATION_PENDING 36, STALE_SNAPSHOT_REVERIFY 33, FIX_PENDING_AFTER_PDC 29, REQUALIFY_PENDING 20; 484 of them have UNKNOWN impact. By owner (54 owners): PROD-Q 156, OPERATOR 133, ARCH-FREEZE 96, HARNESS 38, ENT-AUDIT-X 37, MCP-SERVER-X 36, PDC-X 31, EBH-7 29, and the rest. Per class what is needed, and the full disposition x owner matrix, is in `open_for_ecs_s3_15.json`. Most classes need owner or Operator action (acceptance records, decisions, re-verification), not mechanical derivation.
