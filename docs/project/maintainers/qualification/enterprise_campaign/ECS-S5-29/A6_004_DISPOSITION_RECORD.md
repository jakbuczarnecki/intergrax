# ECS-S5-29: finding EQOA-A6-004 disposition record (C-DSP, V-DSP)

Revision: `development` @ `2b9dd4c47f512213ccf63a21b3bdc48b4d6198e7` (ECS-S3-03 merged; its record last changed at `6b9b63b00`). Specification: `ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md`, task ECS-S5-29 (gap class G-EVD).
This record is a producer record. It is not an independent audit; the V-AUD is arranged separately by the orchestrator. It changes no product code, promotes no FRZ row and takes no decision.

## 1. What A6-004 claims

- Matrix row (`eqo_closure/EQO_A_REM_MASTER_FINDING_MATRIX.jsonl`): `EQOA-A6-004`, MEDIUM, `EVIDENCE_DEFICIENCY`, owner `ENT-AUDIT-X`, status `PLANNED`, related `EDER-F-004`, revalidation required. Final closure criterion: `CLOSED_WITH_EVIDENCE` on `TRAIN_PIN` or a post-FCS integrated SHA.
- Register row `EDER-F-0175` (`enterprise_debt_register/register.jsonl`): "The enterprise audit system maps no check to 60 of 225 FRZ criteria (families AUD, CTL, DEBT, FRZ, HRN, TRC); 42 of them are PASS in the checklist."
- Two parts: (a) checks lack a mapping to FRZ families (a check falls to a default); (b) 42 criteria read PASS in the checklist without a mapped check behind them.

## 2. Part resolved by the ECS-S3-03 coverage map

| Item | Evidence at `2b9dd4c47` |
|---|---|
| Map owner | `intergrax/platform/enterprise_audit/digests.py` (`frz_coverage_artifact(checks, strict=...)`) |
| Record | `docs/project/maintainers/qualification/enterprise_campaign/ECS-S3-03/frz_coverage_digest_record.v1.json`: `manifest_check_count` 91, `default_fallback_check_ids` `[]` |
| Digests | `regenerated_manifest_digest` `81c2635edb720399cb3607ad3a50ebb30c0f5ddece276236cb60587681f1d7ab`; `regenerated_frz_coverage_digest` `0a75fd4a413d3878f29dbf8729d4770e37d90986ba0006b260f17b1ffa4c0b39` |
| Tests | `tests/qualification/enterprise_campaign/s3_03/test_frz_coverage_family_map.py`: `test_every_manifest_check_is_mapped_at_family_level`, `test_seeded_unmapped_check_fails_strict_artifact`, `test_seeded_unmapped_check_fails_certifying_mode` (negative cases), `test_recorded_digests_equal_regenerated`, `test_pin_state_is_recorded_and_held_on_d5` |
| Rerun (this task) | `uv run python -m pytest tests/qualification/enterprise_campaign/s3_03 -q`: 5 passed, exit code 0 (run twice: once plain, once with `--junitxml` for `igx_goal test-record`; both exit 0). Recorded via `igx_goal test-claim` / `test-record` (goal `enterprise-campaign`, epoch 1). |

Resolved: part (a), at family level. All 91 manifest checks map to a family and none uses the default fallback; an unmapped check is refused by strict artifact generation and by certifying mode (proved by the seeded negative tests). The recorded digests equal the regenerated ones.

Not established by this record: that every one of the 60 criteria named in `EDER-F-0175` (families AUD, CTL, DEBT, FRZ, HRN, TRC) has a check mapped at criterion level, and that the 42 PASS checklist rows rest on such checks. The S3-03 map is family-level; this task did not recompute the per-criterion view and does not assert it.

## 3. Part held: exact blocker

- Missing input: decision D-5 (re-promotion of the IIAC baseline pin), request `ECS-S3-03/D5_PIN_DECISION_REQUEST.md`.
- Owner: the deciding authority for D-5 (Operator-reserved; I-8). Not an agent.
- State at the revision: baseline pin `check_manifest_digest = 0fe966e43a10a561c38222b6cff30269e906633e61862d76aa29c1775e691b8b` (`tests/qualification/ent_audit_x/ENTERPRISE_AUDIT_BASELINE.json`) differs from the regenerated `81c2635e...d7ab` (`pin_matches_regenerated: false`). A run against that baseline is refused on manifest-digest drift (fail closed).
- Unblocks it: D-5 decision (recommended in the request: requalify, then re-promote through `scripts/enterprise_audit/iiac_baseline_promotion.py`, signed by the authority). After that, certifying mode can run against the pin bound to the 91-check manifest.
- Also open: the matrix closure criterion (`CLOSED_WITH_EVIDENCE` on TRAIN_PIN or a post-FCS integrated SHA) is unmet; the criterion-level view of section 2 is unverified. Any FRZ row change remains outside this task.

## 4. Disposition (C-DSP)

| Item | Disposition | Evidence link |
|---|---|---|
| EQOA-A6-004 part (a): check-to-family mapping, default fallback | Evidence delivered by ECS-S3-03, rerun here (producer view, awaits V-AUD) | section 2 |
| EQOA-A6-004 part (b) and pin re-promotion | EXACT BLOCKER (not a disposition): D-5 | section 3 |

The finding as a whole stays `PLANNED` in the matrix; this record does not change the matrix or the register. Counts: 1 finding, 1 record, 0 unaccounted, 0 double.
