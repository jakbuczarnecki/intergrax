# AFS-W5-11 - ENT audit baseline archive record

Item: AFS-W5-11 (pre-freeze ENT baseline), step 1, Operator option A (2026-12-17).

## Why

A certifying `run_enterprise_audit.py run --mode FREEZE --bootstrap-candidate` at development tip
`fd023764a` executed 91/91 checks with zero gate failures, but ended BLOCKED/PARTIAL with the single
finding `BASELINE:MANIFEST_DIGEST`. The accepted baseline (`accepted_baseline_sha` `480550d8...`,
`check_manifest_digest` `0fe966e4...`) predates the current check manifest (digest `81c2635e...`).

The engine contradicts itself: it writes the candidate baseline only on a CLEAN run
(`intergrax/platform/enterprise_audit/runner.py`), yet a stale accepted baseline makes every run
non-clean. `intergrax/` is frozen after G2, so the engine is not changed. The Operator approved
option A: archive the stale accepted baseline so the no-baseline bootstrap path applies.

## What moved

- Old path: `tests/qualification/ent_audit_x/ENTERPRISE_AUDIT_BASELINE.json`
- New path: `tests/qualification/ent_audit_x/baselines/ENTERPRISE_AUDIT_BASELINE.480550d8.archived.json`
- sha256 (content unchanged, `git mv`): `8999035269318d4bbd0a6ac611c6718da9c1c6795e8fa5f47476ceb12e7eeadb`
- The one test that pinned the file location
  (`tests/qualification/enterprise_campaign/s3_03/test_frz_coverage_family_map.py`) now reads the archived path.

Evidence of the blocked run (cited only, not copied):
`.tmp/proof/w511/freeze-bootstrap/enterprise_audit_report.json`,
sha256 `dfb345cd156de01bc57871971089b58f42be6afc98566cb8658c56aa3695e471`.

## Consequence

Until a new baseline is promoted, FREEZE without `--bootstrap-candidate` is fail-closed with
`FREEZE:NO_BASELINE`. This is intended.

## Next steps

1. Certifying `--bootstrap-candidate` FREEZE run at the new development tip (writes the candidate baseline).
2. ENT-AUDIT-X IIAC auditor and certifier records.
3. OD-AF-16a delegation.
4. Promotion via `scripts/enterprise_audit/iiac_baseline_promotion.py`.
