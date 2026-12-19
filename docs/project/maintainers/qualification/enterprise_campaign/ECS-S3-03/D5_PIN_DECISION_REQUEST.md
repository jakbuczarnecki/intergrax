# ECS-S3-03: decision request D-5 (IIAC pin re-promotion)

Status: HELD. Exact blocker naming D-5 (freeze rungs, repository settings, IIAC entry into force, Path B).

## Finding

- The FRZ coverage map is complete at family level: 91 manifest checks, 0 default-fallback checks. Strict artifact generation and certifying runs refuse an unmapped check (tests in `tests/qualification/enterprise_campaign/s3_03/`).
- The accepted baseline pins `check_manifest_digest = 0fe966e4...1b8b` (`tests/qualification/ent_audit_x/ENTERPRISE_AUDIT_BASELINE.json`, accepted SHA `480550d8...`). The regenerated digest of the current manifest is `81c2635e...d7ab`. They differ because the manifest changed after the baseline was accepted. Regenerated digests are recorded in `frz_coverage_digest_record.v1.json`.
- While the pin differs, a run against that baseline is refused with a manifest-digest drift (`assert_baseline_manifest_digest_current`). Mapping changes alter no FRZ status; this task promotes no FRZ row.

## Options

1. Re-promote the baseline pin to the regenerated digest through the existing promotion tool (`scripts/enterprise_audit/iiac_baseline_promotion.py`), signed by the deciding authority.
2. Requalify first (fresh certifying run, new accepted baseline SHA), then re-promote.
3. Hold the pin; certifying runs against the baseline keep refusing on digest drift (fail-closed).

## Recommendation

Option 2 then option 1 in one decision: the digest changed with the manifest, so the pin should move together with a fresh accepted baseline SHA, not by a digest edit alone.

## Consequence

- Options 1/2: certifying mode can run against the pin again, bound to the 91-check manifest. No FRZ row changes by itself.
- Option 3: no change; fail-closed on drift continues.
- This task edits no baseline, acceptance record or FRZ row. Needs the deciding authority (D-5); not taken by an agent.
