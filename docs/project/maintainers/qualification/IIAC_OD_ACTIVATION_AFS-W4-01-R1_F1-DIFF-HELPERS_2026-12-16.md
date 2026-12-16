# IIAC Operator Decision — AFS-W4-01-R1 F1 Diff Helper Fix (ACT-N11 rebind)

Decision ID: IIAC-OD-AFS-W4-01-R1-F1-DIFF-HELPERS-2026-12-16
Policy version: IIAC-2026-11-05.1
Decision scope: IIAC policy activation (rebind after the AFS-W4-01-R1 F1 fix: `scripts/governance/iiac_common.py` is a material governance path, so ACT-N11 requires a fresh Session B audit and a rebound activation record; `product_qualification_sha` stays `6d88e7e381a9254ba2290d228ff741745fff3fec`)
Decision status: AUTHORIZED
Audit report digest: 300982a2adcbd4d05b755a8d14ccb74fb654d68349818f5a3fac4a4d9649f296

## Evidence (Session B, `stage_id=IIAC-GOV-1`)

- Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md`
- Audited commit: `d3423efbbb2de211c3a1efa07d08d4d98019dfc9` (tree `4371880f47750ea6974eedeea739de946acb20d8`), compare base `ff53bf92701d929eac99d813ae75608bf332cbc2`
- Session B dossier: `docs/project/maintainers/qualification/iiac_evidence/AFS-W4-01/f1_diff_helpers/IIAC_AFS_W4_01_F1_SESSION_B_DOSSIER.md`
- Session B manifest: `docs/project/maintainers/qualification/iiac_evidence/AFS-W4-01/f1_diff_helpers/iiac_audit_session_manifest.AFS-W4-01-R1.f1.json`
- Findings: `docs/project/maintainers/qualification/iiac_evidence/AFS-W4-01/f1_diff_helpers/IIAC_AFS_W4_01_SESSION_B_FINDINGS.json` (verdict PASS, no findings)
- Handoff record: `docs/project/maintainers/qualification/iiac_evidence/AFS-W4-01/f1_diff_helpers/IIAC_SESSION_HANDOFF_RECORD_AFS_W4_01.md`

## Scope bound

- The audited change is limited to `iiac_common.py` (`paths_changed_between` and `product_paths_changed_between` rebuilt on `changed_paths_strict`) and two test files.
- Until the activation record is rebound, `--require-in-force` reports ACT-N11 on `scripts/governance/iiac_common.py` (expected).
- Supplemental activation; sets no ARCH-FREEZE ladder rung (`G2`/`R`/`FCS`/`M3`), not RB-2.

## Operator signature line

Source: Operator chat decision B1 of the ARCH-FREEZE batch B1-B7 (verbatim "Akceptuję B1–B7", 2026-12-16T12:19:52+01:00), accepting this IIAC rebind after the Session B PASS. Transcribed by the coordinator session (2507f248-c217-445f-bb9b-cff9fc52ab09).

```text
Approved IIAC policy activation IIAC-2026-11-05.1: operator @ 2026-12-16T12:19:52+01:00
```
