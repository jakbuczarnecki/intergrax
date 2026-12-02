# IIAC Operator Decision — Supplemental ACT-N11 Scope Correction (T-IGX-100-A W3.3)

Decision ID: IIAC-OD-T-IGX-100-A-ACT-N11-SCOPE-2026-12-02
Policy version: IIAC-2026-11-05.1
Decision scope: IIAC policy activation (supplemental rebind for T-IGX-100-A W3.2 ACT-N11 scope correction — narrow ACT-N11 to material governance paths, add `product_qualification_sha` pinned to `6d88e7e381a9254ba2290d228ff741745fff3fec`)
Decision status: PREPARED
Audit report digest: d78bad41d3fac3b0580a821c45d354cbb079cf088f4f47c68a8a5333adcc7937

## Evidence (Session B, `stage_id=IIAC-GOV-1`)

- Ticket: `governance/tickets/T-IGX-100-A.md`
- Design memo: `docs/project/maintainers/qualification/IIAC_ACT_N11_SCOPE_CORRECTION.md`
- Audited commit: `84a481e5bd995e4da8437a27c72934baa5c0866d` (tree `8aa1e097b4306abfb8196e8d282e89fb7d982dc5`)
- Session B dossier: `docs/project/maintainers/qualification/iiac_evidence/T-IGX-100-A/act_n11_scope_correction/IIAC_ACT_N11_SCOPE_CORRECTION_SESSION_B_DOSSIER.md`
- Session B manifest: `docs/project/maintainers/qualification/iiac_evidence/T-IGX-100-A/act_n11_scope_correction/iiac_audit_session_manifest.T-IGX-100-A.w33.json`
- Findings (indings_digest 9b45f15f0958269f796658a8d2d2c6bdb166aeade2bca2c3e2ad8842d2709704 after certifier ACT-N15 correction): `docs/project/maintainers/qualification/iiac_evidence/T-IGX-100-A/act_n11_scope_correction/IIAC_W3_SESSION_B_FINDINGS.json`
- Handoff record: `docs/project/maintainers/qualification/iiac_evidence/T-IGX-100-A/act_n11_scope_correction/IIAC_SESSION_HANDOFF_RECORD_W33.md`

## Operator decisions bound (E-1–E-4)

- **E-1:** `product_qualification_sha` = `6d88e7e381a9254ba2290d228ff741745fff3fec` (absent = `NOT_CERTIFIED`).
- **E-2:** W3.2 real-HEAD failures limited to `ACT-N11 stale audit after material governance change` on the 3 W3.2 material files; integration order deviation (merged at `84a481e5b` before W3.3) accounted for.
- **E-3:** Supplemental activation; sets no ARCH-FREEZE ladder rung (`G2`/`R`/`FCS`/`M3`), not RB-2.
- **E-4:** Stale prose in `iiac_baseline_promotion.py:5-7` and `pdc_x_wbs.py:1325` deferred.

## Operator signature line (**EMPTY — Operator only**)

Change `Decision status: PREPARED` to `Decision status: AUTHORIZED` and fill the exact timestamp below before Phase-1 activation:

```text
Approved IIAC policy activation IIAC-2026-11-05.1: operator @ ________________
```
