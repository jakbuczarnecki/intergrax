# IIAC certifier record - ARCH-FREEZE RB-2 at G4 (AFS-W4-02)

- Role: certification-governance-agent, certifier_session_id `a593d3c63c5f0bd15` (distinct from auditor `a30b1a02a1d25822d` and implementer `ae6bb9c8985e6af20`; the activation delegate must differ too).
- Stage: IIAC-GOV-1, policy IIAC-2026-11-05.1, audited G4 `f44172574291fed6d0ed6a34847520c8be439077` (tree `df4659dec984d0e12762edf4bc911668d36648bb`, ancestor of origin/development), prior G3 `eb81d8fd5a9b476288756109799cf27eb298e986`. Re-bind per OD-AF-39.
- Verdict certified: PASS.
- Checks: dossier, findings, test_matrix and audit_scope digests recomputed and equal to the manifest; tree matches; `git diff --stat G3 G4 -- intergrax agents applications scripts` shows only `scripts/qualification/pdc_x_inventory.py` (+2), no product path; `git diff --stat G3 G4 -- scripts/governance` empty (no iiac_*, verify_iiac_*, held_paths or gate file); test counts recorded (a: 117 passed 1 skipped; b: 82 passed); findings 0.
- Binding: implementer and certifier session ids bound; evidence, certification and audit_execution SHAs stay at the audited G4 commit (publication SHA unknown before landing); rebind at publication if required (as at G3).
- Verifiers: verify_iiac_audit_manifest and verify_iiac_role_separation, verify_iiac_audit_manifest PASS; verify_iiac_role_separation PASS.
- Limits: process_enforced; the certifier ran no product tests; activates nothing; sets no ladder rung.
