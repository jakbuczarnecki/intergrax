# IIAC ARCH-FREEZE RB-2 G4 Session B - Independent Audit Dossier (`stage_id=IIAC-GOV-1`)

| Field | Value |
|---|---|
| Role | Independent IIAC Auditor, Session B (not implementer, certifier or activation delegate) |
| auditor_session_id | `a30b1a02a1d25822d` |
| Mandate | AFS-W4-02, RB-2 re-bind: G4 audit scope (new G2, OD-AF-39) |
| Audited commit | `f44172574291fed6d0ed6a34847520c8be439077` (ancestor of origin/development; audit branch `rb2-audit-g4`) |
| Audited tree | `df4659dec984d0e12762edf4bc911668d36648bb` |
| Previous audited G (RB-2 at G3) | `eb81d8fd5a9b476288756109799cf27eb298e986` |
| Policy | `IIAC-2026-11-05.1` |
| Verdict | **PASS** |

## 1. Authority
Read-only audit in an own worktree. Nothing committed or pushed; only files under `.tmp/` written.

## 2. Product paths
`git diff --stat eb81d8fd5a9b476288756109799cf27eb298e986 f44172574291fed6d0ed6a34847520c8be439077 -- intergrax agents applications`: empty. No product file changed between G3 and G4 (19 commits are docs, records, tests and one script). Hence no product path can alter an IIAC verdict path.

## 3. IIAC material paths
`git diff --stat eb81d8fd5a9b476288756109799cf27eb298e986 f44172574291fed6d0ed6a34847520c8be439077 -- scripts`: 1 file, `scripts/qualification/pdc_x_inventory.py` (+2: `("SECURITY_ARCHITECTURE","PDC-D6")` doc-domain rule and the `SECURITY_ARCHITECTURE.md` architecture link of PDC-D6). It is a PDC-X closed-world inventory mapping; no `scripts/governance` module references it (grep), it is not in the IIAC verifier chain.

**No IIAC governance file changed**: `scripts/governance/iiac_*.py`, `verify_iiac_*.py`, `held_paths.py`, `iiac_activation_gate.py` are identical between G3 and G4. Of the replayed test files none changed either.

Other non-docs changes (tests, outside IIAC chain): `tests/qualification/config_x/` (2), `tests/qualification/qual_x/` (4), `tests/qualification/tenant_x/_final_production_delta.py`, `tests/unit/governance/test_claude_surface_unchanged.py` (surface hash re-pin, not an IIAC test). Docs-side changes touching IIAC material: `IIAC_POLICY_ACTIVATION_RECORD.json` (G3 activation recorded by the delegate, not by this auditor), `held_path_freeze.v1.json` (+4/-1), the G3 evidence set and the OD-activation record. The activation verifier at G4 accepts them (IN_FORCE from e9115ff0d9, product IN_FORCE_PRODUCT_CERTIFIED).

## 4. Test matrix
See `test_matrix.txt`. (a) exit 0, 117 passed, 1 skipped (symlink creation unavailable, as at G3), 401.00s. (b) exit 0, 82 passed, 167.35s. `verify_iiac_policy_activation`: exit 0.

## 5. Findings
None (0 BLOCKER, 0 CRITICAL, 0 MAJOR, 0 MINOR). Observations (not findings): the manifest implementer and certifier session ids and publication SHAs are bound by the certifier at publication; `verify_iiac_manifest_artifacts.py` reads artifact bytes from a git commit, so it can only run after the set is published.
