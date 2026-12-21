# IIAC ARCH-FREEZE RB-2 G5 Session B - Independent Audit Dossier (`stage_id=IIAC-GOV-1`)

| Field | Value |
|---|---|
| Role | Independent IIAC Auditor, Session B (not implementer, certifier or activation delegate) |
| auditor_session_id | `ac51cd048bc553f11` |
| Mandate | AFS-W7-05, RB-2 re-bind: G5 audit scope (G5 pin is a proposal awaiting Operator ratification) |
| Audited commit | `a07699795568a1778e1e7a49528eaccc4d3ee721` (PR #2265, branch `afs-w7-05-secret-tool-fix`; audit branch `rb2-audit-g5`) |
| Audited tree | `4a3d510c0bc9ff22f3abbd9fd9d177b4d765d1d8` |
| Previous audited G (RB-2 at G4) | `f44172574291fed6d0ed6a34847520c8be439077` |
| Policy | `IIAC-2026-11-05.1` |
| Verdict | **PASS** |

## 1. Authority
Read-only audit in an own worktree. Nothing committed or pushed; only files under `.tmp/` written. The G5 pin is a proposal; this dossier does not state it is ratified.

## 2. Product paths (G4..G5)
`git diff --stat G4 G5 -- intergrax agents applications`: 8 files, +112/-54, all under `intergrax/` (none under `agents/` or `applications/` top level). Assessment from the diff, each for IIAC authority impact:
- `intergrax/applications/_shared/declarative_tool_wiring.py`: product profile treated fail-closed (`wiring_fails_closed`) for per-agent tool grants. Runtime tool authorization for products; no IIAC verdict, manifest, role-separation or activation code path. No impact.
- `intergrax/applications/_shared/integration_tool_profile.py`: import reordering and `SECRETS_STORE` mapped to no auto-enabled tool ids (narrowing). Tool-profile mapping; no IIAC reference. No impact.
- `intergrax/skills/providers/platform/manifests.py`, `platform.secret_admin/USAGE.md`, `platform.secrets_flags/USAGE.md`: description and doc wording (presence-only). No impact.
- `intergrax/tools/providers/platform/bundle.py`: tool descriptions and import order. No impact.
- `intergrax/tools/providers/platform/contracts.py`: `MaskedSecretStr` (per-process HMAC mask), presence-only get output. Tool contract hardening; no IIAC dependency. No impact.
- `intergrax/tools/providers/platform/service.py`: tenant-scoped secret path, fail-closed without tenant, presence-only get. Tool behaviour; no IIAC dependency. No impact.
Cross-check: grep of `scripts/governance` and `.github` for these modules (platform tools, integration_tool_profile, declarative_tool_wiring, generate_sk_exp2_usage, scaffold_sk_exp4, pdc_x_requirements) returns nothing, so no IIAC verifier, gate or workflow consumes a changed file. No unassessed IIAC-impacting change.

## 3. Scripts, .github, build files
`git diff --stat G4 G5 -- scripts .github`: 3 files, +7/-7: `scripts/docs/generate_sk_exp2_usage.py` and `scripts/maintenance/scaffold_sk_exp4.py` (wording generators matching the USAGE text), `scripts/qualification/pdc_x_requirements.py` (PDC-X requirement text strings). `.github`, `pyproject.toml`, `uv.lock`: empty diff. No IIAC protocol doc path in the product/script delta.

**No IIAC governance file changed**: `scripts/governance/iiac_*.py`, `verify_iiac_*.py`, `held_paths.py`, `iiac_activation_gate.py` are identical between G4 and G5 (`git diff --name-only` shows none of them). Docs-side changes since G4 include the G4 evidence set (published by the certifier, not by this auditor).

## 4. Test matrix
See `test_matrix.txt`. (a) exit 0, 117 passed, 1 skipped (symlink creation unavailable, as at G4), 671.90s. (b) exit 0, 82 passed, 299.87s. (a) and (b) ran concurrently. `verify_iiac_policy_activation`: exit 0, output verbatim in the matrix.

## 5. Findings
None (0 BLOCKER, 0 CRITICAL, 0 MAJOR, 0 MINOR). Observations (not findings): (1) the activation verifier at G5 prints `IN_FORCE_PRODUCT_NOT_CERTIFIED (8 product paths since eb81d8fd5a9b476288756109799cf27eb298e986)`: the recorded product qualification pin is still eb81d8f, so the 8 product paths are exactly the delta this re-bind is meant to cover; the pin move to G5 is for the Operator or activation delegate. (2) Evidence, certification and manifest publication SHAs are set to the audited commit (as in the G4 precedent, since the set is published later); implementer and certifier session ids are bound by the certifier at publication.
