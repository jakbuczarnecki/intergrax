# IIAC ARCH-FREEZE RB-2 G2 Session B - Independent Audit Dossier (`stage_id=IIAC-GOV-1`)

| Field | Value |
|---|---|
| Role | Independent IIAC Auditor, Session B (not implementer, certifier or activation delegate) |
| auditor_session_id | `a0262fe2c163adf02` |
| Mandate | AFS-W4-02, RB-2 step a: G2 audit scope (`audit_scope.json` on c9a9fd0620bb) |
| Audited commit | `bcb445293091656b47c22d6589b23398c0c23666` (G2) |
| Audited tree | `bd817062afc0ebf386374893b38ecc1d179f96b0` |
| Compare base | `6d88e7e381a9254ba2290d228ff741745fff3fec` |
| Policy | `IIAC-2026-11-05.1` |
| Verdict | **PASS** |

## 1. Authority
Read-only audit in worktree on branch `afs-w4-02/sessionb` at G2. Nothing committed or pushed, no tracked file modified.

## 2. Product paths (1272 files, intergrax/ agents/ applications/, base 6d88e7e38..G2)
Audited by PT-Q02 at G2: `PT_Q02_W4_01_AUDIT_35fbfa7ff.md` and `PT_Q02_W4_01_DELTA_REAUDIT_35fbfa7ff_bcb445293.md` (origin/development), plus the closure confirmation PASS at G2 bcb445293 (checked at b22aec1d8). Verified: `git diff --stat 35fbfa7ff bcb445293 -- intergrax agents applications` is empty, so no product change lies between the PT-Q02 audited SHA and G2; both SHAs are ancestors of G2. Evidence reused, not re-audited.

## 3. IIAC material paths
`git diff d3423efbb bcb445293 -- scripts/governance/iiac_activation_gate.py scripts/governance/iiac_common.py scripts/governance/verify_iiac_policy_activation.py` is empty; `git diff --stat d3423efbb bcb445293 -- scripts` is empty. No change to the material paths after the last Session B audit (d3423efbb), hence no guard weakened. The five governance test files replayed below are also unchanged since d3423efbb. Other changes after d3423efbb (activation record rebind, held-path freeze re-pin, SHA ladders, ebh_7 pins and constants, conftest.py, testing_support/pytest_environment_preflight.py, test_pfp, new preflight test) are outside the IIAC material paths; PT-Q02 delta re-audit found no weakened test or gate.

## 4. Test matrix
See `test_matrix.txt`. (a) 117 passed, 1 skipped (symlink unavailable on Windows); (b) 82 passed. No failures; ACT-N11 no longer fails because the activation was rebound to iiac_common.py (d3423efbb) before G2.

## 5. Findings
None (0 BLOCKER, 0 CRITICAL, 0 MAJOR, 0 MINOR).
