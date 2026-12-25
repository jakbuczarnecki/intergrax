# ARCH-FREEZE audit register

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md`

Every independent audit of the ARCH-FREEZE program, one row per audit, with its subject, verdict and evidence. A verdict is entered only from a report that exists; a row without a report is `PENDING`.

| Audit | Subject SHA / range | Verdict | Report / evidence |
| --- | --- | --- | --- |
| AFS-W2-06 IIAC validator hardening | `cc84bb637` | PASS | `docs/project/maintainers/qualification/AFS_W2_06_IIAC_VALIDATOR_HARDENING_RECORD.md` |
| AFS-W4-01 PT-Q02 audit | `35fbfa7ff` | FAIL (F1, N1 BLOCKING; F5 MAJOR; N2, F8 INFO) | `audits/PT_Q02_W4_01_AUDIT_35fbfa7ff.md` |
| AFS-W4-01 delta re-audit | `35fbfa7ff..bcb445293` | PASS-WITH-F5-PENDING: F1 and N1 closed; F5 and N3 closed by this PR (register created, pins moved to `bcb445293`); no weakened test or gate | `audits/PT_Q02_W4_01_DELTA_REAUDIT_35fbfa7ff_bcb445293.md` |
| AFS-W4-01 closure confirmation | bcb445293 (G2''), checked at b22aec1d8 | PASS | F1, N1 closed earlier; F5 closed (register and both W4-01 reports committed); N3 closed (G2 and EBH-7 pins = bcb445293, old pins kept as history only); #2125 is docs only, no held path changed; EBH-7 pin tests at b22aec1d8: 153 passed, 1 skipped |
| AFS-W4-02 IIAC-GOV-1 Session B (RB-2) | bcb445293 (G2) | PASS | 0 findings; auditor a0262fe2c163adf02, certifier a2389111d356b3535; manifest RB-2/g2/iiac_audit_session_manifest.ARCH-FREEZE-RB-2.G2.json |
| AFS-W4-01 PT-Q02 audit | `a73d15ab3..ac333eac8` (G2) | PASS | `audits/PT_Q02_W4_01_AUDIT_a73d15ab3_ac333eac8.md` (sha256 `937c9c1dfad657d4a78d34f7a9b6edb1ca633cdda8b3b28306ecfa69a067d01a`; auditor session `a6a2e5eaa43e89142`) |
| AFS-W4-02 IIAC-GOV-1 Session B (RB-2) g6 delta audit | `ac333eac83a428f0db1f986fe63234cfb826320f` (G2) | PASS | Verdict of the independent auditor, copied from the dossier at `ef302ea8da`: `../iiac_evidence/ARCH-FREEZE/RB-2/g6/IIAC_ARCH_FREEZE_RB2_G6_SESSION_B_DOSSIER.md` (sha256 `22c6d77cf97f00b6306a3bae738108c5e8569853ed4bd7f1198c1b167bfeaa65`; auditor session `aed9407bdd783b333`) |
| AFS-W4-01 PT-Q02 audit | `a73d15ab3..f8085e40f` (G2) | PASS | `audits/PT_Q02_W4_01_AUDIT_a73d15ab3_f8085e40f.md` (sha256 `14d77662890a3c09530529cda890734e483f11ee1e7d7abaace3e4a135065037`; auditor session `a6a2e5eaa43e89142`) |
| AFS-W4-01 PT-Q02 audit | `a73d15ab3..75879377930b61c29c420ae3ab7aad2db47abc4e` (G2) | PASS | `audits/PT_Q02_W4_01_AUDIT_a73d15ab3_758793779.md` (sha256 `e705fe9e8b6c672cd4266cd6684235794f04d439a36028aa66aab9b29d2f7778`; auditor session `a6a2e5eaa43e89142`) |
| AFS-W4-02 IIAC-GOV-1 Session B (RB-2) g8 delta audit | `75879377930b61c29c420ae3ab7aad2db47abc4e` (G2) | PASS | 0 BLOCKER, CRITICAL or MAJOR; 1 MINOR (F-G8-01); 5 INFO. Dossier `../iiac_evidence/ARCH-FREEZE/RB-2/g8/IIAC_ARCH_FREEZE_RB2_G8_SESSION_B_DOSSIER.md` (sha256 `4ccbcb0dc4437e9a00898e27f89461e28ae44789394f009c7dcfb81871ac8187`; auditor session `aed9407bdd783b333`) |
| AFS-W4-02 IIAC-GOV-1 RB-2 g8 certification | `75879377930b61c29c420ae3ab7aad2db47abc4e` (G2) | PASS certified, with limitations; the certification performs no activation (activation: next row) | `../iiac_evidence/ARCH-FREEZE/RB-2/g8/IIAC_CERTIFIER_RECORD_ARCH_FREEZE_RB2_G8.md` (sha256 `cde4c19f4138b167b7f1aa22333aaa1d05c8146aca9c752405f44de68f553e42`; certifier session `af5b38df1f95e3317`); manifest `iiac_audit_session_manifest.ARCH-FREEZE-RB-2.G8.json`. Assurance `process_enforced`. Limitations: LIM-scope, LIM-ladder, LIM-activation, LIM-binding, LIM-handoff, LIM-delegate-separation, LIM-launcher, LIM-reading, LIM-commit-attribution, LIM-tests, LIM-known-red, LIM-publication (full text in the manifest) |
| AFS-W4-02 RB-2 g8 policy activation | `75879377930b61c29c420ae3ab7aad2db47abc4e` (G2) | ACTIVATED (RB-2 policy only; no R, FCS, M3, ENTRY, closure or RESIDUAL) | P1 `70e2f27fbcbf79b807cb9bf04ec0fcdb15e8d745`, phase 2 `e1e44ad2f24916e84a1274033b0e51b6302b3744`; OD file `../IIAC_OD_ACTIVATION_ARCH_FREEZE_RB2_G8_2026-12-25.md`; record `../IIAC_POLICY_ACTIVATION_RECORD.json`; evidence and certification publication `2b4ee04f91cc36926258859e05a5866c601db13e`; activation delegate `a8224400705dd4ee5` |

The effective W4-01 delta verdict is PASS (#2125 merged as b22aec1d8).
