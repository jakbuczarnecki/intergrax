# ARCH-FREEZE audit register

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md`

Every independent audit of the ARCH-FREEZE program, one row per audit, with its subject, verdict and evidence. A verdict is entered only from a report that exists; a row without a report is `PENDING`.

| Audit | Subject SHA / range | Verdict | Report / evidence |
| --- | --- | --- | --- |
| AFS-W2-06 IIAC validator hardening | `cc84bb637` | PASS | `docs/project/maintainers/qualification/AFS_W2_06_IIAC_VALIDATOR_HARDENING_RECORD.md` |
| AFS-W4-01 PT-Q02 audit | `35fbfa7ff` | FAIL (F1, N1 BLOCKING; F5 MAJOR; N2, F8 INFO) | `audits/PT_Q02_W4_01_AUDIT_35fbfa7ff.md` |
| AFS-W4-01 delta re-audit | `35fbfa7ff..bcb445293` | PASS-WITH-F5-PENDING: F1 and N1 closed; F5 and N3 closed by this PR (register created, pins moved to `bcb445293`); no weakened test or gate | `audits/PT_Q02_W4_01_DELTA_REAUDIT_35fbfa7ff_bcb445293.md` |

With this PR the effective W4-01 delta verdict is PASS, subject to this PR merging.
