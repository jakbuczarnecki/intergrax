# IIAC Operator Decision - ARCH-FREEZE RB-2 activation at G6

Decision ID: IIAC-OD-ARCH-FREEZE-RB2-G6-2026-12-24
Policy version: IIAC-2026-11-05.1
Decision scope: IIAC policy activation (RB-2, OD-AF-12, at G2 = `ac333eac83a428f0db1f986fe63234cfb826320f` only; `product_qualification_sha` = that G2)
Decision status: AUTHORIZED
Audit report digest: 22c6d77cf97f00b6306a3bae738108c5e8569853ed4bd7f1198c1b167bfeaa65

## Evidence (Session B, `stage_id=IIAC-GOV-1`)

- Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (AFS-W4-02)
- G2 `ac333eac83a428f0db1f986fe63234cfb826320f`: pinned by the delegate under OD-AF-51; not ratified by the Operator
- Audited commit and audit execution: `ac333eac83a428f0db1f986fe63234cfb826320f`; evidence and certification publication `ef302ea8da0cba06e340fce1b284d40ffff9bf61` (on `development` through merge commit `4e90347ce6cbb8900ef1be3fac8c2679cbc6fbc1`, pull request 2303)
- Session B dossier: `docs/project/maintainers/qualification/iiac_evidence/ARCH-FREEZE/RB-2/g6/IIAC_ARCH_FREEZE_RB2_G6_SESSION_B_DOSSIER.md` (sha256 `22c6d77cf97f00b6306a3bae738108c5e8569853ed4bd7f1198c1b167bfeaa65`)
- Session B manifest: `docs/project/maintainers/qualification/iiac_evidence/ARCH-FREEZE/RB-2/g6/iiac_audit_session_manifest.ARCH-FREEZE-RB-2.G6.json` (sha256 `ba413fc532d63aed58cf633e1959c89b4df7f4c9e8beeb30da7f015fe9b9ba6c` with the publication fields rebound to `ef302ea8da0cba06e340fce1b284d40ffff9bf61`; the certifier-published bytes had sha256 `f7c2150100394b2d64a3ba595d1b1db8dca5724a488779b32b068f01882af95b`)
- Certifier record: `docs/project/maintainers/qualification/iiac_evidence/ARCH-FREEZE/RB-2/g6/IIAC_CERTIFIER_RECORD_ARCH_FREEZE_RB2_G6.md` (sha256 `ae0d0fe4b7d23cbdafba9673e30e99fe3546cdee155570712f96226d052b2f4d`)
- Findings: `docs/project/maintainers/qualification/iiac_evidence/ARCH-FREEZE/RB-2/g6/IIAC_ARCH_FREEZE_RB2_G6_SESSION_B_FINDINGS.json`
- Handoff record: `docs/project/maintainers/qualification/iiac_evidence/ARCH-FREEZE/RB-2/g6/IIAC_SESSION_HANDOFF_RECORD_ARCH_FREEZE_RB2_G6.md`
- PT-Q02: audit register row "AFS-W4-01 PT-Q02 audit", subject `a73d15ab3..ac333eac8`; verdict PASS of the independent auditor; report `docs/project/maintainers/qualification/arch_freeze_program/audits/PT_Q02_W4_01_AUDIT_a73d15ab3_ac333eac8.md` (sha256 `937c9c1dfad657d4a78d34f7a9b6edb1ca633cdda8b3b28306ecfa69a067d01a`)
- Operator decision record: `docs/project/maintainers/qualification/arch_freeze_program/operator_decisions/OD-AF-12-RB2-ACTIVATION-G6-2026-12-24.md`

## Roles

- Implementer (manifest): `ae4731b86e48c982b`; the other implementer sessions of the delta are listed in the handoff record
- Auditor: `aed9407bdd783b333`
- Certifier: `a52480d181289aa81`
- Activation delegate (transcription only): `a8224400705dd4ee5`; differs from the auditor, the certifier and every implementer session listed in the handoff record

## Scope bound

- RB-2 policy activation at G2 `ac333eac83a428f0db1f986fe63234cfb826320f` only. It ratifies no SHA, covers no R, FCS, M3, ENTRY or closure, and accepts no RESIDUAL.
- The answer was given before the PT-Q02 verdict and before the g6 evidence was published. It was acted on only after both preconditions were true: the PT-Q02 row with verdict PASS is in the audit register, and the g6 evidence is published at `ef302ea8da0cba06e340fce1b284d40ffff9bf61` on `development`.

## Operator signature line

Source: Operator chat decision. Question of the orchestrator (2026-12-23T23:59:13Z), verbatim: "Czy zatwierdzasz OD-AF-12: aktywację RB-2 dla G2 `ac333eac83a428f0db1f986fe63234cfb826320f` z polityką IIAC-2026-11-05.1?" Answer of the Operator (2026-12-24T06:24:45Z), verbatim: "Zatwierdzam OD-AF-12". Transcribed by the activation delegate `a8224400705dd4ee5`.

```text
Approved IIAC policy activation IIAC-2026-11-05.1: operator @ 2026-12-24T06:24:45Z
```
