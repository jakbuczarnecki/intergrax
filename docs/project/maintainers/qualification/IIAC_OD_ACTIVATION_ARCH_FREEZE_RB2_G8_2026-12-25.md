# IIAC Operator Decision - ARCH-FREEZE RB-2 activation at G8

Decision ID: IIAC-OD-ARCH-FREEZE-RB2-G8-2026-12-25
Policy version: IIAC-2026-11-05.1
Decision scope: IIAC policy activation (RB-2, OD-AF-12, at the final G2 = `75879377930b61c29c420ae3ab7aad2db47abc4e` only; `product_qualification_sha` = that G2)
Decision status: AUTHORIZED
Audit report digest: 4ccbcb0dc4437e9a00898e27f89461e28ae44789394f009c7dcfb81871ac8187

## Authority

- [`OD-AF-75`](./arch_freeze_program/operator_decisions/OD-AF-75-OPERATOR-OPTION-A-PR-2317-2026-12-25.md), decided point 2: the G2 pin record OD-AF-74 and OD-AF-12 for G2 `75879377930b61c29c420ae3ab7aad2db47abc4e` are ratified.
- The Operator's whole answer (2026-12-25T19:41:37Z), verbatim: "Opcja A". The option text put to the Operator (English translation in OD-AF-75) reads: "you ratify, in your own words, the EC03 exception, the pin OD-AF-74 and OD-AF-12 for G2 `7587937793`, ...". The Operator gave no wording beyond the two words.
- OD-AF-75 does not name the policy version. `IIAC-2026-11-05.1` is the policy of the OD-AF-12 activation line and of the g8 manifest and certifier record.
- The answer preceded the Session B g8 audit (as stated by the campaign orchestrator; the dossier carries no time of day). It is not an approval of the audit result.
- The signature line below is the activation gate's form for this approval, written by the activation delegate with the time of the answer. It is not a quotation of the Operator.
- The earlier record `arch_freeze_program/operator_decisions/OD-AF-12-RB2-ACTIVATION-G8-2026-12-25.md` (OD-AF-67) concerns the superseded G2 `4b391807e539938e657ce26c9d7db6d03ec3a296` and is not the basis of this activation.

## Evidence (Session B, `stage_id=IIAC-GOV-1`)

- Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (sections 1.8a, 1.8b phase C, AFS-W4-02)
- G2 `75879377930b61c29c420ae3ab7aad2db47abc4e`: pinned by the delegate under OD-AF-51 (record OD-AF-74), ratified by the Operator (record OD-AF-75)
- Audited commit and audit execution: that G2; evidence and certification publication `2b4ee04f91cc36926258859e05a5866c601db13e`
- Session B verdict (auditor's): PASS. Certifier's verdict: "PASS, with the limitations below"
- Dossier: `docs/project/maintainers/qualification/iiac_evidence/ARCH-FREEZE/RB-2/g8/IIAC_ARCH_FREEZE_RB2_G8_SESSION_B_DOSSIER.md` (sha256 `4ccbcb0dc4437e9a00898e27f89461e28ae44789394f009c7dcfb81871ac8187`)
- Manifest: `docs/project/maintainers/qualification/iiac_evidence/ARCH-FREEZE/RB-2/g8/iiac_audit_session_manifest.ARCH-FREEZE-RB-2.G8.json` (sha256 `5e5cb6bb37cf92cbc3a2186c7a55cba776ffa9db91c260eea674fc8c1a672cfd` with the publication fields rebound; the certifier-published bytes had sha256 `a195abc52772993b439fac70bf6ca8960247fef504c64a21ca9c4b6c41ad293a`)
- Certifier record: `docs/project/maintainers/qualification/iiac_evidence/ARCH-FREEZE/RB-2/g8/IIAC_CERTIFIER_RECORD_ARCH_FREEZE_RB2_G8.md` (sha256 `cde4c19f4138b167b7f1aa22333aaa1d05c8146aca9c752405f44de68f553e42`)
- Findings: `docs/project/maintainers/qualification/iiac_evidence/ARCH-FREEZE/RB-2/g8/IIAC_ARCH_FREEZE_RB2_G8_SESSION_B_FINDINGS.json`
- Handoff record: `docs/project/maintainers/qualification/iiac_evidence/ARCH-FREEZE/RB-2/g8/IIAC_SESSION_HANDOFF_RECORD_ARCH_FREEZE_RB2_G8.md` (sha256 `3189e708d178f1a7b3bae4df1eb8431ec6ed160b627c90cd993c8cc62cbcdc69`)
- PT-Q02: verdict PASS of the independent auditor, report `docs/project/maintainers/qualification/arch_freeze_program/audits/PT_Q02_W4_01_AUDIT_a73d15ab3_758793779.md` (sha256 `e705fe9e8b6c672cd4266cd6684235794f04d439a36028aa66aab9b29d2f7778`)

## Roles

- Implementer (manifest): `local_2e2df04f-45b2-4ee3-8bba-79fe950ca07e`
- Auditor: `aed9407bdd783b333`
- Certifier: `af5b38df1f95e3317`
- Activation delegate: `a8224400705dd4ee5`; differs from the implementer of the manifest, the auditor, the certifier and the pin delegate `local_c1bf33ea-94f4-4b21-8fdb-e94cbb991fd1`. It was also the g6 activation delegate and the author of the g6 TENANT-X re-pin (a `tests/` change), and it was launched by the campaign orchestrator that is the pin delegate.

## Limitations carried from the certifier

- LIM-scope: IIAC-GOV-1 RB-2 qualification at this G2 only.
- LIM-ladder: the certification sets no ARCH-FREEZE ladder rung and performs no activation.
- LIM-activation: the activation delegate must differ from the certifier and from every implementer session.
- LIM-binding: the delta was produced by several implementer agents; `implementation_session_id` holds only the session recorded in the descriptions of PR 2317 and PR 2330; no full implementer agent list was available to the auditor or the certifier.
- LIM-handoff: the certifier bound the two session ids in the handoff record after the auditor's hand-over (sha256 before `75d273b38729bb4e542c9559600b6504aadee3e7879cdfd922c0425f34bf0d0a`, after `3189e708d178f1a7b3bae4df1eb8431ec6ed160b627c90cd993c8cc62cbcdc69`).
- LIM-delegate-separation: the gate compares the delegate with the single `implementation_session_id` only; separation from other implementer sessions is a process obligation.
- LIM-launcher: the auditor was launched by the campaign orchestrator session that is also the G2 pin delegate.
- LIM-reading: the audit did not read every diff line.
- LIM-commit-attribution: commits carry no session ids, so which implementer session produced which commit cannot be verified.
- LIM-tests: the certifier ran no tests; the audit did not execute the targeted product tests of the delta.
- LIM-known-red: F-G8-01 was red at G2 and is repaired on `development` by PR 2333 (tests only), after G2; no test result at G2 is changed by that repair.
- LIM-publication: the publication SHAs held the G2 as placeholders and were rebound by the activation delegate to the publication commit.
- Audited and audit execution SHAs are equal, so the validators did not exercise the product write-surface diff; neither validator binds digests to file bytes.
- `process_enforced` assurance level.

## Scope bound

RB-2 policy activation at G2 `75879377930b61c29c420ae3ab7aad2db47abc4e` only. It covers no R, FCS, M3, ENTRY or closure, accepts no RESIDUAL and changes no review verdict.

## Operator signature line

```text
Approved IIAC policy activation IIAC-2026-11-05.1: operator @ 2026-12-25T19:41:37Z
```
