# IIAC Operator Decision - ARCH-FREEZE RB-2 activation at G9

Decision ID: IIAC-OD-ARCH-FREEZE-RB2-G9-2026-12-28
Policy version: IIAC-2026-11-05.1
Decision scope: IIAC policy activation (RB-2, OD-AF-12, at the final G2 = `4d605cc0ce7ed1a469ee4b9a42441a91e411d999` only; `product_qualification_sha` = that G2)
Decision status: AUTHORIZED
Audit report digest: c31376717e7b95020d81ced5229e208f02c079cd9fafed7196e72b9ee11036da

## Authority

Runbook g9 step 14 (`arch_freeze_program/continuation/FINAL_CERTIFICATION_RUNBOOK_G9.md`), statement text in `IIAC_OD_ACTIVATION_ARCH_FREEZE_RB2_G9_DRAFT.md`.

The question, put to the Operator by the orchestrating desktop session at 2026-12-28T20:25:46Z, directly under this sentence:

> OD-AF-12: I approve activation of IIAC policy IIAC-2026-11-05.1 (RB-2) at G2 = 4d605cc0ce7ed1a469ee4b9a42441a91e411d999, on the g9 Session B audit and certification.

verbatim:

> Zatwierdzasz aktywację OD-AF-12 dla tego G2?

In English: "Do you approve the OD-AF-12 activation for this G2?"

The Operator's whole answer (2026-12-28T21:05:15Z, human-origin message), verbatim:

> Zatwierdzam aktywację

In English: "I approve the activation".

- The activation delegate read the question and the answer in the local session transcript `c1bf33ea-94f4-4b21-8fdb-e94cbb991fd1`; no other human message lies between them. The transcript is not tracked in git.
- The Operator did not repeat the sentence in his own message. The approval is his assent to the question that followed it.
- The answer followed the g9 Session B audit and the certification PASS (PR 2381, merged as `5fb67accd5bd26ef3334b133da28e271c9683e1e`), as the draft statement requires.
- [`OD-AF-100`](./arch_freeze_program/operator_decisions/OD-AF-100-ONE-FINAL-CERTIFICATION-RUN-CONSENT-2026-12-28.md) is not the basis of this activation.
- The answer does not ratify the G2 pin record OD-AF-99 (runbook step 13, optional, not given).
- The signature line below is the activation gate's form for this approval, written by the activation delegate with the time of the answer. It is not a quotation of the Operator.

## Evidence (Session B, `stage_id=IIAC-GOV-1`)

- Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (sections 1.8a, 1.8b phase C, AFS-W4-02)
- G2 `4d605cc0ce7ed1a469ee4b9a42441a91e411d999`: pinned by the delegate under OD-AF-51 (record OD-AF-99), not ratified by the Operator
- Audited commit and audit execution: that G2; evidence and certification publication `5fb67accd5bd26ef3334b133da28e271c9683e1e`
- Session B verdict (auditor's): PASS (dossier section 13). Certifier's verdict: PASS (certifier record entry 2), with the manifest limitations
- Directory: `docs/project/maintainers/qualification/iiac_evidence/ARCH-FREEZE/RB-2/g9/`
- Dossier: `IIAC_ARCH_FREEZE_RB2_G9_SESSION_B_DOSSIER.md` (sha256 `c31376717e7b95020d81ced5229e208f02c079cd9fafed7196e72b9ee11036da`)
- Manifest: `iiac_audit_session_manifest.ARCH-FREEZE-RB-2.G9.json` (sha256 `77fb084e776e1b015d305dd6a5e7937a79a71b4a808739322fde4518b9b61237` with the publication fields rebound; the certifier-published bytes had sha256 `87e5b5a982378f4f5e76a9f030ecd916f750969220d00d09a647eb2a13c8cbf3`)
- Certifier record: `IIAC_CERTIFIER_RECORD_ARCH_FREEZE_RB2_G9.md` (sha256 `ccc09a177bbb2e6010c063a30cff3349b6637ee03d5a4e9ab54d266f18930474`)
- Findings: `IIAC_ARCH_FREEZE_RB2_G9_SESSION_B_FINDINGS.json` (sha256 `d0b72970206b9ebff7c0ae5d1684c011523ea82cb9478a346e32cb5d57693967`)
- Handoff record: `IIAC_SESSION_HANDOFF_RECORD_ARCH_FREEZE_RB2_G9.md` (sha256 `e11a8653b81ef5bef1abedd90c5b3df54077cd5afaa51bf0ad36e3c14923da76`)
- PT-Q02: verdict PASS of the independent auditor, report `docs/project/maintainers/qualification/arch_freeze_program/audits/PT_Q02_W4_01_AUDIT_a73d15ab3_4d605cc0c.md` (sha256 `5afbfcccd6ff61b0cba2f69ec5464e544b53ce2c890765c4fb22da806a3f61a1`)

## Roles

- Implementer (manifest): `local_2e2df04f-45b2-4ee3-8bba-79fe950ca07e`
- Auditor: `a72fedbe2adc2de34`
- Certifier: `a54e70f22dfe60e47`
- Activation delegate: `a64ed55417c063846` (sub-agent, worktree `agent-a64ed55417c063846`); differs from the implementer of the manifest, the auditor, the certifier and the pin delegate. It is not an implementer of the audited product change.
- Launch relation: the activation delegate, the auditor and the certifier are sub-agents launched by one desktop session, the orchestrator. That session's host id `local_2e2df04f-45b2-4ee3-8bba-79fe950ca07e` is the recorded `implementation_session_id`, and its CLI session id `c1bf33ea-94f4-4b21-8fdb-e94cbb991fd1` is the id recorded as campaign orchestrator and pin delegate. The delegate's process environment carries both values as inherited host context. The same session put the OD-AF-12 question and wrote the delegate's brief. The separation is between sub-agent identities and contexts only, at the `process_enforced` level.

## Limitations carried from the certifier

The manifest limitations apply as written. In particular:

- LIM-accepted-red: R17 and PT-V04 are red, not green. OD-AF-104 accepts them for PT-Q02 only, until the M3 re-pin, for this G2 only. Seven further PT-Q02 rows are accepted by OD-AF-101 without a run or demonstration.
- LIM-order: PT-Q02 read PASS after the Session B replay and after the first certifier entry, not before runbook step 11.
- LIM-segmented: the replay is three runs at two heads, accepted for runbook step 11 by OD-AF-103 only.
- LIM-launcher and LIM-delegate-separation: see Roles; the gate compares the delegate with the single `implementation_session_id` only.
- LIM-operator-statement: OD-AF-103 and OD-AF-104 are agent records of chat answers; this record is one too.
- LIM-commit-attribution, LIM-reading, LIM-tests: as written in the manifest.
- `process_enforced` assurance level.

## Scope bound

RB-2 policy activation at G2 `4d605cc0ce7ed1a469ee4b9a42441a91e411d999` only. It covers no R, FCS, M3, ENTRY, admission or closure, gives no consent for a CI run, tolerates no red test or gate, accepts no RESIDUAL and changes no review verdict.

## Operator signature line

```text
Approved IIAC policy activation IIAC-2026-11-05.1: operator @ 2026-12-28T21:05:15Z
```
