# IIAC Operator Decision - ARCH-FREEZE RB-2 activation at G9

**DRAFT — PENDING VERIFICATION; no certification run, no activation**

Not a decision, not a signature. `IIAC_POLICY_ACTIVATION_RECORD.json` is not touched. OD-AF-12 for this G2 is reserved to the Operator.

Decision ID: IIAC-OD-ARCH-FREEZE-RB2-G9-________
Policy version: IIAC-2026-11-05.1
Decision scope: IIAC policy activation (RB-2, OD-AF-12, at G2 = `4d605cc0ce7ed1a469ee4b9a42441a91e411d999` only; `product_qualification_sha` = that G2)
Decision status: NOT DECIDED
Audit report digest: ________

## The one Operator statement needed for OD-AF-12 at this G2

To be given by the Operator, in the Operator's own words or verbatim as below, **after** the g9 Session B audit and certification exist:

```text
OD-AF-12: I approve activation of IIAC policy IIAC-2026-11-05.1 (RB-2) at G2 = 4d605cc0ce7ed1a469ee4b9a42441a91e411d999, on the g9 Session B audit and certification.
```

The activation gate's signature line, written by the activation delegate with the time of that answer (not a quotation of the Operator):

```text
Approved IIAC policy activation IIAC-2026-11-05.1: operator @ ________________
```

The statement does not ratify the G2 pin record OD-AF-99. In g8 the Operator ratified the pin and OD-AF-12 together and before the audit; the certification records that order as history.

## Authority

________ (question, verbatim answer, timestamp).

## Evidence (Session B, `stage_id=IIAC-GOV-1`)

| Item | Value |
| --- | --- |
| Audited commit and audit execution | `4d605cc0ce7ed1a469ee4b9a42441a91e411d999` |
| Evidence and certification publication SHA | ________ |
| Session B and certifier verdicts | ________ |
| Dossier, manifest, certifier record, findings, handoff (paths and sha256) | ________ under `iiac_evidence/ARCH-FREEZE/RB-2/g9/` |
| PT-Q02 report and sha256 | ________ |

## Roles

Implementer (manifest): `local_2e2df04f-45b2-4ee3-8bba-79fe950ca07e`. Auditor, certifier, activation delegate: ________ (all distinct; the delegate also differs from every implementer session and the pin delegate).

## Limitations carried from the certifier

________

## Scope bound

RB-2 policy activation at this G2 only. It covers no R, FCS, M3, ENTRY or closure, accepts no RESIDUAL, ratifies no SHA and claims no PASS.
