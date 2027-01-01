# DECISION - OD-AF-121 (AFS-W8) OD-ENT-01 delegation signature and the eighth identity path at M3 af686cd4

| Field | Value |
| --- | --- |
| **Record ID** | OD-AF-121-DELEGATION-SIGNATURE-AND-EIGHTH-PATH-AF686CD4-2027-01-01 |
| **Stage** | ARCH-FREEZE stage W8 (admission and closure), after [OD-AF-120](OD-AF-120-REVERT-SIX-DEPENDENCY-BUMPS-AF686CD4-2026-12-31.md) |
| **Basis** | Two points bound to M3, put to the Operator by the orchestrator in chat (Polish), and the Operator's reply. |
| **Date** | Question 2026-12-31; reply received at about 2027-01-01T00:14:19+01:00 |
| **Transcribed by** | goal item AFS-W8-02-P470, on the orchestrator's instruction. |

## Status

DECIDED BY THE OPERATOR IN CHAT. The chat transcript is not in git; this record is a transcription of the orchestrator's account. Publication of this record is not evidence.

Bound to M3 = `af686cd497310f2133eae49caac86428a2a77546`.

## Question

The orchestrator asked, in substance:

> Do you sign the delegation `DELEG-ENT-OD-ENT-01-AFS-W8-02` for the record digest `facc7b5dbad23287de7e3f13a60d965730c6ecb37b6c399f185d1cd89d648c90`, valid until 2027-01-07, and do you accept the eighth identity path?

The question stated:

- The delegation authorises session `c3678b18-0d54-4994-bac9-7b0fbd2abdad` to sign the record once.
- The record binds the baseline at M3 `af686cd497310f2133eae49caac86428a2a77546`, evidence publication `01b6ee2afcd041b950943c9cfc015b82d72c1028` and certification publication `bde58ff2b6fc46582bf96fd63115ca1d975a5c36`.
- By signing, the Operator also confirms (a) that the certifier session is a new session dedicated solely to this certification and not an implementation session, and (b) single use for this digest only.

Disclosed before the answer:

- The audit and the certification are PASS_SCOPED (integrity and consistency, no test rerun).
- Both sessions were started by the Operator from cards but prepared and briefed by the orchestrator session, and both raised this as an independence caveat (F-W802-006).
- The certifier session also prepared the record itself (Amendment 01 R-4).
- Not determined: whether the closed-bundle verification passes at promotion, and whether one platform test passes after the ladder moves.
- The answer would be transcribed into the delegation file with the time of the Operator's message.

## Answer

The Operator replied, in substance "yes - act autonomously".

Limit of the reading: it is that short answer to that question. The reply named neither the points nor the digest.

## Decided

1. **Delegation signature.** The delegation `DELEG-ENT-OD-ENT-01-AFS-W8-02` is signed as asked: record digest `facc7b5dbad23287de7e3f13a60d965730c6ecb37b6c399f185d1cd89d648c90`, designated session `c3678b18-0d54-4994-bac9-7b0fbd2abdad`, single use, valid until 2027-01-07, with both confirmations of the question. Transcribed in the [delegation file](../../iiac_evidence/ENT-AUDIT-X/operator_decisions/DELEGATION_ENT_OD_ENT_01_AFS_W8_02.md).
2. **Eighth identity path.** `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md` is accepted on the same terms as the seven paths of [OD-AF-113](OD-AF-113-ENTRY-CONDITIONS-FOUR-POINTS-AF686CD4-2026-12-31.md) point 1, accepted by [OD-AF-118](OD-AF-118-CLOSURE-PACKAGE-EIGHT-POINTS-AF686CD4-2026-12-31.md) point 3: through closure publication and CLOSED.

## The eighth path

The identity check against M3 returns eight documentation paths. Seven are accepted by OD-AF-113 point 1 and OD-AF-118 point 3. The eighth is the file of point 2, from PR 2365: documentation of another campaign. It was the open point of [OD-AF-120](OD-AF-120-REVERT-SIX-DEPENDENCY-BUMPS-AF686CD4-2026-12-31.md).

## Limits

- Covers these two points at M3 only.
- Not admission (OD-ARCH-FREEZE-01), not OD-AF-15, not CLOSED.
- No PASS is claimed for anything unrun.
- No CI or test consent.
- No other path is accepted.
- "Act autonomously" grants nothing beyond the two points.

## Recorder's notes (not part of the decision)

Read by the recorder at `91f923c5839281c304b7684b9318c7e289f4b993`: `executable_identity_violations(M3, 91f923c583)` returns eight paths, all under `docs/`, among them the file of point 2; `signed_text_digest` of `OD_ENT_01_AFS_W8_02.json` returns the digest above. The recorder rules on nothing and stretches no consent.

The question, the disclosures and the reply are the orchestrator's account.

## Application

Applied by the same change in a row of the [decision register](../../ARCH_FREEZE_OPERATOR_DECISION_REGISTER.md) and in the delegation file. The delegated record, the SHA ladder, the dossier and the accepted baseline are not changed. No status, count or checklist cell changes.
