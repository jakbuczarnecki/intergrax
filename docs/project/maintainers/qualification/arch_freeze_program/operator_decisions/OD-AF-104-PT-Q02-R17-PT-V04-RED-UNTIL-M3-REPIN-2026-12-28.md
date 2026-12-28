# DECISION - OD-AF-104 Operator: R17 and PT-V04 accepted as red for PT-Q02 until the M3 re-pin, G2 4d605cc0

| Field | Value |
| --- | --- |
| **Record ID** | OD-AF-104-PT-Q02-R17-PT-V04-RED-UNTIL-M3-REPIN-2026-12-28 |
| **Stage** | ARCH-FREEZE AFS-W4-01 |
| **Basis** | The PT-Q02 second ruling, the two options put in chat by the orchestrator and the Operator's answer. |
| **Date** | 2026-12-28T19:51:12Z (answer), from the session transcript c1bf33ea |
| **Transcribed by** | goal item AFS-W4-01-P390, on the orchestrator's instruction. |

## Status

DECIDED BY THE OPERATOR IN CHAT (session c1bf33ea). Publication of this record is not evidence.

## What happened

The second ruling of the PT-Q02 audit ([audit](../audits/PT_Q02_W4_01_AUDIT_a73d15ab3_4d605cc0c.md), section 12.4; PR 2377, merged as `14172bf64cfb`) is **NOT PASS** because PT-B row R17 and PT-V04 are red (the F10 normative matrix is STALE: `render_ebh7_f10_normative_matrix.py --check` exit 1, and the two `test_b6_f10_*` nodes) with no Operator disposition naming G2. The auditor offered two paths.

2026-12-28T19:29:31Z: the orchestrator put both to the Operator as an `ESCALATION: scope-cost` naming G2:

> - **Opcja A (rekomendowana):** przyjmujesz oba jako czerwone do przypięcia M3. Koszt: jedno zdanie, żadnych przebiegów. Przy M3 nadal muszą być zielone.
> - **Opcja B:** przypięcie F10 już teraz z powtórką L3. Koszt: ciężki przebieg CI wymagający Twojej zgody i zmiana plików poza dokumentacją przed R; M3 i tak przypnie ponownie.

In English: "Option A (recommended): you accept both as red until the M3 pin. Cost: one sentence, no runs. At M3 they must still be green. Option B: pin F10 now with an L3 replay. Cost: a heavy CI run that needs your consent and a change of files outside the documentation before R; M3 pins again anyway."

The question was repeated; at 2026-12-28T19:51:07Z its closing line was:

> Wybierasz opcję A (R17 i PT-V04 czerwone do przypięcia M3, dla G2 `4d605cc0ce7ed1a469ee4b9a42441a91e411d999`)?

In English: "Do you choose option A (R17 and PT-V04 red until the M3 pin, for G2 `4d605cc0ce7ed1a469ee4b9a42441a91e411d999`)?"

2026-12-28T19:51:12Z: the Operator answered, verbatim:

> Opcja A

In English: "Option A".

## Decided

For G2 `4d605cc0ce7ed1a469ee4b9a42441a91e411d999` only: R17 and PT-V04 (the F10 `--check` and the two `test_b6_f10_*` nodes) are accepted as red for PT-Q02 until the M3 re-pin.

## Not covered

- A PASS of PT-Q02. The auditor rules.
- The RB-2 certification. The certifier rules; its result is CONDITIONAL on PT-Q02 (PR 2378).
- A tolerance of these reds at M3. I-8 still requires them green there.
- Any other red.
- The OD-AF-12 activation.
- ENTRY, admission, CLOSED.
- Consent to any CI run.

## Effect on KR-09

Audit section 12.4 names as agent work, which does not by itself change the verdict, recording the recurrence against KR-09. It is recorded in [`KNOWN_RED_REGISTER.md`](../KNOWN_RED_REGISTER.md), section 2c. The class of KR-09 and its JSON twin are not changed.
