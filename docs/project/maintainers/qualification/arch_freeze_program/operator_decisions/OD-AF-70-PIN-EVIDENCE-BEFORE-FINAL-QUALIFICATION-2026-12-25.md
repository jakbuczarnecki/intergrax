# DECISION - OD-AF-70 (AFS-W7-05) pin evidence before final qualification

| Field | Value |
| --- | --- |
| **Record ID** | OD-AF-70-PIN-EVIDENCE-BEFORE-FINAL-QUALIFICATION-2026-12-25 |
| **Stage** | ARCH-FREEZE AFS-W7-05 (evidence of a G2 pin before final qualification) |
| **Basis** | Two messages of the Operator in the orchestrator's chat, 2026-12-25T13:51:09.105Z and 2026-12-25T13:52:20.653Z, quoted (Polish; insults omitted and marked [...]) under **Operator text**. |
| **Date** | 2026-12-25, Operator chat |
| **Transcribed by** | AFS-W7-05-P223 recorder, on the orchestrator's instruction. The Operator's words are not widened; what goes beyond them is the orchestrator's reading and is marked as such. |

## Status

PROPOSED. The Operator's own merge of the pull request that adds this record is the ratification. Until then nothing in this record or in the specification change it accompanies takes effect. Publication of this record is not evidence.

## Operator text

2026-12-25T13:51:09.105Z (Polish, verbatim):

```text
Co to znaczy: „pełne CI potrwa około godziny”? To niedopuszczalne. Z jakiego powodu tak duże i ciężkie testy są uruchamiane podczas sceny, kiedy zostało ustalone, że mają być tylko lekkie, szybkie i kontekstowe testy, a duże, ciężkie testy tylko i wyłącznie na żądanie?
```

2026-12-25T13:52:20.653Z (Polish; the sentences without the insults, omissions marked [...]):

```text
[...] Masz [...] zrobić wszystkie zadania po kolei, implementacyjne. Chcę zobaczyć postępy, a nie [...] certyfikacje i testy. [...]
```

## Reading (the orchestrator's, not the Operator's words)

During the implementation phase nothing is certified and no heavy run is started unless the Operator asks for it; merges happen continuously; the heavy runs and the certification happen once, at the end.

## Proposed by this pull request

- Section 1.8 of the delivery specification gains the paragraph "Pin evidence before final qualification (OD-AF-70)": until final qualification starts, the candidate stage of a G2 pin rests on the pull request's own checks at the candidate head, the held-path and manifest drift checks and the independent review; the pin record records the deferred condition and the full run as "NOT VERIFIED — deferred to final qualification (OD-AF-70)".
- Deferred AFS-G2-01 conditions (the only ones): (1) "CI head run green except the exact expected-red set (ACT-N11 red until RB-2)", with its expected-red probe, the equality of that set to the union of the node sets of the register rows of class EXPECTED-RED-UNTIL and the failure on any other red node; (2) with it, item (2) of the checkpoint verification contract (`ci full @ S`).
- Every other AFS-G2-01 condition must be true at the pin. A pin before final qualification is a provisional implementation-phase pin: AFS-G2-01 is not accepted and no PASS is claimed until the single full run at final qualification shows the deferred condition at the then-current G2.
- A heavy run (`ci full`, PT-*, L3) is started only on the Operator's request or at final qualification; at final qualification one full run is executed and every criterion that names a full run is judged on it.
- The sentences of sections 1.8, 1.8a and 1.8b that this changes are marked as amended by OD-AF-70.

## Not decided

It ratifies no SHA, no pin, no verdict, no PASS, no RESIDUAL, no ENTRY and no CLOSED. It changes no criterion, no N1-N13 condition, no decision reserved by section 1.8a rule 3 and no guard. Nothing here authorises a bypass of a safeguard.
