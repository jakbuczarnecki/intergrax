# DECISION - OD-AF-51 ARCH-FREEZE closure contract correction and delegated pins

| Field | Value |
| --- | --- |
| **Record ID** | OD-AF-51-CLOSURE-CONTRACT-CORRECTION-2026-12-23 |
| **Stage** | ARCH-FREEZE campaign (all remaining stages up to CLOSED) |
| **Specification** | [`ARCH_FREEZE_DELIVERY_SPECIFICATION.md`](../../../delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md) section 1.8a |
| **Basis** | The Operator's order in GitHub issue 2300 of this repository (created 2026-12-23T10:53:31Z), quoted under **Order**. |
| **Amends** | [OD-AF-48](./OD-AF-48-W7-REPAIR-BEFORE-NEW-FREEZE-2026-12-22.md) and, for the pin of FCS and M3 only, the decision register rows E-14 and OD-AF-M002 (Operator-reserved list). |
| **Date** | 2026-12-23 |
| **Transcribed by** | AFS-W7-05 implementer (item AFS-W7-05-P20), on the orchestrator's instruction |

## Status

PROPOSED - takes effect only when the Operator merges the pull request that carries it into development. That merge is the ratification act. Publication of this record is not evidence.

## Order (verbatim, Polish, from issue 2300)

"**Polecenie Operatora z 23.12.2026:** „Czekam w takim razie na to, aż zlecisz Fable'owi tę aktualizację. Napraw ten problem tak, aby po wznowieniu prac Fable przeszedł już do końca roadmapy bez zapętlenia.” Polecenie upoważnia do przygotowania i wdrożenia korekty procesu, nie jest automatycznym PASS, ratyfikacją konkretnego SHA, zgodą na bypass ani zmianą kryteriów technicznych. Wymagane decyzje zastrzeżone muszą mieć rzeczywistą podstawę."

Section 1, ruling 3, of the same issue:

"**Zakończ sprzeczność autonomii i ratyfikacji.** OD-AF-48 wymaga odrębnych ratyfikacji nowych G2/FCS/M3. Przygotuj jeden jawny, ograniczony rekord zmiany tej procedury: deterministyczne przypięcia i rutynowe decyzje metodologiczne mogą być wykonywane przez właściwego delegata po spełnieniu określonych mechanicznych warunków, w granicach udzielonej i zarejestrowanej delegacji, z oddzielnym niezależnym audytorem/certyfikatorem i pełnym evidence. Nie interpretuj milczenia ani ogólnej autonomii jako ratyfikacji; nie podpisuj decyzji Operatora w jego imieniu. Jeżeli narzędzia lub reguły wymagają aktu Operatora, przedstaw jedną możliwie skonsolidowaną decyzję proceduralną do zatwierdzenia, a po niej eskaluj tylko rzeczywiście zastrzeżone nierozstrzygnięte decyzje, z kompletem dowodów. Nie deklaruj ENTRY/CLOSED przed spełnieniem ich przesłanek."

Transcriber's English translation (not the Operator's words):

- Order: "Operator's order of 23.12.2026: 'So I am waiting for you to commission this update to Fable. Fix this problem so that, after work resumes, Fable goes through to the end of the roadmap without looping.' The order authorises preparing and implementing the process correction; it is not an automatic PASS, a ratification of a specific SHA, consent to a bypass or a change of technical criteria. Required reserved decisions must have a real basis."
- Ruling 3: "End the contradiction between autonomy and ratification. OD-AF-48 requires separate ratifications of the new G2/FCS/M3. Prepare one explicit, bounded record that changes this procedure: deterministic pins and routine methodological decisions may be executed by the proper delegate after stated mechanical conditions are met, within a granted and registered delegation, with a separate independent auditor/certifier and full evidence. Do not read silence or general autonomy as a ratification; do not sign the Operator's decision in his name. If tools or rules require an act of the Operator, present one procedural decision, as consolidated as possible, for approval, and afterwards escalate only the actually reserved unresolved decisions, with complete evidence. Do not declare ENTRY/CLOSED before their premises are met."

## What the order is not

As the issue states: it is not an automatic PASS, not a ratification of a specific SHA, not consent to a bypass and not a change of technical criteria.

## Decision

1. The OD-AF-48 sentence "Each still needs separate Operator ratification." (new G2, FCS and M3) is replaced by: a new G2, FCS or M3 is either ratified by the Operator or pinned by the delegate under section 1.8a rule 3 of the specification.
2. The delegation: the delegate, its limits, the conditions of each pin, the routine methodological decisions and the decisions reserved to the Operator are exactly those of section 1.8a rule 3. This record grants nothing else. Its row in the decision register is the registration of the delegation.
3. A pin made under this record is written as "pinned by the delegate under OD-AF-51", with the delegate's session identity, in the pin record, the register row and the ladder. It is never written as ratified by the Operator.
4. Silence, or a general order to work autonomously, is not a ratification. The delegate signs no Operator decision.
5. Each pin keeps a separate independent auditor or certifier and the full evidence.

## Not decided here

No G2, R, FCS or M3 pin, no RB-2 activation, no ENTRY, no CLOSED, no PASS claim, no EDER status and no qualification status. The record is not retroactive: it changes no existing pin or record.
