# DECISION - OD-AF-48 (AFS-W7-05) W7 repair before a new freeze (variant A)

| Field | Value |
| --- | --- |
| **Record ID** | OD-AF-48-W7-REPAIR-BEFORE-NEW-FREEZE-2026-12-22 |
| **Stage** | ARCH-FREEZE AFS-W7-05 (repair scope and accepted limitations after the M3 gap assessment) |
| **Basis** | Decision source: Operator chat 2026-12-22 (recorded 2026-12-22T08:35:59Z). Question put to the Operator (Polish, verbatim, last line of the message): "Czy zatwierdzasz wariant A?". Answer (verbatim, Polish): "Potwierdzam: przeprowadzę roadmapę do samego końca autonomicznie oraz przyspieszę realizację zadań poprzez równoleglenie czynności, które można wykonać równolegle lub niezależnie, aby jak najszybciej ukończyć roadmapę." English translation (by the transcriber, not the Operator's words): "I confirm: I will carry the roadmap through to the very end autonomously and I will speed up the work by running in parallel the activities that can be done in parallel or independently, to finish the roadmap as soon as possible." Reading of the answer: it confirms without repeating the words "variant A"; the orchestrator read it as approval of variant A because it directly answered that question. Precedent: [`OD-AF-47-W7-CLOSURE-SCOPE-AND-LIMITATION-RULINGS-2026-12-22.md`](./OD-AF-47-W7-CLOSURE-SCOPE-AND-LIMITATION-RULINGS-2026-12-22.md). |
| **Date** | 2026-12-22, Operator chat |
| **Transcribed by** | AFS-W7-05 implementer, on the orchestrator's instruction |

## Status

RATIFIED (variant A): Operator chat decision 2026-12-22, recorded 2026-12-22T08:35:59Z, answer verbatim as quoted under **Basis**. The approval of variant A rests on the orchestrator's reading stated there. Publication of this record is not evidence.

## Rulings (variant A as put to the Operator)

### Repair before the new freeze

1. Kafka poll on a transient broker error.
2. Human approval bypass through caller metadata (F1).
3. Starting, reading and cancelling another tenant's run through `/runs`.
4. Approval after expiry still running the effect (F2).
5. One task accepted twice by two queue instances (EX-L-03) and a sandbox session shared by two tenants (EX-D4-04).
6. Kafka message loss when processing fails, only if a probe confirms it.
7. Red tests outside the known-red register: product defects and stale tests are repaired; cases caused by a missing environment go to the Operator separately.

### Accepted as limitations with a return condition

The limitation text is the one put to the Operator. The return conditions are the ones **proposed** in the gap assessment of the six open items at M3 (local, untracked session record `.tmp/session/w7/m3_verdicts/newgaps.md`); they are not words of the Operator.

| PDC exception | Accepted limitation | Return condition (as proposed in the assessment) |
| --- | --- | --- |
| EX-D6-01 | Nothing automatically checks the audit log for deleted rows | The trail is used as product audit evidence, or any tamper-evidence claim is made for a running host |
| EX-D6-03 | A planted compiled plugin file is not detected | A host enables plugin discovery with provenance where a less trusted party can write to the plugin directory |
| EX-D2-02 | No sensitivity classification of content sent to the model | A host connects a source holding CONFIDENTIAL or RESTRICTED data, or claims egress control by sensitivity |
| EX-D4-01 | No separate event flush service at host shutdown | A product service holds unsaved state that the application lifespan does not close |

The exception records are in [`PDC_EXCEPTION_REGISTER.md`](../../platform_domain_completeness/PDC_EXCEPTION_REGISTER.md).

## Consequences

- M3 `026479a835588a281517cf302e390e6770b725bc` cannot be final.
- A new G2, a new FCS and a new M3 are needed. Each still needs separate Operator ratification.

## Conditions

- Acceptance criteria are unchanged. Publication of this record is not evidence and no row becomes PASS, closed or PROVEN-ENV by it.
- This ruling is not evidence that any repair works. Each repair is proven by its own tests and review.
- No product, test, script or workflow change is made by this record.

## Not decided here

G2, FCS, M3, ENTRY, CLOSED, any PASS claim, any qualification status, and the classification of the environment-caused red tests.
