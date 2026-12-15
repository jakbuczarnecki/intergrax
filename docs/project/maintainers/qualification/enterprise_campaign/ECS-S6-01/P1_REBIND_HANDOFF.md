# ECS-S6-01 — P1 evidence rebind handoff (producer)

Comparison revision: `6751dafefa564812cd8720680385490ee3d5c224`. Does **not** claim **EC PRODUCT COMPLETE** or independent per-R acceptance.

## Inventory (ECS-S5-43 final)

- Items: 122; unclassified: 0
- INVALIDATED: 88 (code/policy drift vs comparison pin; each has `exact_blocker`)
- REVALIDATION_REQUIRED: 34 (no comparable revision and/or non-ancestor evidence pin)
- REUSED: 0

## By kind

| Disposition | EC_ROW | RECEIPT | RUN_DIR | COORDINATION | TICKET |
|---|---:|---:|---:|---:|---:|
| INVALIDATED | 6 | 21 | 36 | 14 | 11 |
| REVALIDATION_REQUIRED | 20 | 0 | 8 | 0 | 6 |

## Closing actions (spec §4.1 P1)

1. **INVALIDATED (88):** Re-run the cited evidence at the joint comparison revision **or** produce eight-dimension equality proof; map items to R gates via [R01_R19_PRODUCER_BINDING.md](R01_R19_PRODUCER_BINDING.md).
2. **REVALIDATION_REQUIRED (34):** Bind missing pins (ledger/receipt/run manifest) **or** re-execute; EC_ROW rows often lack a cited ancestor SHA in ledger text alone.
3. **Independent:** Scoped V-AUD per [V_AUD_REPIN_HANDOFF.md](V_AUD_REPIN_HANDOFF.md); per-R historical index: [R01_R19_INDEPENDENT_INDEX.md](R01_R19_INDEPENDENT_INDEX.md).
4. **ECS-S5-43 task:** [../ECS-S5-43/V_DOC_HANDOFF.md](../ECS-S5-43/V_DOC_HANDOFF.md).