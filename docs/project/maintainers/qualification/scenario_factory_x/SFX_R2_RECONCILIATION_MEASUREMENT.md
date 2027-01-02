# Reconciliation rule pack - precision and recall

Task SFP-S8-03. Status: SIMULATED. Companies, people and amounts are invented; sub-sessions wrote the rules and the labels. This record says nothing about the data of a real customer.

| | First set | Second set |
|---|---|---|
| Rule pack | `sfx_reconciliation` 1.0.0 | `sfx_reconciliation` 1.0.1 |
| Pack digest | `sha256:5ac482132801a8b6a9f8e77387257a351db11c91608a61129b51acf38f1c5b5b` | `sha256:abdd4781f9c6e5f721f763bc12729d1e81a6a5ceb220a0f729a7fd5432bdca35` |
| Set | `reconciliation_set`, 24 cases | `reconciliation_set_2`, 32 cases |
| Set digest | `sha256:85ef50cd473d643e88286a6b0e5c457ec756928646f2012c5f6c0e3282bc20dc` | `sha256:f8f0841ab4de2aa22532e00fb4d3b01d79a9ad50239106369f3708064cd862e2` |
| Labelled by | `sfx-label-agent` | `sfx-label-agent-2` |
| Losses labelled / predicted / right | 38 / 38 / 36 | 67 / 67 / 67 |
| Precision, recall | 94.74%, 94.74% | 100%, 100% |
| Amounts right among the right losses | 36 of 36 | 67 of 67 |
| Undecided records labelled / found | 11 / 11 | 20 / 20 |
| Undecided records not labelled | 5 | 8 |

Each column is the first run of that version on a set its author had not seen. Nothing was changed after the second run.

## What the numbers do and do not show

- The author of 1.0.1 received the two gaps of the first run as general rules, without the cases. Version 1.0.1 is not measured on the first set here, because that result would not be independent.
- The sets are not equally hard. Both labellers worked from the same written format, and definitions that were open in the first set were written down before the second. Part of the difference between the columns comes from clearer definitions.
- 67 losses without a miss do not prove an error rate of zero: with 67 of 67 the lower 95% bound of the recall is about 95.6%.
- The labels have one author per set. No second labeller checked them.
- The pack is more cautious than the labels: in the second set it leaves 8 records undecided that the labels do not mention. It states no amount for them. They cost the reader a question, not a wrong figure.

## Repeat

`agents.scenario_factory.reconciliation.measurement.measure` over the set directory, at a checkout that holds both the pack version and the set.
