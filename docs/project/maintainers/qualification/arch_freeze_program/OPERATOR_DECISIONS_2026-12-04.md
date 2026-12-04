# Operator decisions on the ARCH-FREEZE launch packet (2026-12-04)

Source: Operator chat with the ARCH-FREEZE orchestrator, 2026-12-04T10:07+01:00. Operator words, verbatim (Polish, as given):

> "Zlecam tobie decyzję do wszystkich zagadnień. Przyjmuj rekomendowane opcje."

English rendering: "I delegate the decision on all items to you. Accept the recommended options."

The Operator gave these words in reply to the packet [`agent-env/plans/ARCH_FREEZE_OPERATOR_PACKET.md`](../../../../../agent-env/plans/ARCH_FREEZE_OPERATOR_PACKET.md) (revision 4), which they had been shown. The orchestrator signs nothing (MEP:689). This record only maps the Operator's words onto the packet's recommended options. Writers copy the quote above verbatim into each `Approved:` line together with the digest, and cite this record.

## Mapping onto the packet's recommended options

| Item | Recommended option now accepted | Digest / scope | Still human-only or still pending |
|---|---|---|---|
| P-1 043-J | APPROVE | `2c88a607ada7fece72556d8444d48bdf91625bd1f5bca9aac19ccd34d8a66def` | none |
| P-1 051-C | APPROVE | `af8e2e20ada830732461aea77daf9de6826ac804255cfa3a6a6a6b49012672c3` | none |
| P-1 051-F | APPROVE | `75d2bbb353a8e906b6853b01aa2842d85995c756bf1e6385d6ee68e2c56909de` | none |
| P-1 065-A | APPROVE | `3fd70874f7390d173c09cf74a5f82c8020ea71cd9ff3991eb31f7f461f65b0c3` | none |
| P-1 051-G | do NOT approve `2ce4723e…`; wait for the L-04 amendment | — | amendment digest (P-1c) |
| P-1b 051-G baseline | method = mechanical scan re-run at the implementation pin | counts | the measured counts come back once for a one-word confirmation (this is part of the recommended option; 051-G plan :67) |
| P-1b TYP-05 target | ratchet: no new string-keyed dispatch tables; the count is measured at the pin and confirmed together with the baseline | — | same confirmation as above |
| P-1c | amendment digests 043-A, 051-H, 051-G | not yet computed | returns to the Operator on presentation (P-2 is not in force until its PR is merged by a human) |
| P-2 OD-AF-23 record | pending presentation: the record text does not exist yet (S0.4, L-03). The recommendation is SIGN, and it is presented to the Operator when ready | S0.4 docs PR | signature on the presented text and the PR merge are human. Until merged, P-1c stays with the Operator |
| P-4 052-I | APPROVE | `fe1dc170121da0fab02f851a9a02578501848446d5752d6a01048ff64d1cc922` | none |
| P-4 052-E | APPROVE | `1123bb71677bb0f4145d156557a0c1076e45447027311614f4b15364bfc14586` | none |
| P-4 053-H | approved only if the digest after S1.4a finalises the plan is unchanged | `4293c550dd7717c1d9cf812f51d77d7e215c4be42cdab7bd891ad1fc7ee14c58` | no `Approved:` line before S1.4a; any change returns to the Operator |
| P-4 053-I | as 053-H | `8b0330ddc96d78487495d867122f58ce0f6170cdca19485803871f26fabc439d` | as 053-H |
| P-4 052-B | as 053-H | `8e1f800980ce9454d3ddac4f55b9d1a77aba564b0893e87cf59fcbce1c5efd51` | as 053-H |
| P-4 046-H | returns to Operator on presentation | not yet computed (S1.4a) | Operator |
| P-4 K3, KR-FIX | returns to Operator on presentation | no tickets yet | Operator |
| P-4 051-N Q-AB-02/04/06/07 | the ticket's draft defaults; Q-AB-06/07 via follow-up node `T-AF2-RW-SUPPLY-STRICT` before freeze | ticket :32, :92 | none |
| P-4 WP12 open rows | each still-open row's recommended or draft option in `WP12_OPEN_QUESTIONS.md` | — | a row with no recommended option returns to the Operator; Q15 rows (gate-meaning, DP-60) and any reserved row return to the Operator |
| P-5 | A: V-PASSed batches go to the AF-CLOSE lane as batch PRs | — | the Operator merges (merge commit) |
| P-7 OD-AF-17 | recommended A, NOT taken from the blanket words: OD-AF-17 is reserved, so a delegation is not an answer | — | one-word "P-7: A" from the Operator before S2.7 |
| P-8 | A: keep `af-a5-078d` @ `b4a2070f4` as the S1.1f candidate; fresh V review; integrate after 051-A | — | none |
| P-9 | run PT-S01 → PT-S02 → PT-S03 in order after S1.6a confirms they are unapplied; PT-S07 off (void) | — | changing GitHub rulesets is human |
| P-3 | not re-decided (recommended) | — | — |
| P-6 and reserved items | not covered: they are confirmations at stage entry (MEP:554), not options with a recommendation | — | at stage entry |

Revision note (2026-12-04, after independent review of plan revision 4): rows P-1c, P-2, P-4 053-H/053-I/052-B/046-H/K3/KR-FIX and P-7 narrowed so that no digest the Operator has not seen is treated as approved.

## Decision 2 (2026-12-04T10:34:31+01:00): P-1c packet and the 051-A escalations

Operator words, verbatim (Polish, as given), in reply to `OPERATOR_PACKET_P1C_2026-12-04.md` (which was shown to the Operator) and to the question "Czy przyjmujesz pakiet P-1c i eskalacje wg rekomendacji?":

> "Tak, wg rekomendacji"

English rendering: "Yes, per the recommendations."

| Item | Recommended option now accepted |
|---|---|
| C1 T-IGX-043-A amendment A4 | APPROVE `6143720d5db252b789afedb96ce95216929dca4a2f295b0f4a996aad4b146739` |
| C2 T-IGX-051-H amendment A1 | APPROVE `6d9b5ab64421f85bd9d7d85561a10a0ec498aa2fcace85b395fa04dd4b78b36f` |
| C3 T-IGX-051-G amendment A1 | APPROVE `4c27504959663521468b52eb91a13c5821c70c26620014a8ecf9028c7aa62dfa` |
| Q-A4-01 | bind in `wire_application_environment` |
| Q-A4-03 | rebind the witness to NT-PLG-05-2 |
| Q-A4-04 | accept MINOR-1/2 as partly closed, with a follow-up |
| Q-SEAM-01 | scope is `intergrax/` only |
| Q-SEAM-02 | seam definition accepted as drafted |
| Q-SEAM-03 | "= 0" means no seam outside the inventory; inventoried seams are owned debt |
| Q-SEAM-04 | seeded S/R red is accepted as OP-B evidence |
| Q-SEAM-05 | target `development`, effective only after the OD-AF-23 record PR (P-2) is merged |
| E1 Q-TEN-13 | allow a 051-A re-pin amendment that adds the TENANT-X pin file to the write set, with the 10 extra carriers listed and justified. The amendment digest is a new digest, so it returns to the Operator |
| E2 Q-TEN-10 | Part H is not accepted as narrower; complete the three-flag rule within the write set |
| E3 | `test_wf_serving_tenant_fail_closed.py` goes to the PT-WF owner ticket; it does not block 051-A |
| E4 | FRZ-TEN-02 narrowing to the static emitter gate is accepted for that row; end-to-end proof stays with FRZ-TEN-07 / S1.1f; the 7 tenant-less `RuntimeEvent` constructions go to a follow-up node |

Not covered: P-2 signature and merge, P-5, P-7, P-9 (still human-only).
