# Operator packet P-1c and the 051-A escalations (2026-12-04)

The orchestrator signs nothing. Answer each item with its ID and one word, for example `C1: APPROVE`.

## P-1c amendment digests

The drafts are in `.tmp/session/arch-freeze-orch/amendments/`. They went through an independent review: PASS_WITH_FINDINGS, and all 10 findings are applied (REVIEW.md). Every change only adds lines, except in 051-G, where one `PENDING_COMPUTE` placeholder line is replaced.

| ID | Plan | Digest | Diff | Recommendation |
|---|---|---|---|---|
| C1 | T-IGX-043-A amendment A4 (FRZ-PLG-05) | `6143720d5db252b789afedb96ce95216929dca4a2f295b0f4a996aad4b146739` | +74/-0 | APPROVE |
| C2 | T-IGX-051-H amendment A1 (FRZ-DEBT-03) | `6d9b5ab64421f85bd9d7d85561a10a0ec498aa2fcace85b395fa04dd4b78b36f` | +80/-0 | APPROVE |
| C3 | T-IGX-051-G amendment A1 (TYP-05 red-first) | `4c27504959663521468b52eb91a13c5821c70c26620014a8ecf9028c7aa62dfa` | +114/-1 | APPROVE |

## Open questions in the amendments (draft defaults)

- Q-A4-01: bind the resolver in `wire_application_environment`, so every host gets it, and not only in the harness. Recommended: in `wire_application_environment`.
- Q-A4-03: rebind the FRZ-PLG-05 witness from `test_sup_06a` to NT-PLG-05-2. Recommended: yes.
- Q-A4-04: MINOR-1/2 are only partly closed while the base red stays (`EmbeddingProviderConfigurationError`). Recommended: accept as partial and record a follow-up.
- Q-SEAM-01: is the scope `intergrax/` only? Recommended: yes.
- Q-SEAM-02: accept the seam definition as drafted? Recommended: yes.
- Q-SEAM-03: does an inventoried seam satisfy "= 0"? Recommended: no. An inventoried seam is a known debt that needs an owner. "= 0" means no seam outside the inventory.
- Q-SEAM-04: accept the seeded S/R red as OP-B evidence, in the same form already accepted for DEBT-02? Recommended: yes.
- Q-SEAM-05: target branch is `development`, once the OD-AF-23 record PR (P-2) is merged. Recommended: yes.
- Q-TYP05-01: already answered by the earlier decision: ratchet. Q-TYP05-02 (counts) comes back at the implementation pin.
- Q-A4-02 is decided by the orchestrator: the 043-A A4 change lands after 051-A, because both touch `environment_wiring.py`.

## Escalations from T-IGX-051-A (AF-A4, L-05 review PASS_WITH_FINDINGS)

- E1, Q-TEN-13: the TENANT-X pin is red (849 vs 839 carriers). The plan requires it green at the ticket head. The pin file is outside the write set until GAP-10 is amended in. Recommended: allow a re-pin amendment that adds the pin file to the 051-A write set, with the 10 extra carriers listed and justified.
- E2, Q-TEN-10: Part H (strict memory) is narrower than the closed three-flag rule. Recommended: do not accept it as narrower. AF-A4 completes the three-flag rule within its write set.
- E3: `tests/unit/applications/test_wf_serving_tenant_fail_closed.py` does not exist and is outside the plan. Recommended: assign it to the PT-WF owner ticket; it does not block 051-A.
- E4, from the L-02 review of `af-a5-078d`: the FRZ-TEN-02 row is evidenced by a static gate over two emitter files, not by end-to-end propagation. Recommended: accept the narrowing explicitly for this row. The end-to-end proof stays with FRZ-TEN-07 / S1.1f, and the 7 tenant-less `RuntimeEvent` constructions go to a follow-up node.

## Still human-only

- P-2: sign and merge the OD-AF-23 delegation record. It is on branch `af-l03-ledger` (review PASS_WITH_FINDINGS, fixes in `d2e92c47d`, tests pending).
- P-5: integrate V-PASSed branches.
- P-9: GitHub rulesets.
- P-7: the one-word answer "P-7: A".
