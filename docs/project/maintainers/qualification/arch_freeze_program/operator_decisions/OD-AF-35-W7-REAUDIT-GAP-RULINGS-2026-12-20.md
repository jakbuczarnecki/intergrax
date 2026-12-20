# DECISION - OD-AF-35 (W7-05) rulings O1..O9 for the W7 row re-audit gaps at M3''' aabbddf4

| Field | Value |
| --- | --- |
| **Record ID** | OD-AF-35-W7-REAUDIT-GAP-RULINGS-2026-12-20 |
| **Stage** | ARCH-FREEZE AFS-W7-05 (independent re-audit of the W7 rows at M3''' = `aabbddf4e70cf9c4dc0e5526359434069af06b2d`; 79 rows judged: PASS 21, GAP 58; evidence gaps closed by runs, document gaps by a document PR; the remaining gaps are the Operator's, reserved under I-9) |
| **Basis** | Delegated ruling, see Authority. Source: escalation `ESCALATION_OD_AF_35` (orchestrator session file, table O1..O9 copied below). |
| **Date** | 2026-12-20 |
| **Transcribed by** | AFS-W7-05 implementer, on the orchestrator's instruction |

## Status

RATIFIED (Operator, 2026-12-20), as a delegated ruling (see Authority).

## Authority

This is a delegated ruling. The Operator was shown the escalation with its recommendations (O1..O8 as recommended, O9 option A as the recommendation) and directed autonomous continuation. Earlier the Operator had granted all necessary consents. No option other than the presented recommendation was chosen. The Operator's chat replies, verbatim (Polish), in this order:

1. Standing order (2026-12-20): "Daję wszystkie niezbędne zgody, a ty wykonaj do końca całą roadmapę autonomicznie. Nie zatrzymuj się."
2. Reply to the escalation that presented O1-O8 (recommended) and O9 option A as the recommendation: "kontynuuj roadmapę autonomicznie"

## Questions and recommendations (from the escalation)

| # | row(s) | question | recommendation |
| --- | --- | --- | --- |
| O1 | DOC-02, DOC-04 | DP-10: A4-011 layer-rule ownership: keep split (record as accepted design) or consolidate? | Keep split, record as design; fix PLATFORM_FOUNDATION wording (non-allowlist doc -> needs pin waiver, see O9) |
| O2 | DOC-06 | A4-016: three LLM resolvers in composition_manifest: accept as distinct owners? | Accept as scoped limitation, exclude wiring-gate under X-1 |
| O3 | CTR-02 | A4-020 enum/string provider switches inside/outside CTR-02? | Outside; R20 limitation + switch inventory apply |
| O4 | DEBT-03 | ~13 temporary compatibility seams (T-IGX-051-H): ratify as permanent surfaces or remove (class C, breaks pin)? | Ratify as permanent (no code change) |
| O5 | DEBT-04/05/06 | R14 batch disposition of ABSENT/deferred items (D7-R006..R008, D8-R010, D1-R019, D3-R020, D4-R011..R013, D2-R017, D7-R005, D8-R011) | Exclude batch with reason "post-freeze roadmap", evidence list in record |
| O6 | DEBT-01 | decision source for debt-closure row | This OD-AF-35 record |
| O7 | EVOL-07 | PDC-D1-R011 (UPGRADE missing) covered by LIM-05 under OD-AF-08? | Yes |
| O8 | RPL-04 | update EBH_5_OPERATOR_DECISION_REGISTER row 17 (OD-EBH5-06 "TRACKED DEBT") to cite OD-AF-26 R5 | Yes (register edit is reserved) |
| O9 | DEBT-02, DOC-06, CTR-05 | T-class (new seeded-red NT-DEBT-02-1, manifest wiring gate) and R8 cohesion rubric: under I-2 a test change returns to W6/W7 and forces M3'''' re-pin | Option A: rule them EXCLUDED under X-1 with limitation (no re-pin). Option B: implement + re-pin (one more full evidence round, ~1 day) |

Recommendation of the escalation: approve O1-O8 as recommended and O9 option A.

## Decision

O1..O8 as recommended; O9 option A. M3''' stays `aabbddf4e70cf9c4dc0e5526359434069af06b2d`; no re-pin.

### Per-row consequence

| ruling | row(s) | consequence |
| --- | --- | --- |
| O1 | DOC-02, DOC-04 | ruled: A4-011 split ownership is accepted design and recorded as such. The PLATFORM_FOUNDATION wording fix is a non-allowlist document edit and needs a pin waiver (see O9); until that evidence exists the rows remain GAP. |
| O2 | DOC-06 | EXCLUDED X-1 for the wiring gate: three LLM resolvers accepted as distinct owners, scoped limitation (see O9). |
| O3 | CTR-02 | ruled: enum/string provider switches are outside CTR-02; the OD-AF-28 R20 limitation and switch inventory apply. |
| O4 | DEBT-03 | ruled: the ~13 temporary compatibility seams (T-IGX-051-H) are permanent surfaces; no code change. |
| O5 | DEBT-04, DEBT-05, DEBT-06 | ruled: batch excluded with reason "post-freeze roadmap" (D7-R006..R008, D8-R010, D1-R019, D3-R020, D4-R011..R013, D2-R017, D7-R005, D8-R011); the evidence list stays in the debt dispositions record. Rows remain GAP until that evidence list is attached. |
| O6 | DEBT-01 | ruled: the decision source of the debt-closure row is this record. |
| O7 | EVOL-07 | ruled: PDC-D1-R011 (UPGRADE missing) is covered by LIM-05 under OD-AF-08. |
| O8 | RPL-04 | ruled: the EBH_5 register row OD-EBH5-06 cites OD-AF-26 R5. The edit is applied in this PR. |
| O9 | DEBT-02 | EXCLUDED X-1 (limitation below). |
| O9 | DOC-06 | EXCLUDED X-1 (limitation below). |
| O9 | CTR-05 | EXCLUDED X-1 (limitation below). |

### O9 limitations (stated)

- DEBT-02: the new seeded-red test NT-DEBT-02-1 is not implemented. The row is excluded, not passed; the debt-seam property is not mechanically gated at M3'''.
- DOC-06: the composition_manifest wiring gate is not implemented. The three LLM resolvers are recorded as a scoped limitation (O2); no automated check enforces single ownership.
- CTR-05: the R8 cohesion rubric (OD-AF-28 R8) is not run as a recorded independent judgement at this pin; "narrow and cohesive" is not claimed.
- No test, gate or manifest is changed, so M3''' is not re-pinned. Option B (implement and re-pin) is not taken and stays available as a later change.

## No weakening

No acceptance criterion text is changed. Rows excluded under X-1 are excluded, not passed.

## Not decided here

ENTRY, CLOSED, any PASS claim, any qualification status, and any row status beyond the consequences listed above.
