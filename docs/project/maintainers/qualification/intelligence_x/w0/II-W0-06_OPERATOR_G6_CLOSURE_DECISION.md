# II-W0-06 - Operator G6 closure decision

**Decision id:** OD-II-W0-06-G6-CLOSURE-01
**Date:** 2026-12-13 (Operator, in chat)
**Package:** IIS-W0-06 / II-W0-06 (ticket `T-IGX-079-F`)
**Nature:** transcription of an Operator decision; not an approval by the writing agent.

## 1. Question and answer (verbatim, English rendering)

Question: "Do you accept the G6 decisions for IIS-W0-06 as recommended?"

Operator answer: "Yes, as recommended."

The question presented the five decisions of section 7 of
[II-W0-06_G6_INDEPENDENT_AUDIT.md](II-W0-06_G6_INDEPENDENT_AUDIT.md) (PR #1899, merge
`009a57846ade4a7bb06009ac33d9c171110889ec`) with the recommendations recorded in section 3 of this record.

## 2. Evidence locators

| Item | Value |
|---|---|
| Adoption package (PROPOSED) | `II-W0-06_ADOPTION_PACKAGE.md`, PR #1862, merge `a28cf1d2027ebf1de9ea7f33c43d3e008868f97d`, head `f0a583a9` |
| Adoption | PR #1872, head `d38ceaa83d934c439aadd77248b6fb08b68d1ea0`, merge `5525623eacb33ec87faa4d0bf4c05fd70b48a408` (merged manually by the Operator); decision [II-W0-06_OPERATOR_ADOPTION_DECISION.md](II-W0-06_OPERATOR_ADOPTION_DECISION.md) (OD-II-W0-06-ADOPTION-01) |
| AM-12 / D-7 batch | PR #1887, merge `55eff1a9b4053c8dabbeaa4dfbe451c90406a2ef`; record [II-W0-06_AM12_BATCH_RECORD.md](II-W0-06_AM12_BATCH_RECORD.md) |
| Formal G6 audit | `II-W0-06_G6_INDEPENDENT_AUDIT.md`, PR #1899, merge `009a57846ade4a7bb06009ac33d9c171110889ec`; verdict CONDITIONAL PASS |

## 3. Decisions

1. G6: the CONDITIONAL PASS for IIS-W0-06 is accepted, with decisions 2 and 3.
2. F-3 (audit F-01): the Operator, as SEF owner, chooses `C-SEF-01..03`. The PENDING state recorded in
   D-5a of `II-W0-06_OPERATOR_ADOPTION_DECISION.md` was true when written; that file now carries a dated
   resolution note and keeps its history. The SFX roadmap wording for `SEF-X` is made consistent with
   `C-SEF-01..03`; nothing else in it changes because of F-3.
3. F-05: the audit is accepted as the independent review of the content of the elevated register edits in
   PR #1872 (`SCENARIO_FACTORY_OPERATOR_DECISION_REGISTER.md`, head `d38ceaa83d934c439aadd77248b6fb08b68d1ea0`,
   merge `5525623eacb33ec87faa4d0bf4c05fd70b48a408`). The formal record is missing: PR #1872 was merged
   manually, with no independent review record bound to its head in the `igx_gov` review tool and an empty
   review section. The Operator waived that formal record; no separate review record is required. The
   process gap is not cured retroactively and this record does not claim that a review record exists.
4. F-02, F-03, F-04 and F-07 are fixed in the change that carries this record (section 5).
5. `EXIT-W0` stays open until IIS-W0-07 and IIS-W0-08 are done. This is information, not a decision.

## 4. Result

II-W0-06 is closed within its documentary scope: the dependency adoption of 2026-12-13 (D-1..D-9), with
G6 accepted as CONDITIONAL PASS. `T-IGX-079-F` is closed under this decision id.

This record claims nothing beyond these decisions. In particular it does not establish
`FOUNDATION-ACCEPTED`, opens no `GATE-II-*` or `GATE-INTELLIGENCE-CONSUME`, and does not complete
`EXIT-W0`. Executable W1 stays `NOT_AUTHORIZED`. IIS-W0-07 is blocked by the formal ARCH-FREEZE closure.
The owner records cover S1 only; S2 and S3 stay open.

## 5. Corrections applied with this record

| Id | Correction | Where |
|---|---|---|
| F-02 | Correction note: the manifest (proposal section 6.4, sha256 `120267ce9d82eec9ce4eae0eac1439925a12c90d9101f83a3d28dbfbc31647af`) holds **12** `source_bindings`, all verified by the audit at `a28cf1d2` and at `5525623e`. Section 9 of `II-W0-06_ADOPTION_PACKAGE.md` (and its section 3 row) and item 4 of `II-W0-06_EQO_EC_OWNER_RECORD.md` say "11". The historical text in both is left as written; this note is the correction. The slip changes no count, digest or criterion | this record |
| F-03 | Stale "AM-12 pending" wording reconciled: capability register (Blockers, Next action, II-W0-06 row), SFX decision register (execution status only), SFX progress register, SFX roadmap sections 3.3 and 3.4 | files named |
| F-04 | SFX source register row for `T-IGX-079-F.md`: "none until adopted" corrected to the adopted fact; class `PROPOSED` is not reclassified here. The SC-10 parenthetical of `PROP-SFX-ROADMAP-01` is left unchanged (the elevated row's recommendation column is not edited in this change) | `SCENARIO_FACTORY_SOURCE_REGISTER.md`, `SCENARIO_FACTORY_OPERATOR_DECISION_REGISTER.md` |
| F-07 | Back-reference in `governance/tickets/T-IGX-070-C.md` changed from `../docs/...` to `../../docs/...` | that ticket |

Section 6 of the OD record ("Pending: AM-12") is left as recorded; it is a dated record of that moment, and
AM-12 is documented in `II-W0-06_AM12_BATCH_RECORD.md`.

## 6. Left as stated in the audit

F-06 (the amended check does not police the declared regions) and F-08 (interpreter, INFO) received no
Operator decision beyond the five above and stay as stated in the audit.
