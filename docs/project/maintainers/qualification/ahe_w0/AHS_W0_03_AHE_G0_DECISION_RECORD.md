# AHS-W0-03: AHE-G0 decision record (revision 2.0)

Specification: `docs/project/maintainers/delivery-specifications/ADAPTIVE_HARNESS_DELIVERY_SPECIFICATION.md` (AHS-W0-03; contract C-DEC; evidence V-DEC; H6, H14). Acceptance clause: line 261, "AHE-G0 is recorded as accepted for revision 2.0 by its authority with the qualification report attached; the waiver scope is unchanged; every AHE-0004/0005 row maps to at least one RM 2.0 requirement and one AHS-W1-01 witness."

This file records the Operator's decision on AHE-G0 for revision 2.0. It edits no register, no roadmap header and no status field; those are written by their owners after this record (H14, H6).

## Binding

- Qualification report (attached): `AHS_W0_03_AHE_G0_QUALIFICATION_REPORT.md`, bound to `origin/development` `4a71a3c88be8b3f030226f50059a9aebfe53311a`.
- Addendum: `AHS_W0_03_ADDENDUM_N3_AND_DECIDERS.md` (N-3 done in PR #1797, RC-3 settlement, deciders).
- W1 contract binding table: `AHS_W0_03_W1_CONTRACT_MAPPING.md`.
- Documents accepted: roadmap revision 2.0 (`docs/project/maintainers/plans/satellites/ADAPTIVE_HARNESS_EVOLUTION.md`) and the governing architecture AHE-A revision 1.3. No architecture revision 2.0 exists.
- Date of decision: 2026-12-13.

## Deciders

- The decision is taken by the Operator in chat on 2026-12-13.
- The Operator also acts as the Architect and as the program owners (Execution, Memory, AHI, Governance). The Operator therefore decides for all three decider groups named at specification line 100 (Operator, Architect, program owners).
- The Operator's decisions below are recorded as labelled English renderings, not as verbatim original text.

## Decision

1. AHE-G0 is accepted for roadmap revision 2.0 and the governing architecture AHE-A revision 1.3, as the qualification report and its addendum recommend (recommendation: accept with conditions).
2. RC-3 waiver. The Operator, as Architect, approves a waiver limited to the wrong architecture revision label: the specification text "architecture revision 2.0" (RC-3 and the milestone table, line 100) is to be read as AHE-A 1.3. This settles the RC-3 half of N-1 by option (a) of the addendum (an Architect waiver recorded in this record). No specification edit is made.
3. Everything else is kept as is:
   - all other conditions of the qualification report, section 9;
   - the historical limits of the F-AHE-01 waiver: exactly three commits (`a4ff0130dbaf054bfdaeb8522644c2f8b39d28ac`, `ae93859a5e9574b8402f681cb322c1d86be8f772`, `8a4f962e25bd72ab0c183d0d25437f93a8c001d6`), no future-commit exception, scope not extended;
   - row 11 (reference business scenario) stays conditional: the scenario and its owner are named at AHS-W8-04, and no task treats a specific scenario as accepted until then;
   - H6: the revision 1.3 values (OD-AHE-01, AHE-W0-IQ-01, the AHE-G0 `ACCEPTED_WITH_HISTORICAL_WAIVER` value) are not cited as acceptance of revision 2.0.

## Status of the named corrections after this record

| Id | Status |
|---|---|
| N-1 | AHE-A pointer done; RC-3 half settled by the waiver in decision 2 |
| N-2 | Done (D-1' relabelled as an adopted planning default) |
| N-3 | Done (PR #1797) |
| N-4 | Done |
| N-5 | Done in the documents the D-ACC record names |

## Limits

- Acceptance is documentation-only. It grants no product, production, promotion or certification authority, and no AHE-G1 or later gate follows from it (RM section 14.1; AHS-W1-01 and later tasks remain subject to their own evidence).
- Phase 60 is not waived by this record.
- The RM header and the register value "AHE-G0 for revision 2.0" are written afterwards by their owners as a value of its own, separate from the revision 1.3 value (H6), without authority beyond RM section 14.1.
