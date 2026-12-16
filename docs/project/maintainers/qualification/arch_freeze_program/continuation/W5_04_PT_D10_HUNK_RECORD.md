# AFS-W5-04 (PT-D10) hunk record: checklist A/B split and Path-B exclusion

> Implementer record. Not a self-certification: independent review is AFS-W5-05. No row status changed, no PASS added.

- Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (AFS-W5-04).
- File changed: `docs/project/maintainers/qualification/PLATFORM_ENTERPRISE_FREEZE_ACCEPTANCE_CHECKLIST.md`. Guard class: no entry in `protected_paths.yaml`; default `ordinary`.
- Targets: matrix `ARCH_FREEZE_FRZ_ACCEPTANCE_MATRIX.md` Appendix B (the A/B table and the SEC-05/06 note) and `ARCH_FREEZE_OPERATOR_DECISION_REGISTER.md` OD-AF-18 (DECIDED 2026-11-16: provider production qualification is a `NOT_CLAIMED` frozen-scope exclusion; architecture admission and isolation gates must PASS).
- Source list: [`W5_STATEMENT_HUNK_MAP.md`](W5_STATEMENT_HUNK_MAP.md) section 3 (C-01 to C-11), re-found by quote.
- Planned 20 hunks: not reproducible (map section 4). Measured: 7 git hunks and 19 statement edits, because the A/B table already existed. Counting unit (stated by the AFS-W5-05 fix pass, finding F-08): one statement edit = one changed table cell or one changed sentence or subsection. By that unit the edits are C-11 1, C-01 1, SEC-04 2 (A, B), SEC-05 3 (A, B, B status), SEC-06 3, PRD-02 3 (A, A status, B), PRD-03 1, PRD-08 2, C-07 1, C-08 1, C-10 1 = 19. The earlier figure of 15 stated no unit and is superseded.

## Edits

| Row | Old claim | Evidence | New text |
|---|---|---|---|
| C-11 | "new global FRZ PASS = 0" (Path B note) | checklist holds PASS rows from earlier evidence | "This amendment adds no PASS" |
| C-01 | live-scoped list names `FRZ-SEC-01`/`05`/`06`/`09` | Appendix B: SEC-05/06 "not L66", not Path B rows | SEC-05/06 removed from the live list; sentence added: not Path B, architecture part must PASS, provider part is X-2 |
| C-05 SEC-04 | A: "auth bypass gates over the product graph" | Appendix B: "auth bypass = 0 in code and composition" | A text aligned; B text adds "live identity provider" |
| C-02 SEC-05 | A: contracts, fail-closed selection, reference substrate; B: isolation of each production substrate, B status OPEN | Appendix B; OD-AF-18; X-2 | A: admission and isolation gates PASS, logical egress deny-all PASS, AW-7C PHYSQ replay (needs qualified Linux environment and explicit authorisation). B: physical egress and live isolation of E2B/Modal/Daytona `NOT_CLAIMED`, not Path B, not PROD-Q. B status: `NOT_CLAIMED`, row status stays OPEN until a row verdict and evidence file allow `N/A — WITH EVIDENCE` |
| C-03 SEC-06 | B: production trust qualification per provider | Appendix B (exclusion "must not cover plugin trust"); OD-AF-18 | A: provider and plugin trust admission (digest, attestation) PASS, plugin trust stays mandatory. B: live qualification of E2B/Modal/Daytona `NOT_CLAIMED`, excludes plugin trust; same status handling as SEC-05 |
| C-04 PRD-02 | A: replaceability and qualification-gating mechanism, status OPEN | Appendix B: PRD-02 has no A part, replaceability stays in RPL rows; X-1 | A: "none (EBH-5/6 replaceability stays in the RPL rows)", status n/a; B names X-1 |
| C-05 PRD-03 | A: fail-closed mechanism for unsupported configuration | Appendix B | A: "unsupported configuration fails closed in STRICT; negative test" |
| C-05 PRD-08 | A: production-bypass census and static gates | Appendix B | A: "production-only bypass = 0 (gate)"; B: live environment verification, live production-graph bypass proof |
| C-07 | SEC-05 row note: "PROD-Q still required" | matrix Appendix B DOC_PATCH item | note says architecture part must PASS, provider part is X-2 (OD-AF-18), not a PROD-Q obligation; no PASS added |
| C-08 | SEC-06 row note: "production provider qualification remains OPEN (PROD-Q)" | matrix Appendix B DOC_PATCH item | architecture part must PASS and stays OPEN until then; provider qualification `NOT_CLAIMED` (X-2), not covering plugin trust |
| C-10 | no X-1 or X-2 text | spec X-1, X-2 | new subsection "Path B exclusions X-1 and X-2" (table) after the per-row classification; states `NOT_CLAIMED` is a scope marker, not a row status |

## Not edited

| Row | Reason |
|---|---|
| C-06 | Row notes of SEC-04, PRD-03, PRD-08 already match X-1; the long scoped-evidence prose is historical; optional trim not done. |
| C-09 | Eight off-vocabulary labels: OD-AF-08 forbids normalising before the W7 row verdict; AUD-10 stays non-PASS. Later gate. |
| Matrix stale references | Matrix cites checklist L66 and L223; now the Path B live-scoped paragraph and the SEC-06 row. Matrix not edited here (matrix text is not part of the changed hunks); reference for AFS-W5-05. |

## PT-FRZ-RR re-read, X-1 and X-2

Read: matrix Appendix B and its OD-AF-18 note, register OD-AF-18, spec X-1 and X-2. Result: X-1 (PRD-01, PRD-02, PRD-03 live profile, PRD-08 live environment, SEC-04 live identity provider) stays OPEN under PROD-Q; X-2 (SEC-05/06 E2B/Modal/Daytona provider part) is a `NOT_CLAIMED` exclusion with the architecture gates still required. Both are now recorded in the checklist.

## Conflicts with Appendix B / OD-AF-18

- Wording conflict resolved toward Appendix B: PRD-02 A part removed (Appendix B: none), although an earlier checklist table and the PRD-02 row text (structural replaceability is architecture-scoped) kept it. The row text itself is unchanged and still says replaceability is architecture-scoped, so the AFS-W5-05 reviewer should confirm EBH-5/6 coverage sits in the RPL rows.
- `N/A — WITH EVIDENCE` for the SEC-05/06 provider slice is not applied: no evidence file or row verdict exists. The B status is recorded as `NOT_CLAIMED` with the row left OPEN; this is a presentation choice, flagged for review.
- No conflict with OD-AF-18 itself.

## Finding disposition (AFS-W5-05 fix pass, F-07)

Checklist finding ids from the map (`W5_STATEMENT_HUNK_MAP.md` section 3 and the "Findings seen fixed" note). Hunk numbers are the edit rows C-nn above; the base for these ids is the PT-D10 list (11 ids found, the plan's "13 + 7" is not reproducible).

| Finding id | Disposition |
| --- | --- |
| A3-001 | unchanged: still true; already fixed in the text before W5-04 (FRZ-AUD-* sentence conditional, single table block) |
| A3-002 | unchanged: still true; already fixed (matrix status reconciliation) |
| A3-005 | unchanged: still true; already fixed (EVOL-09 closing-stage wording) |
| A3-015 | unchanged: still true; already fixed (no `GOV-X*` hit) |
| A3-006 | deferred: not re-measured (24 PASS rows without SHA need a row-by-row read; no W5-04 hunk touches those rows); carried to AFS-W5-06 re-check |
| A3-010 | deferred: not re-measured (Q2-D2); no W5-04 hunk touches it; carried to AFS-W5-06 re-check |
| A3-020 | deferred: not re-measured; no W5-04 hunk touches it; carried to AFS-W5-06 re-check |
| A3-024 | deferred: not re-measured (REG-10); no W5-04 hunk touches it; carried to AFS-W5-06 re-check |
| A3-029 | deferred: not re-measured; no W5-04 hunk touches it; carried to AFS-W5-06 re-check |
| A1-008 | deferred: not re-measured; no W5-04 hunk touches it; carried to AFS-W5-06 re-check |
| A6-004 | deferred: not re-measured; no W5-04 hunk touches it; carried to AFS-W5-06 re-check |

The edits C-01 to C-05, C-07, C-08, C-10 and C-11 implement the Appendix B / OD-AF-18 split and carry no plan finding id of their own. Fix-pass follow-ups to them are listed in `../AFS_W5_05_DOC_AUDIT_VERDICT.md`, section "Fix disposition".
