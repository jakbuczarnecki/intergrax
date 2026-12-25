# ARCH-FREEZE final closure runbook

**DRAFT — no outcome claimed.** An execution order, not a status record or a decision. Where it differs from [`ARCH_FREEZE_DELIVERY_SPECIFICATION.md`](../delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md) (sections 1.8a, 1.8b, stages W4, W7, W8, Parts III and IV), the specification governs. The earlier 15-step MEP text is superseded and remains in git history. Current SHAs are read from [`ARCH_FREEZE_SHA_LADDER.md`](./ARCH_FREEZE_SHA_LADDER.md); none is fixed here.

## Phase C: pins and final bindings

1. Pin the final G2 (delegate, OD-AF-51) on the qualified candidate.
2. PT-Q02 audit of `a73d15ab3..G2` (AFS-W4-01).
3. RB-2 round and IIAC activation bound to G2 (AFS-W4-02; OD-AF-12 is reserved).
4. R: `git diff G2 R` is documentation only (AFS-W4-03).
5. FCS: IIAC IN_FORCE, held paths equal G2, checkpoint green (AFS-W4-04).
6. M3: B6 and pin (AFS-W6-11), lock and certifying run (AFS-W7-01, W7-02).
7. ECAP 2.C, then VBN acceptance (AFS-W7-03, W7-04).
8. Family verdicts and promotions (AFS-W7-05..W7-20), one scoped verdict per family; they do not wait for each other.

## Phase D: close

9. Coordination counters, ENTRY, publication rungs (AFS-W7-21..W7-23).
10. PFP-VERIFY (AFS-W8-01).
11. FREEZE evidence bundle and post-freeze ENT baseline (AFS-W8-02).
12. Independent confirmation and ECAP section 15 (AFS-W8-03).
13. Admission dossier (AFS-W8-04).
14. Reserved decisions OD-ARCH-FREEZE-01, OD-AF-15, OD-AF-16b, EDER-D-0170/0172/0173 (AFS-W8-05).
15. Closure publication (AFS-W8-06).
16. ECAP section 16 handoff (AFS-W8-07).
17. N13 terminal check (AFS-W8-08); no executable N13 validator exists, see [`W8_N13_TERMINAL_PREP.md`](./arch_freeze_program/continuation/w8/W8_N13_TERMINAL_PREP.md).

## Rules

- Carry a result to another SHA only with identical relevant inputs or an independent equivalence record (section 1.8a rule 2).
- A failure is a scoped repair of the affected items, never a stage return.
- Forbidden: an agent-signed B6 or reserved decision; a global PASS from scoped evidence; labelling a failed or skipped run PASS; closure publication before ENTRY and admission.
