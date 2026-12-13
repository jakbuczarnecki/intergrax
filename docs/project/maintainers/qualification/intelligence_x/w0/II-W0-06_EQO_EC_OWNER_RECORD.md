# II-W0-06 - EQO / EC owner record (S1)

**Record id:** EQO-OWNER-II-W0-06-S1-01
**Date:** 2026-12-13
**Authority:** the Operator, also acting as EQO / Enterprise Campaign owner, under [`OD-II-W0-06-ADOPTION-01`](II-W0-06_OPERATOR_ADOPTION_DECISION.md) (decisions D-3 and D-3a; AM-13 of the package `II-W0-06_ADOPTION_PACKAGE.md`, locator `a28cf1d2027ebf1de9ea7f33c43d3e008868f97d`).
**Scope:** definition only (S1). This record is not S2 (every evidence cell stays `EVIDENCE_PENDING`) and not `FOUNDATION-ACCEPTED`. The EQO matrix and the campaign roadmap are not edited.

## 1. Ratified

1. Criteria source: `ENTERPRISE_CAMPAIGN_CLOSURE_CRITERIA.md` (blob `e60b65b1dd54`), rule: all 25 criteria mandatory, partial evidence never meets one.
2. The 25 classes of section 2.2 of the package (10 + 12 + 2 + 1, no row unclassified):

| Class | Criteria | Foundation effect |
|---|---|---|
| REQUIRED (10) | C08, C10, C11, C12, C13, C15, C16, C17, C19, C22 | whole criterion, `MANDATORY_FOUNDATION_PREDICATE` |
| SCOPED (12) | C01, C02, C03, C04, C05, C07, C09, C14, C18, C20, C21, C23 | `FINITE_SCOPED_OBLIGATION_SET` over the finite manifest below |
| INHERITED (2) | C06, C24 | follow from the ARCH-FREEZE mandatory scope (RM499 rows and MEP-AF2 N4); no separate evidence |
| NO_ADDITIONAL_GATE (1) | C25 | terminal record, no Foundation gate; `EC-CLOSURE` is not an ancestor of `FOUNDATION-ACCEPTED` |

3. D-3a: `FOUNDATION-ACCEPTED` requires scoped EC evidence (`EC-EVIDENCE-SCOPED`: the 22 REQUIRED and SCOPED criteria), not the full `EC-CLOSURE`.
4. Finite SCOPED manifest: sha256 `120267ce9d82eec9ce4eae0eac1439925a12c90d9101f83a3d28dbfbc31647af` (12 SCOPED criteria, 346 included unique obligations, 1197 conservative pending, membership 1782, duplicates 239); all 11 `source_bindings` blobs re-verified at the package base. No obligation is added, removed or re-counted.
5. Residuals: FA-G-05 (`AUTHORITY_UNAVAILABLE`, EVOL-X A8 baseline join) stays an open II-W0-05 residual and is not resolved here; FA-G-06 grants nothing for II-W0-06.

## 2. Sources and digests (unchanged by this record)

| Document | Blob |
|---|---|
| `ENTERPRISE_CAMPAIGN_ROADMAP.md` | `c2bc62980315` |
| `ENTERPRISE_CAMPAIGN_CLOSURE_CRITERIA.md` | `e60b65b1dd54` |
| `eqo_closure/EQO_MASTER_CLOSURE_MATRIX.md` | `aa51b849dfca` |
| `eqo_closure/runs/ec_acceleration_03_4dc76c0e/C01_C25_ACCOUNTING.json` | `30b221f68d6c` |

## 3. Limits

No criterion is declared satisfied. S2 (exact-SHA evidence) and `FOUNDATION-ACCEPTED` (II-W0-07) remain separate steps.
