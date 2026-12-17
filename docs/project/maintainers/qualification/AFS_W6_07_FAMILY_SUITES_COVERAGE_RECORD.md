# AFS-W6-07 family verification suites coverage record (PT-Q12, EX-L-12)

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (AFS-W6-07).

Pins: FCS = `65f08e048a41fc78ae0e9bc3f969b2e45c50318d`; G2 = `bcb445293091656b47c22d6589b23398c0c23666`; certifying qualification wave TES = `38db01540ecb797108ae6d9a054f23205f96f675` (AFS-W5-11); local run tree = `18f8c0f3993c1473d2ff387123200807d3988619` (development, merge #2152).

## Reuse validity

`git diff --stat` of `intergrax/ agents/ applications/` is empty for FCS..HEAD and for 38db01540..HEAD: the product tree under test is identical at FCS, at the TES and at the run tree. Between 38db01540 and the run tree only `tests/qualification/ent_audit_x/ENTERPRISE_AUDIT_BASELINE.json` changed under `tests/`, `scripts/`, `pyproject.toml`, `uv.lock`. Test-side changes between FCS and 38db01540 (5 files, W5) are inside the tree the certifying wave ran on.

## Coverage table (suite -> evidence, SHA, result)

Wave root: `docs/project/maintainers/qualification/ent_audit_x/b6_independent_handoff/qualification_at_38db01540ecb797108ae6d9a054f23205f96f675/` (`qual_wave_report.json`: certifying=true, clean_tree=true, status PASS).

| Suite | Evidence | SHA | Result |
|---|---|---|---|
| ENT-AUDIT-X unit (l1, FRZ attribution, registry, publication verifier) | `qual_wave_report.json` stage `l1` | 38db01540 | passed=342, exit 0 |
| ENT-AUDIT-X integration (l2, ADV) | stage `l2` | 38db01540 | passed=42, exit 0 |
| Semantic acceptance / matrix | stages `semantic_acceptance`, `semantic_matrix` | 38db01540 | 69 / 91 passed |
| adv31, ten13, vbn9, d31 | stages of the same report | 38db01540 | 33 / 13 / 9 / 2 passed |
| L3 FULL, all 91 checks (`l3-cli-full/enterprise_audit_outcomes.json`) | `l3-cli-full/` + `l3_validate` | 38db01540 | FULL 91/91, 0 findings, every check executed, exit 0 |
| Population E REG (ENT-A-REG-01..03) | outcomes.json | 38db01540 | 3/3 exit 0 |
| Population E PRD (ENT-A-PRD-01..03) | outcomes.json | 38db01540 | 3/3 exit 0 |
| Population E TEN (ENT-A-TEN-01..03 plus 13 TEN-* sub-checks) | outcomes.json; stage `ten13` | 38db01540 | 16/16 exit 0; ten13 13 passed |
| L3 families EXE, GOV, STA, REC (3 each), TRC, CTL, HRN, FRZ (1 each) | outcomes.json | 38db01540 | all exit 0, none skipped |
| Regression gate (checkpoint 1.8) | `arch_freeze_program/AFS_W4_04_FCS_RECORD.md` (push run 49859254992 governance-fast, ci full run 49859389148) | 65f08e048 (FCS) | green; JUnit 4908 tests, 0 failures, 0 errors, 2 skipped |

Note: the L3 check set has no ENT-A-CFG check; the CFG family has no separate L3 suite. FRZ-CFG rows are covered through the FRZ coverage map (`l3-cli-full/frz_coverage.v1.json`, 91 rows) and the targeted FRZ suites below.

## Uncovered suites run locally (targeted, run tree 18f8c0f39)

FRZ-row suites outside the ENT-AUDIT-X directory, one pytest call, `--basetemp .tmp/pt/afs-w6-07/b`:

```text
uv run pytest tests/unit/qualification/test_arch_freeze_afs_reconciliation.py tests/qualification/enterprise_campaign/s3_03/test_frz_coverage_family_map.py tests/qualification/ent_audit_x/unit/test_wd_frz_family_attribution.py tests/qualification/prod_q/test_prod_q_p0_fast.py tests/qualification/prod_q/test_prod_q_p0_integrity.py -q
73 passed, 2 skipped in 188.09s   (exit 0)
```

The 2 skips are platform skips in `test_prod_q_p0_integrity.py` (POSIX-only process-group test; Windows job-object ownership test); not environment-masked failures.

## EX-L-12 check (verify T-IGX-041-P)

T-IGX-041-P (PDC-X batch B-P8-R4, finding G-23: graph evidence of a re-ingested source resolves its active publication generation under the key scoped by the root document id) is recorded in `governance/tickets/T-IGX-041-P.md`; the independent delta audit (`platform_domain_completeness/PDC_INDEPENDENT_AUDIT.md` section 14.2) records G-23 VERIFIED_FIXED for the in-memory graph store, with the Neo4j/Cypher store a declared residual (G-28).

Re-verification at the run tree (product tree equal to FCS), the covering tests named in the ticket:

```text
uv run pytest tests/unit/rag/graph/test_graph_publication_scope_visibility.py tests/integration/rag/test_graph_reingest_qualification.py::test_graphrag_source_reingest_replaces_vectors_and_graph_safely tests/integration/rag/test_same_source_reingest_serialization.py::test_stale_graph_topology_is_inactive_after_generation_takeover -q
25 passed in 4.01s   (exit 0)
```

EX-L-12: VERIFIED (T-IGX-041-P repair present and its covering tests green at the FCS-equivalent product tree). Legacy refs PT-Q12 and T-IGX-052-G (family requal prep) are satisfied by the table above.

## Verdict

Suites green: every covered suite reuses the certifying wave at 38db01540 (identical product tree), every uncovered targeted suite passed locally. No heavy uncovered suite remains. No new defect found; no DF row proposed. This record is not an independent audit verdict (V-RUN evidence only).
