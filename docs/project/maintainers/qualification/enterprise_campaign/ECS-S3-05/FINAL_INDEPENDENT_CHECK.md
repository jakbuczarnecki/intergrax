# ECS-S3-05 - final independent check of the applied decisions and of the code change

Specification: docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md

| Field | Value |
| --- | --- |
| Checked revision | `a506e17367c579f60a3123702c3efc3cd94a66e7` |
| Date | 2026-12-26 |
| Checker | read-only reviewer sub-agent (`igx-reviewer`) of the campaign session; it authored none of the checked changes and has no shell |
| Independence | AI session, not an external audit (OPD-116) |
| Recorded by | the campaign session, which had the checked changes made. Sections 1 to 3 give the reviewer's result in short form; section 4 is the campaign session's answer, not part of the verdict |

## 1. Applied decisions

| Decision | Reviewer's result |
| --- | --- |
| OPD-119 (EQOA-A2-015) | FAITHFUL: the roadmap row says "accepted as a later audit"; the effect on the W4 accounting is wrong (A-1) |
| OPD-120 (EQOA-A2-029) | FAITHFUL: three records downgraded, old wording kept struck through, auditor stays "Unknown"; same effect on the accounting (A-1) |
| OPD-122 (EQOA-A2-017) | FAITHFUL: the PDC run is recorded as not green (3 failures), impact unchanged; the run is at `8c9cbd383e` |
| OPD-123 (EQOA-A3-001) | PARTIAL: 2 of 8 qualifiers moved, 6 held back by the EVOL preflight, disclosed; no status raised |
| OPD-124 (EQOA-A7-013) | FAITHFUL to the order; the evidence of the assessment is out of date (A-2). FRZ-SEC-04 stays `OPEN`, FRZ-TEN-11 stays `PASS` |

EDER-F-0192 to `CLOSED_VERIFIED`: **NOT CONFIRMED** at this candidate. No log of the 65-node run is stored, and the paths named "unchanged since M3" did change through OPD-101 (`ff56e98fb3`).

No status raised without evidence and no blocker turned into a pass was found.

## 2. Findings

| Id | Severity | Finding | Blocks publication |
| --- | --- | --- | --- |
| A-1 | MEDIUM | `ECS-S3-09/W4_ACCOUNTING.jsonl` rows A2-015 and A2-029: the `superseded` block, which holds the state before OPD-06, now carries the text of OPD-119 and OPD-120, because the builder copies the live dispositions file | yes |
| A-2 | MEDIUM | `OPD_124_IMPACT_ASSESSMENT.md`: "no change since M3" is not true at the candidate, and the M3 it names is an older pin | no, blocks only the closure of EDER-F-0192 |
| A-3 | LOW | `scripts/qualification/ent_audit_x_formal_closure_preflight.py:270-283` looks for "LIVE" or "COMPENSATING" in the FRZ-AUD-10 status cell; a bare `PASS` fails. It stays fail-closed and failed before | no |
| A-4 | LOW | `scripts/qualification/generate_roadmap_replay_x_matrices.py:119-121` would read FRZ-FRZ-11 and FRZ-AUD-10 as plain `PASS` at the next regeneration | no |
| B-1 | LOW | the denial reason in `application_security_wiring.py:215-216` names both tenant ids; whether it reaches the caller was not traced | no |
| B-2 | LOW | `snapshot_validation_summary` can include user-supplied dictionary keys without a length limit | no |
| B-3 | LOW | the same file now catches `ValidationError` and `TypeError` only | no |

Code: no HIGH or MEDIUM defect, no fail-open path, STRICT intact, `resource_is_global` has no production setter and defaults to false, no forbidden layer import, no secret written beyond the known items.

## 3. Not checked by the reviewer

No test was run. The 65-node result, transitive MCP dependencies, the A2-015 audit file, the `OD-PDC-X-CLOSE.md` signature and `PDC_SHA_LADDER.md` were not checked.

## 4. Answer of the campaign session

- A-1 and A-2: repaired in the package that applies the decisions of 2026-12-26 to the W4 accounting; the repaired records need their own non-author check.
- A-3, A-4: carried as LOW rows to the cross-cutting register.
- B-1: not a regression. On `development` the same block already returned "Tenant isolation check failed: <request> -> <resource>" (`intergrax/runtime/architecture/tenant_security.py`). Carried as a LOW row.
- B-2: not a regression. The earlier text of the resume check was `str(exc)`, which also held the stored values. Carried as a LOW row.
- B-3: intended. An unexpected exception must not be reported as a valid view.
- Gate R16 failed at the candidate because `development` had pinned a new M3; the dossier was regenerated in `0662986b13` and the gate passes (17 passed).
