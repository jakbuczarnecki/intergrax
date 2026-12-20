# AFS-W7-05 FRZ-FRZ-11 / FRZ-AUD-01..10 audit re-issue record at aabbddf4

Specification: docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md (AFS-W7-05, scope "FRZ-11; AUD-01..AUD-10")

This record is evidence only. It states no verdict; an independent audit judges the rows.

## Pin

Qualification SHA: `aabbddf4e70cf9c4dc0e5526359434069af06b2d`. This record covers that SHA only. A pending G2 re-pin (OD-AF-36) will require re-running the audit at the new pin; nothing here carries over to it.

## Rows in scope

Checklist: `docs/project/maintainers/qualification/PLATFORM_ENTERPRISE_FREEZE_ACCEPTANCE_CHECKLIST.md`.

| Row | Checklist subject | Checklist status as recorded |
| --- | --- | --- |
| FRZ-FRZ-11 | ENT-AUDIT-X independently CLOSED | PASS - SCOPED |
| FRZ-AUD-01 | full-platform enterprise audit runner exists | PASS |
| FRZ-AUD-02 | audit checks are modular and contract-driven | PASS |
| FRZ-AUD-03 | audit coverage maps frozen enterprise invariants / FRZ families | PASS |
| FRZ-AUD-04 | machine-readable and human-readable reports generated | PASS |
| FRZ-AUD-05 | every report attributable to exact repository SHA | PASS |
| FRZ-AUD-06 | baseline-vs-current drift comparison exists | PASS |
| FRZ-AUD-07 | new/resolved/regressed/unchanged findings distinguished | PASS |
| FRZ-AUD-08 | deterministic machine-readable exit status | PASS |
| FRZ-AUD-09 | full/freeze/changed-since audit modes or equivalent exist | PASS |
| FRZ-AUD-10 | post-freeze scenario-wave audit policy enforceable (OD-ENT-02) | PASS - COMPENSATING (SCOPED) |

## Evidence at aabbddf4

| Evidence | Reference | Result |
| --- | --- | --- |
| Enterprise audit FULL run (GitHub Actions, ENT-AUDIT) | run 50621021407 | success |
| FREEZE runs | 50618070189 and 50621024600 | success |
| Full unit run | 50618067522 | success |
| boundary-gates | 50617292220 | green |
| Local CHANGED-SINCE audit | since `6059d634`, baseline reported `38db01540ecb797108ae6d9a054f23205f96f675` | exit 0, 0 failed checks, coverage label PARTIAL |
| W7-03 ECAP section 2.C | `AFS_W7_03_ECAP_2C_VERDICT_RECORD.md` (this directory) and `AFS_W7_03_evidence/ECAP_2C_INDEPENDENT_VERDICT.md` | recorded there at its own SHA; see that record |

The FULL, FREEZE and CHANGED-SINCE runs are the evidence for the audit modes (AUD-09) and supply report, SHA-attribution, drift and exit-status material for AUD-01..AUD-08. The mapping to rows is offered as input; each row's judgement belongs to the independent audit.

## Environment note on the local CHANGED-SINCE run

An earlier local CHANGED-SINCE attempt exited 1. The only cause was that the local venv lacked the extras the pipeline installs (`qdrant-client`; check ENT-A-PRD-01), class ENV. The rerun after `uv sync --frozen --extra dev-ci --extra dev-ci-rag` (the same extras as `.github/workflows/enterprise-audit.yml`) exited 0 with 0 failed checks.

## Carried as stated, not resolved here

- Coverage label of the local CHANGED-SINCE audit: PARTIAL.
- ENT-AUDIT limitation: "Path B: FRZ-PRD live qualification dimension remains OPEN".
- ECAP-P2: a historical gate PASS at a scoped SHA does not imply current-HEAD PASS.

None of these is changed or closed by this record.
