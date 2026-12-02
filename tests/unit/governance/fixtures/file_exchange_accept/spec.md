# X-0001 - synthetic contract 1.5 SPEC

Template version: 1.5.

## Execution Directive
This is an executable assignment. Execute it; do not draft a proposal.

## 1. Identity & References
- Product baseline: {BASELINE} / {TREE}
- Predecessor: {BASELINE}
- Publication mode: REPORT_ONLY
- Acceptance record: RW_PLAN.md FRZ-0.1 row

## 2. Objective
Prove the acceptance reconciler.

## 3. Implementation
- Product write paths: NONE
- New files: NONE

## 4. Acceptance
| ID | Observable behavior | Witness |
| --- | --- | --- |
| R01 | Positive behavior holds. | Source: AF-1.01; pytest -q; Expected exit: 0 |

- Mandatory evidence IDs: R01
- Mandatory gates: ticket-governance:pre; report-publication-governance:post

## 5. Constraints & Delivery
None.
