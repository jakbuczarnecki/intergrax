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
Prove the shared contract.

## 3. Implementation
- Product write paths: product.py; new_module.py
- New files: new_module.py

## 4. Acceptance
| ID | Observable behavior | Witness |
| --- | --- | --- |
| R01 | Positive behavior holds. | Source: AF-1.01; pytest -q; Expected exit: 0 |
| R02 | Negative behavior is rejected. | Source: AF-1.02; pytest -q negative; Expected exit: 1 |
| CP01 | Preflight is clean. | Source: AF-1.03; Oracle: clean tracked tree before and after |

- Mandatory evidence IDs: R01; R02; CP01
- Mandatory gates: ticket-governance:pre; report-publication-governance:post

## 5. Constraints & Delivery
None.
