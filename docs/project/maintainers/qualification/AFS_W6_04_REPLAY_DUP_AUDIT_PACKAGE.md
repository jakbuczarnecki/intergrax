# AFS-W6-04 ROADMAP-REPLAY-X counter and DUP-X verdict: audit package

Specification: docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md (AFS-W6-04). Legacy refs: PT-Q05, T-IGX-052-G.

## Status

- Executor result: ROADMAP-REPLAY-X counter computed = 0 (all six counters 0) at development HEAD 18f8c0f3993c1473d2ff387123200807d3988619 (includes accepted ENT baseline 38db01540ecb797108ae6d9a054f23205f96f675; G2 bcb445293091656b47c22d6589b23398c0c23666; FCS 65f08e048a41fc78ae0e9bc3f969b2e45c50318d).
- Independent verdict: NOT yet issued for this baseline. Result: BLOCKED needs-independent-auditor (the executor is not independent).

## Counter record (light tool, mechanical)

Command: `uv run python -c "from tests.qualification.roadmap_replay_x._closure_counters import all_counters; [print(c) for c in all_counters()]"`

| Counter | Value | Denominator |
| --- | --- | --- |
| reopened_historical_stages | 0 | mandatory_parent_ledger_rows=26 |
| unresolved_replay_blockers | 0 | register_rows=0 |
| roadmap_drift | 0 | section 3 table + 3.0.x + section 5 active stage strings |
| historical_evidence_invalidated_by_later_changes | 0 | prod paths since DUP-X acceptance minus L2 scoped dispositions |
| unclassified_replay_findings | 0 | section 5 ledger rows=250 + inventories |
| vendor_neutrality_replay_failures | 0 | 7 VBN artifacts + ebh_6 findings register |

Gate files green at FCS (AFS-W5-01, run w501c, 417 passed over roadmap_replay_x, tenant_x, dup_x): AFS_W5_01_PT_Q04_GATES_RECORD.md. Not re-run here (no product delta; intergrax/, agents/, applications/ frozen).

## Why existing verdicts are not reusable as the W6-04 verdict

- ROADMAP-REPLAY-X B6 PASS (SCOPED): baseline 5a3a05347aaea93a8e4086fc90bc08e6d5eeaf92 (2026-10-30), ROADMAP_REPLAY_X_B6_INDEPENDENT_ACCEPTANCE_RECORD.md; closed under OD-REPLAYX-08.
- DUP-X B6 PASS (SCOPED): baseline a7d83925b375b5f08eb0f175ced2c17fa026bba9 (2026-10-29), DUP_X_PROTOCOL_03_INDEPENDENT_AUDIT_PASS_RECORD.md; closed under OD-DUPX-08. The auditor did not re-run pytest (log inspection only) and the PASS is explicitly scoped to that baseline, not to FCS/G2.
- The spec requires counter 0 and DUP-X CLOSED to hold independently for the ARCH-FREEZE target (N3, RM@499), after the W2-W5 production deltas. Both verdicts predate those deltas; their scope clause does not extend to later SHAs.

## Audit package for the independent auditor

- Pins: HEAD 18f8c0f3993c1473d2ff387123200807d3988619; FCS 65f08e048a41fc78ae0e9bc3f969b2e45c50318d; G2 bcb445293091656b47c22d6589b23398c0c23666.
- Scope: recompute the six counters; confirm the production delta since a7d83925 / 5a3a0534 is fully dispositioned (`_prod_delta_disposition.py`); run `tests/qualification/dup_x/` (7 files) and `tests/qualification/roadmap_replay_x/` (7 test files) with no xdist and a unique `--basetemp`; inspect DUP_X_CLOSURE_MATRIX.md, DUP_X_FINDINGS_REGISTER.md, ROADMAP_REPLAY_X_CLOSURE_MATRIX.md.
- Preregistration: pass = all six counters 0, both gate directories green, no OPEN DUP-X finding in scope, NPSC-4.2 exclusion record unchanged; any other result = fail.
- Inputs: the records named above, AFS_W5_01_PT_Q04_GATES_RECORD.md, this file.
- The auditor must be distinct from planner, implementer, executor and signer; the verdict is then recorded as a V-AUD record.
