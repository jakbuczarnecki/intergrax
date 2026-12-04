# T-IGX-065-A — PT-T01: Campaign B tracked negative tests NT-01..NT-16

## Owner

AF-CLOSE (D-2, 2026-11-26)

## Approved

Approved: operator @ 2026-12-04T10:07:00+01:00

Approved digest: 3fd70874f7390d173c09cf74a5f82c8020ea71cd9ff3991eb31f7f461f65b0c3

Operator words (verbatim): "Zlecam tobie decyzję do wszystkich zagadnień. Przyjmuj rekomendowane opcje." (2026-12-04T10:07+01:00).

Approval source: `docs/project/maintainers/qualification/arch_freeze_program/OPERATOR_DECISIONS_2026-12-04.md`, row P-1 T-IGX-065-A (tracked verbatim copy of the session record; only its relative link is adjusted): the Operator's reply to `agent-env/plans/ARCH_FREEZE_OPERATOR_PACKET.md` revision 4, whose recommended option for this digest is APPROVE. Recorded by relay by ARCH-FREEZE task L-03; the writer did not see the Operator chat. The digest was recomputed with `scripts/governance/plan_digest.py` and equals the decision record.

Superseded approval (digest 2d916c97680a7d1c86ba836fbdcea3cfe42bde11c4df838108fb2d5f39023279): operator @ 2026-11-23T13:30:00+01:00.

## Scope

PT-T01 on development: registry SSOT tests/unit/campaign_b/_pt_t01_matrix.py. Held-out NT-04b, NT-07, NT-15e.

## Plan digest

Plan digest: 3fd70874f7390d173c09cf74a5f82c8020ea71cd9ff3991eb31f7f461f65b0c3

## Lifecycle state

in_progress

## PT-T01 reconciliation (@ development)

- Registry tests/unit/campaign_b: 23 PASS (incl. NT-02 contract note).
- Active matrix: 88 PASS.
- NT-02: tracked GREEN; alpha pp_gov v2 FAIL expected (bare agent vs host-injected posture).
- HELD_OUT: NT-04b, NT-07 -> T-IGX-051-J; NT-15e -> PT-WF follow-on.
- NT-08: PT-WD owns test_wd_changed_since_default_deny.py.
- NT-15: tenant store isolation tracked; implementation owner **T-IGX-043-J** (PT-WF); PT-T01 probe only.