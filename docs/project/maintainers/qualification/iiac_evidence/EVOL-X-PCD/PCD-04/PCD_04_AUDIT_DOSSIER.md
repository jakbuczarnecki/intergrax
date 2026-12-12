# EVOL-X post-closure delta PCD-04 - independent audit dossier

- Item: `AFS-W2-05`. Specification:
  `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md`.
- Request: `docs/project/maintainers/qualification/evol_x/EVOL_X_PCD_04_DELTA_REAUDIT_HANDOFF.md`.
- Auditor: `subagent:independent-quality-auditor:PCD-04` (agent `independent-quality-auditor`). Implemented none of the
  delta; changed no product code, test or validator.
- Implementer session under audit: `local_cd8f723d-9d17-48a4-8eeb-2c20609a1097` (AFS-W3G-09b, PR 1432, commit
  `5667643568726b9f9db20d2bb6f3b1b202d839a6`; id as recorded in the PR 1432 description).
- Pre-designated certifier session: `subagent:certification-governance-agent:PCD-04`.
- Audited SHA X (`delta_audited_sha`): `baeb1ba7c0fbb9a79b98c679d60cffb268a0b18d`.
- Base (`audited_implementation_sha` of the closed EVOL-X manifest): `3c4a641b3e48a13f437e830a0562e2a80b03aabb`.
- Verdict: **PASS_SCOPED** (the three paths of `audit_scope.json`; no blocking finding). This is not a certification.

## Verdict per path at X

| Path | Since PCD-01 | Verdict |
|------|--------------|---------|
| `testing_support/change_safety/discovery/closed_world.py` | changed (one rule) | PASS_SCOPED |
| `testing_support/change_safety/discovery/closed_world_gates.py` | byte-identical | PASS |
| `tests/qualification/evol_x/data/exclusion_register_cw12_baseline.v1.json` | byte-identical | PASS |

## The change

PCD-01 audited the three paths at `ae71b803f41bec84353cf9e8a2b776b3cfdb7224`. Since then only
`forbidden_tier_import_rule` changed: for Tier-0/1 sources the `agents-import` branch matches the top-level `agents`
package and no longer any target starting with `intergrax.agents`.

## Is the tier boundary weakened?

No, within what was probed.

- The boundary is `intergrax/` must not import `agents/`. `intergrax/agents/` is below `intergrax/`, which
  `_PACKAGE_TIER_RULES` classifies `tier0` (and `intergrax/runtime/` `tier1`). The old match reported Tier-0 importing
  itself and Tier-1 importing Tier-0.
- The old and new rule differ only for targets starting with `intergrax.agents`. On the live tree that removes 184
  findings, all of that kind, and adds none.
- An `intergrax/` module importing top-level `agents` is still `FORBIDDEN_TIER_IMPORT` in all ten probed forms
  (absolute, from-import, bare package, Tier-1, from inside `intergrax/agents/`, function-local, `TYPE_CHECKING`,
  missing target module, literal dynamic import). The live tree has no such import.
- Relative imports inside `intergrax/` resolve below `intergrax.`, so they cannot reach top-level `agents`.

## Base-to-X check of the three paths

Against the base the net change is additive (194/1, 49/0, 5/0 lines; the deletion is an import line):
`build_closed_world_inventory`, nodes, edges, digests and the certified `run_closed_world_gates` (CW-01..CW-10) are
untouched. The CW-12 baseline equals the base register's ACCEPTED ids `X-01..X-05`, and the register is byte-identical.
The nine other files changed below the audited scope belong to PCD-02 and PCD-03 and are unchanged since those audits.

## Tests

33 passed (tier gate unit file and the two closed-world gate files), exit 0. The tier checker exits 1 with 44
`applications-import` findings only, as expected. The closure preflight at X fails A-11 on `closed_world.py` only, which
confirms the finding this audit answers. Commands and probe results: `test_matrix.txt`.

## Findings

`findings.json`: 0 blocking. LOW: PCD4-F02 (CW-11 red on the live tree and not wired into CI), PCD4-F03 (no committed
end-to-end negative test for the agents branch), PCD4-F05 (CW-12 compares ids only), PCD4-F06 (open publication steps).
INFO: PCD4-F01, F04, F07.

## Conditions for the publisher and certifier

1. The Operator, or a session commissioned by the Operator, completes the Operator section of
   `IIAC_SESSION_HANDOFF_RECORD_EVOL_X_PCD_04.md` before publication; the other auditor files stay byte-unchanged.
2. `EVIDENCE_INDEX.json` is then regenerated for the changed handoff record.
3. The certifier uses session id `subagent:certification-governance-agent:PCD-04`.
4. The register entry for PCD-04 replaces PCD-01; the PCD-01 evidence directory stays byte-identical.
5. The pull request is merged by a merge commit so that `audit_publication_sha` stays an ancestor of `HEAD`.
6. If one of the three paths changes on `development` before merge, this audit is void.
