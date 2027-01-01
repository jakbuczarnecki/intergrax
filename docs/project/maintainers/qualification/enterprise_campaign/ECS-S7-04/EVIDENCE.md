# ECS-S7-04: producer evidence

Specification: docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md (ECS-S7-04)

This is the producer's record. It claims no acceptance, no PASS that an ARCH-FREEZE record does not state and no
qualification status change. No pytest and no PT-Q gate was run.

## Files

- `BINDING_INPUT.json`: hand-written node entries and surface-level blockers.
- `build_binding_table.py`: builder and `--check`.
- `BINDING_TABLE.json`, `BINDING_TABLE.md`: generated.

## Commands and exit codes

Refresh after the ARCH-FREEZE closure (2027-01-01). Awaiting independent check. Run from the repository root of the
`ecs-x-afclose` worktree; the builder uses the standard library only. `BUILDER` is `build_binding_table.py` in this
directory. The broken inputs are under `.tmp/session/afclose/`.

| Command | Exit |
|---|---|
| `python BUILDER` | 0 |
| `python BUILDER --check` | 0 |
| `python BUILDER --check --input .tmp/session/afclose/broken_no_blocker.json` (PDC-X blocker removed) | 2 |
| `python BUILDER --check --input .tmp/session/afclose/broken_path.json` (cited record path does not exist) | 2 |
| `python BUILDER --check --input .tmp/session/afclose/broken_not_m3.json` (earlier revision marked as RESULT) | 2 |
| `python BUILDER --check --input .tmp/session/afclose/broken_no_scope.json` (result without a scope) | 2 |
| `python BUILDER --check --input .tmp/session/afclose/broken_stale.json` (committed outputs differ from a rebuild) | 1 |

ARCH-FREEZE records are read at `development` `5044a6c8357cd506480b07e4c32b59802b393c61`. The `M3` and `G2` rows of
`ARCH_FREEZE_SHA_LADDER.md` at that commit are `af686cd497310f2133eae49caac86428a2a77546` and
`4d605cc0ce7ed1a469ee4b9a42441a91e411d999`. The formal closure is published at
`1d6173e62b18d0bd141855d4ae7a4a98a6f75312`. `held_path_freeze.v1.json` is still in phase `FREEZE_HOLD`.

## Changes to the builder

- A node entry may carry `by_surface` overrides: PT-Q07 answers MCP-SERVER-X and does not answer TENANT-X.
- A result states `scope` FULL or SCOPED, and a SCOPED result states its limits. A surface state is `BOUND_FULL`,
  `BOUND_SCOPED` or `BLOCKED`.

## Counts

- Surfaces: 17. Bound to M3 in full: 0. Bound to M3 with a stated scope: 5 (TOOL-LIFE-X, DIST-SCALE-X,
  MCP-SERVER-X, DUP-X, ROADMAP-REPLAY-X). Blocked: 12.
- PT-Q nodes in range (PT-Q10 is VOID): 8. With a result bound to M3: 5 (PT-Q05, Q08, Q09, Q11, Q13), all SCOPED.
  Blocked: 3 (PT-Q06, Q07, Q12; Q07 has a result for MCP-SERVER-X only).
- Surfaces with no PT-Q node: 4 (SKILL-X, COMPAT-X, IIAC, PDC-X).
- Surfaces with an EC change after M3 in their ECS-S5-30 path set: 15 (all except GOV-X and IIAC). Their EC evidence
  is to come from ECS-S7-02 or phase B and is not claimed to exist.

## Findings for the orchestrator

- The results of PT-Q05 (DUP-X, ROADMAP-REPLAY-X), PT-Q07 (MCP-SERVER-X), PT-Q08 and PT-Q09 are AFS-W6-13 closure
  rulings at M3, not new verdicts of the owner tasks. Whether such a ruling serves the clause "PT-Q result bound to
  M3" is for the independent check.
- PT-Q11 is bound to M3 for EBH-7 only, so EBH-5/6/7 stays blocked. PT-Q13 is bound by scoped equivalence, but every
  surface it maps to is also blocked through another node or a surface blocker.
- ARCH-FREEZE is closed, so each remaining blocker needs an Operator or EC decision on who produces the missing
  result. The records show no task that will produce it.
- The compared EC revision is the integration head `c410fc49e24dc8bb1d31e8384d80171322b1c426`: 168 product files and
  14 other code files differ from M3. `development` at `5044a6c835` has no change in these roots since M3.

## Open

- Every blocker in `BINDING_TABLE.md`. The acceptance is met only in its blocker form.
- Independent verification of this table.
- EC evidence for the changed files (phase B or ECS-S7-02); not claimed to exist.
- The carried blockers and unscoped paths of ECS-S5-31 (read at `3b6cfd043`) were not recomputed here.
