# ECS-S7-04: producer evidence

Specification: docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md (ECS-S7-04)

This is the producer's record. It claims no acceptance, no PASS that an ARCH-FREEZE record does not state and no
qualification status change. No pytest and no PT-Q gate was run.

## Files

- `BINDING_INPUT.json`: hand-written node entries and surface-level blockers.
- `build_binding_table.py`: builder and `--check`.
- `BINDING_TABLE.json`, `BINDING_TABLE.md`: generated.

## Commands and exit codes

Run from the repository root with the worktree interpreter (Python 3.12.11); the builder uses the standard library only. `BUILDER` is `build_binding_table.py` in this directory.

| Command | Exit |
|---|---|
| `git fetch origin development` (tip `524805e7c0f8df4f66d515de73d9ec1445b6384f`) | 0 |
| `python BUILDER` | 0 |
| `python BUILDER --check` | 0 |
| `python BUILDER --check --input .tmp/session/s7-04/broken_no_blocker.json` (PDC-X blocker removed) | 2 |
| `python BUILDER --check --input .tmp/session/s7-04/broken_path.json` (cited record path does not exist) | 2 |
| `python BUILDER --check --input .tmp/session/s7-04/broken_not_m3.json` (earlier-round result marked as RESULT) | 2 |
| `python BUILDER --check --input .tmp/session/s7-04/broken_stale.json` (committed outputs differ from a rebuild) | 1 |

The `M3` and `G2` rows were read in `ARCH_FREEZE_SHA_LADDER.md` at that commit. M3 was pinned by the ARCH-FREEZE
delegate under OD-AF-51 and is not ratified by the Operator.

## Counts

- Surfaces: 17. With all results: 0. With blockers: 17.
- PT-Q nodes in range (PT-Q10 is VOID): 8. With a result bound to M3: 1 (PT-Q11, EBH-7 only). Blocked: 7.
- Surfaces with no PT-Q node: 4 (SKILL-X, COMPAT-X, IIAC, PDC-X).
- Surfaces with an EC change after M3 in their ECS-S5-30 path set: 8 (TENANT-X, CONFIG-X, CTRL-X, TRACE-X,
  STATE-X, COMPAT-X, EBH-5/6/7, ROADMAP-REPLAY-X).

## Findings for the orchestrator

- ECS-S5-31 maps surfaces to ARCH-FREEZE tasks, not to PT-Q nodes. The nodes are derived with the node-to-task
  table of the ARCH-FREEZE specification. Four surfaces have no task in the node range. The mapping was not changed.
- IIAC: PT-Q02 and the RB-2 activation are recorded at G2. PT-Q02 is outside the node range of this item, so it
  is named in the blocker and not counted as a result.
- Since M3, the EC branch changed the five expected product files and also six code files outside the product
  roots (`scripts/proof/` five, `proof_infrastructure/` one). `scripts/` is a held path of ARCH-FREEZE (I-6).
  `origin/development` at the recorded commit changed none of these roots since M3.

## Open

- Every blocker in `BINDING_TABLE.md`. The acceptance is met only in its blocker form.
- Independent verification of this table.
- EC evidence for the changed files (phase B or ECS-S7-02); not claimed to exist.
- Refresh when ARCH-FREEZE W7 closes: set `arch_records_revision`, update the node entries, rebuild, `--check`.
- The carried blockers and unscoped paths of ECS-S5-31 (read at `3b6cfd043`) were not recomputed here.
