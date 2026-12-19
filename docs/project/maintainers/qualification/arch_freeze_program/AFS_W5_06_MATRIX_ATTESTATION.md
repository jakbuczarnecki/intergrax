# AFS-W5-06 (PT-D11) F10 matrix re-render and attestation

> Implementer record. Not a self-certification and not a qualification decision. No status cell, PASS or decision row was changed by hand.

- Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (AFS-W5-06; evidence V-RUN).
- Input SHA (git HEAD the generator read): `a7713be4ae74971786f3d23b32bcdc790e57650b` (tip of `afs-w5-05/aud-doc-fix`, AFS-W5-05 fixes).
- Generator: `uv run python scripts/qualification/render_ebh7_f10_normative_matrix.py` (rewrites the matrix and the ECAP section 14 computed block; `--check` compares only).
- Generated file: `docs/project/maintainers/qualification/EBH_7_B6_F10_ECAP_NORMATIVE_MATRIX.md`.
- Second file the generator rewrites: `docs/project/maintainers/qualification/EBH_7_ECAP_CURRENT_HEAD_AUDIT_REPORT.md` (computed block only).

## Reproducibility (V-RUN)

Both renders ran back to back in the same worktree, the second on the output of the first. Copies kept under `.tmp/pt/w506/` (not committed).

| Artifact | Before | Render 1 sha256 | Render 2 sha256 | Byte-equal |
|---|---|---|---|---|
| F10 matrix | `98371e7dab72f4437cf3793b22b9f7112ba16d1b98ecec68df14f498fef429aa` | `c0cbcf38c242688738fa69159bf34a113def5c2cbebe925b597aade9017a6d33` | `c0cbcf38c242688738fa69159bf34a113def5c2cbebe925b597aade9017a6d33` | yes |
| ECAP report | `9940d70df538fc687140f36b8a89da840394151eeead5152205688e1365a59af` | `cf6d17022da8d85eb4804275234bddf247f16fa31b4c3707cc5f86938a8a5e70` | `cf6d17022da8d85eb4804275234bddf247f16fa31b4c3707cc5f86938a8a5e70` | yes |

Result: the rendering is reproducible byte-for-byte. The committed matrix before the re-render was stale (`--check` printed `STALE`).

## Finding: the re-render flips the computed disposition to BLOCKED (pre-existing condition)

The regenerated matrix reads `EBH-7 - B6-F10 BLOCKED / EXACT MISSING OBLIGATIONS` (before: `NORMATIVELY QUALIFIED / READY FOR INDEPENDENT B6 ACCEPTANCE`). Gates C1 to C5 are BLOCKED (C1 n=32 failed=30; C2 n=43 failed=43; C3 n=105 failed=99; C4 n=11 failed=11; C5 n=3 failed=3). The matrix has 187 FAIL rows. The reason on every FAIL row is the known one: `executed tree differs from TEST_EXECUTION_SHA: governance/tickets/AF-FCS-W4-04.md`. That ticket changed after the FCS checkpoint; `governance/tickets/**` was not edited and the check was not worked around.

Consequences, for the Operator and the orchestrator:

- The generator is deterministic, but its result depends on the tree-versus-TEST_EXECUTION_SHA check. While that ticket differs, any honest re-render reads BLOCKED. The earlier "QUALIFIED" text in the committed file was produced when the tree matched.
- The BLOCKED text is a render artifact of the tree drift, not a new finding about code. No gate status was changed by hand.
- Committing this render makes `test_b6_f10_matrix_markdown_matches_generated` agree with the generator. It does not make the qualification claim in the file true or false; whether the matrix may be cited as QUALIFIED at M3 is a later decision (re-run after the tree matches, or an Operator ruling on the ticket drift). Not decided here.

## Dispositions of the handed-over items

### Stale line citations L66 / L223 (verdict, Fix disposition, row "(c)")

The citations are in `ARCH_FREEZE_FRZ_ACCEPTANCE_MATRIX.md` Appendix B (a hand-maintained file, not the F10 matrix). Fixed: ten lines in the Appendix B block (heading "Dimension A / Dimension B split") now cite the checklist by anchor ("the checklist paragraph on the live-scoped (Path B) rows", "checklist row text 'remains OPEN (PROD-Q)'") instead of L66 and L223. The stale substance is also corrected: the "not made here" and "needs a DOC_PATCH" statements now say the checklist amendment was applied by AFS-W5-04 (edits C-01 to C-11). The 14-row A/B chain split is stated as not part of that pass. Other uses of "L66" elsewhere in the file (for example the protected-set sentence in the section before Appendix A and the Appendix A rows) were not in the handed-over scope and are unchanged.

### Items "deferred to the AFS-W5-06 re-check"

The re-check is a read of existing independent verdicts (`enterprise_campaign/ECS-S3-09/W4_INDEPENDENT_VERDICTS_S3_09.md`, `V_AUD_REMEDIATION_REVERIFICATION.md`, `ECS-S5-25/DISPOSITION_RECORD.md`) against the current text. No row was re-measured by hand and no status changed.

| Id | Source record | Disposition |
|---|---|---|
| A2-011 | W5_03 | settled by reference: CONFIRMED in ECS-S3-09 (DOCS TREE PIN labels; roadmap docs-only pin rule at "Docs-only commit pins (EQOA-A2-011)"); the per-row measure is not repeated |
| A2-039 | W5_03 | settled by reference: CONFIRMED / PASS in ECS-S3-09; the "INDEPENDENTLY AUDITED (INTERNAL AGENT CERTIFICATION)" label comparison with the IIAC cell qualifiers is not repeated; stays R-13 confirmation only |
| A3-006 | W5_04 | settled by reference: CONFIRMED (SHAs in the checklist traceability annex; observation 1: rows still read plain `PASS`) |
| A3-029 | W5_04 | settled by reference: CONFIRMED, same basis as A3-006 |
| A3-010 | W5_04 | settled by reference: CONFIRMED; per-row classification decided (OD-REM-06); rows stay open, exact blocker ECS-S7-07 |
| A3-020 | W5_04 | settled by reference: CONFIRMED (EXE-03/04 and GOV-08 cite GX2 ids, EBH-4, log entries) |
| A3-024 | W5_04 | settled by reference: CONFIRMED (evidence cells of open rows still `-`; per-row work items exist in `RW_PLAN.md`; REG-10 mirrored) |
| A1-008 | W5_04 | carried, not settled: CONFIRMED_EVIDENCE_GAP / EXACT_BLOCKER (ECS-S7-07); eight roadmap-linked stage ids name no FRZ row; the matrix owner has to apply or reject the DW2_A1-008 proposal. An owner judgement, not made here |
| A6-004 | W5_04 | carried, not settled: PARTIAL in ECS-S5-25 (new ENT checks for unmapped FRZ families, work item PT-WD); a code item, outside a documentation re-check |

Not decided here (Operator items, unchanged): F-06, R-01, R-04, R-07, R-12.

## Tests

`tests/qualification/ebh_7/test_ebh_7_b6_f10_f11_corrective_gates.py`, run once with `--basetemp .tmp/pt/w506/bt`: 4 passed, 1 failed. `test_b6_f10_matrix_markdown_matches_generated` passes (matrix equals the generator output). The failing test is `test_b6_f10_normative_certification_computed`: it fails with the pre-existing `executed tree differs from TEST_EXECUTION_SHA: governance/tickets/AF-FCS-W4-04.md`, unreachable from this diff and not repaired.
