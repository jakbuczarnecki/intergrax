# AFS-W6-08 preregistration: HIST-85 independent re-judging sample

Item: AFS-W6-08 (legacy PT-C01 runs, A3-004). Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (AFS-W6-08).
Base: `development` @ `18f8c0f3993c1473d2ff387123200807d3988619`. Accepted ENT baseline: `38db01540ecb797108ae6d9a054f23205f96f675` (W5-11).
This is an executor record. It is not an independent verdict.

## Population and frame

- Population: the 85 FRZ rows of `historical_certification_campaign/HISTORICAL_FRZ_85_FINAL_DISPOSITION_MATRIX.json` (sha256 `7c1b1181ef9c1da468f61ee28e78c03cabd78bec3da3bdb93c5c096268966a4e`), worker field `primary_classification`.
- The earlier A3-T03 sample (`enterprise_quality_oversight/campaign_a/A3/hist85_sample.md`, 33 rows, 30 agree, 3 disagree) was an EQO-A reviewer pass at baseline `258bbf6a`. It is prior art, not the W6 verdict. Its three disputed rows (FRZ-BND-05, FRZ-PRD-07, FRZ-BND-01) stay open per `eqo_closure/c/A3-004/CLOSURE.md` and `ECS-S5-28/A3_004_DISPOSITION_RECORD.md` section 4.

## Sampling rule (fixed before the draw)

1. Stratum A: every row the worker classed `VALID_SCOPED_PASS_CANDIDATE` (19 rows). These are the rows a downstream reader might rely on.
2. Stratum B: FRZ-BND-01 (the A3-T03 disputed row that is not in A). FRZ-BND-05 and FRZ-PRD-07 are already in A.
3. Stratum C: 14 rows drawn without replacement from the remaining 65 rows (sorted by `frz_id`) with `random.Random(int(seed, 16))`.
4. Seed = `sha256("AFS-W6-08|HIST-85|" + matrix_sha256)` = `8a5bd8b3b00cc0de5a5dfa0e6d49f1e4653bd5c627d83bbe19402628dbb4c1f7`. The seed derives only from the pinned matrix bytes, so nobody can choose it.
5. Re-run: `python draw_hist85_sample.py <repo_root> <out>` must reproduce `HIST85_SAMPLE.jsonl` byte for byte (checked: identical).

Result: 34 rows (19 + 1 + 14), listed in `HIST85_SAMPLE.jsonl`.

## Verdict procedure for the independent auditor

- For each row, judge the worker classification from evidence at current `development` only: agree / disagree with the reviewer class, evidence level E0..E3, reasoning.
- Verdict: `PASS_SCOPED` when the auditor agrees with at least 90 percent of rows (31 of 34) and every disagreement is recorded with a defect row; otherwise `FAIL` with the rows. (Threshold chosen by the executor as a preregistered bar; the A3-T03 rate was 30/33 = 91 percent.)
- The auditor session must be distinct from the planner, implementer, executor and signer of this item and from every session that produced the HIST-85 worker dispositions (the HIST-01/02/03 workers; `AUDIT_INPUTS_STATUS.md` row W6-08). The W5-11 auditor and certifier sessions judged ENT-AUDIT-X scope, not these dispositions; they may serve only if they confirm in the record that they did not produce the HIST dispositions.
- No FRZ row is promoted by this sample.
