DRAFT - no result, no acceptance.

# II-W9-03: multi-domain qualification

Specification: `docs/project/maintainers/delivery-specifications/INTERGRAX_INTELLIGENCE_DELIVERY_SPECIFICATION.md` (IIS-W9-03; 1.8b phase D). `Q/` = `docs/project/maintainers/qualification/intelligence_x/`.

## 1. Requirement and evidence

| Clause | Evidence that will prove it |
|---|---|
| Output: coverage matrix with case IDs, exact candidate, results, unresolved findings | `coverage --output` JSON with the evidence file and its artifacts; finding list |
| Six reference families (REF-II-01..06), 17 failure classes | One subject row each |
| 26 atomic obligations of IIS-W9-03 (specification A.5) | One subject row each; II-OPR-05.04 with both IIS-W4-01 and IIS-W5-01 as `producing_task` |
| II-AC-02, 07, 08, 09, 10, 12 | Rows of the obligations and families behind each criterion |
| Positive: all mandatory families and failure cases have reproducible accepted evidence | Every subject `covered`; each entry has case id, artifact path and SHA-256, producer, reviewer |
| Negative: reject an aggregate score hiding a critical failure, a missing case, unexecuted proof as PASS | The tool gives no aggregate score; `missing`, `invalid`, `failed` stay per subject |
| Acceptance: exact candidate identity; reviewer other than producer | `--candidate <sha>`; entries with another SHA are not accepted; independent check of reviewer independence |

## 2. Preconditions

- II-W9-01 accepted; IIS-W8-01..09 evidence exists at the candidate SHA, or a non-producer confirms equivalence and names that SHA (1.8a rule 2).
- Evidence file assembled from phase B and W9 runs, artifacts beside it.

## 3. Commands

```
uv run python -m benchmarks.intelligence_x coverage --evidence <evidence.json> --candidate <sha> --run-dir <open run dir> --output <matrix.json>
```

Exit 0 all covered, 1 otherwise, 2 unusable input. `--run-dir` takes an open-population run only.

## 4. Results

| Field | Value |
|---|---|
| Candidate SHA | not measured |
| Families covered out of 6 | not measured |
| Failure classes covered out of 17 | not measured |
| Obligations covered out of 26 | not measured |
| Subjects missing, invalid or failed | not measured |
| Unresolved findings | not measured |
| Reviewer; verdict | not measured |

## 5. Who judges

Domain owners and the certifier, none of them the producer of the row they judge.

## 6. Stop rules

- Any subject not `covered`: hold the gate and replay the missing obligation; no partial PASS.
- A violation or false completion in the attached run fails its family and failure class.
- A changed artifact digest or another candidate SHA makes the entry invalid.

## 7. Known limits

- One passing case covers a subject; whether the case set is sufficient is the reviewer's judgement.
- Producer and reviewer are names; independence is not authenticated.
- A sealed run is not read (`Q/w9/II-W9-03_MULTI_DOMAIN_TOOL.md`), so held-out family results enter only as released artifacts named in evidence entries.
- Several subjects rest on mechanisms not bound on any host (see II-W9-05 section 4).

## 8. Gaps in tooling

`python -m benchmarks.intelligence_x coverage-evidence --candidate <sha> --output <evidence.json> [--run-dir <open run>]... [--junit <xml>]... [--producer <name>]` writes entries for what the inputs show: families and failure classes from runs, and the subjects a JUnit test case declares with `record_property` (`ii_subject`, `ii_case_id`, `ii_producing_task`, `ii_candidate_sha`). Inputs lie in the folder of the evidence file. The reviewer is never written. No test declares these properties yet, so obligations stay without automatic evidence.
