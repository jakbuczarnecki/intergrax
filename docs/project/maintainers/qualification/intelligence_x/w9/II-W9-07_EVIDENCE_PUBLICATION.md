DRAFT - no result, no acceptance.

# II-W9-07: documentation and evidence publication

Specification: `docs/project/maintainers/delivery-specifications/INTERGRAX_INTELLIGENCE_DELIVERY_SPECIFICATION.md` (IIS-W9-07; 1.8b phase D). `Q/` = `docs/project/maintainers/qualification/intelligence_x/`.

## 1. Requirement and evidence

| Clause | Evidence that will prove it |
|---|---|
| Output: publication SHA, evidence manifest, links, digests, review provenance | Manifest file in the qualification tree and the published commit on `development` |
| Immutable evidence, source pins, final acceptance mapping, canonical navigation | Manifest; updated `Q/INTELLIGENCE_X_INDEX.md` and `Q/INTELLIGENCE_X_ACCEPTANCE_MATRIX.md` |
| II-OPR-07, II-AC-13 | The published pre-decision dossier |
| Positive: authorized published evidence matches the reviewed candidate and is retrievable independently | A reviewer fetches the SHA and recomputes digests |
| Negative: reject unapproved push, missing raw evidence, status promotion without authority | PR and review record; manifest completeness check; statuses unchanged unless a decision record names them |
| Acceptance: exact candidate identity; reviewer other than producer | Review record bound to the publication SHA |

## 2. Preconditions

II-W9-01..06 complete; authorized publisher and permitted route confirmed (own branch, PR, guarded delivery; elevated paths need an independent review record).

## 3. Publication order

1. Copy every run record, report and matrix out of `.tmp/` into `Q/w9/`: a temporary folder is not evidence. Sealed tasks, traces and raw sealed records stay with the custodian; publish their aggregates, manifest and latest custody entry hash.
2. Write the manifest: artifact path, SHA-256, candidate SHA, producer, reviewer, command, exit code.
3. Records in order II-W9-01, -02, -03, -04, -05, -06, with limitations and unmet rows.
4. Acceptance mapping II-AC-01..14 and navigation.
5. Pre-decision dossier (input of IIS-W9-11).
6. Commit, push, PR, independent review, delivery by the permitted path; record the publication SHA.
7. Afterwards, outside this record: IIS-W9-09, IIS-W9-10, IIS-W9-11, IIS-W9-12, II-W9-08, IIS-W9-13.

## 4. Commands

```
sha256sum <artifact>...
uv run pytest tests/unit/docs/test_ii_phase_b_portfolio.py
uv run python scripts/docs/check_docs_domain_pairs.py
uv run python -m scripts.governance.igx_gov prepush
```

## 5. Results

| Field | Value |
|---|---|
| Candidate SHA; publication SHA; PR | not measured |
| Manifest path and digest; artifact count | not measured |
| Digest verification by the reviewer | not measured |
| Unmet or unproven rows published | not measured |
| Reviewer; verdict | not measured |

## 6. Who judges

The program owner or authorized publisher publishes; a reviewer who produced none of the evidence checks retrieval and digests.

## 7. Stop rules and known limits

- Missing raw evidence, digest mismatch or tree drift between reviewed and published content: do not accept; reconcile the exact tree and require a delta audit if material.
- Publication promotes no status by itself.
- Custody and receipt chains detect edits, not a rewritten whole file; the entry hash held by the Operator is the control.

## 8. Gaps in tooling

`python -m benchmarks.intelligence_x evidence-manifest build --folder <dir> --candidate <sha> --producer <name> [--records <json>] [--command <text> --exit-code <n>]` and `evidence-manifest verify --folder <dir>` (exit 1 on missing, changed or unlisted files) cover the manifest. Producer, command and exit code are declared by the caller, not observed. No manifest has been built. No documentation check is specific to it; the portfolio test above reads only the phase B map.
