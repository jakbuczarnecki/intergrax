# II-W9-03 Multi-domain coverage tool

Phase A: the tool is IMPLEMENTED. No coverage has been evaluated; nothing here is VERIFIED or ACCEPTED.

`python -m benchmarks.intelligence_x coverage --evidence <json> --candidate <sha> [--run-dir <dir>] [--output <json>]`

- Code: `benchmarks/intelligence_x/coverage.py`. Subjects: 6 families and 17 failure classes (`vocabulary.py`) and the obligations that appendix A.5 assigns to IIS-W9-03 and IIS-W9-04 (26 + 30), read from the specification. A.5, the task sections, A.8 and A.11 must agree, otherwise the tool refuses.
- Evidence file: `{"entries": [{subject, case_id, candidate_sha, result, artifact_path, artifact_sha256, producer, reviewer, producing_task}]}`; artifact paths are relative to the file.
- Status per subject: `failed`, `invalid`, `missing`, `covered`, worst first. No aggregate score. Exit 0 only when all are covered, 1 otherwise, 2 for unusable input.
- Composite obligations need every producer named in `producing_task` (II-OPR-05.04: IIS-W4-01 and IIS-W5-01; II-OPR-03.11: IIS-W5-01, -02, -03, -06).
- A run (open populations only, same SHA) is re-verified; it never covers a subject by itself. A violation or false completion in it fails the family and failure class.

Limits: one passing case covers a subject, so whether the case set is sufficient stays with the independent reviewer. Producer and reviewer are names; their independence is not authenticated. A sealed run is not read.
