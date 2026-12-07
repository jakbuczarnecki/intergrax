# T-IGX-290-A | pin the two P03 long-path tests in the EVOL-X VL3 manifest

Implementer session: local_7d84470a-b29a-4733-a7b3-3028b5653c9e
Mandate: governance/mandates/M-005.yaml
Base: origin/development eb1aa5354

## Scope

PR #1073 (T-IGX-150-A) added `test_p03_git_reader_enables_long_paths` and `test_p03_show_bytes_reads_blob_beyond_max_path` without pinning them in the VL3 execution manifest. CW-05, CW-07, the full closed-world report and the VL3 manifest integrity gate failed on `origin/development`.

Change: manifest regenerated with `uv run python -m scripts.qualification.evol_x_vl3_manifest --write` (292 node ids, new digest), keeping LF line endings. No gate, exclusion or test is changed.

## Write set

- `governance/tickets/T-IGX-290-A.md`
- `tests/qualification/evol_x/data/evol_vl3_execution_manifest.v1.json`

## Lifecycle state

quality_gate

## Review

Independent review pending.
