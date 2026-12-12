# T-IGX-640-A | pin the two P03 long-path tests in the EVOL-X VL3 manifest

Implementer session: local_7d84470a-b29a-4733-a7b3-3028b5653c9e
Mandate: governance/mandates/M-005.yaml
Base: origin/development 52b16132f

## Scope

PR #1073 (T-IGX-150-A) added `test_p03_git_reader_enables_long_paths` and `test_p03_show_bytes_reads_blob_beyond_max_path` without pinning them in the VL3 execution manifest. CW-05, CW-07, the full closed-world report and the VL3 manifest integrity gate failed on `origin/development`.

This is required by PLAN_T-IGX-079-E A1.5 as a precondition of the II-W0-05 candidate under M-005.

Change: manifest regenerated with `uv run python -m scripts.qualification.evol_x_vl3_manifest --write` (292 node ids, new digest), keeping LF line endings. No gate, exclusion or test is changed.

Supersedes PR #1112, whose ticket number collided with another session.

## Write set

- `governance/tickets/T-IGX-640-A.md`
- `tests/qualification/evol_x/data/evol_vl3_execution_manifest.v1.json`

## Lifecycle state

quality_gate

## Review

Independent review pending.

Review: PASS @ ad04ae949594c5614fbcbe603d4b887434af1325
Reviewer session: local_566b522a-af54-4abd-868d-a76292b00a20
Reviewed PR: #1117 merged as b933b5605f1701be80d60f7462c02e38a03a0747
