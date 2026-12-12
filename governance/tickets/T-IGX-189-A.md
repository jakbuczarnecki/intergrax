# T-IGX-189-A | golden dataset content admission (PDC-D5-R002)

Mandate: governance/mandates/M-002.yaml
Implementer session: local_6d3db48d-bfe6-4d1e-87e9-433b1059ae84

## Scope

Follow-up of T-IGX-051-F residual D5-R002 (PR #1008): find the admission point and content loader that must call
`GoldenDatasetAsset.verify_content`.

Result at `26dcea239`: no consumer of golden dataset content exists, so there is nothing to wire.

- No module reads `storage_ref`.
- The only non-test constructor of `GoldenDatasetAsset` is `scripts/release/phase_v_governance_report.py`. It
  publishes metadata only, with no digest, and names `datasets/golden/core_v1.jsonl`, which is not in the repository.
- `validate_evaluation_assets_bundle` has no non-test caller.
- The typed run path (`intergrax/eval/typed_run.py`) takes an in-memory `EvalDataset` and pins its computed digest;
  it does not use `GoldenDatasetAsset`.
- The RAG, context, prompt and scenario golden fixtures have their own loaders; no contract names them as
  `GoldenDatasetAsset` or pins a digest for them.
- The 051-F NOT_COMPOSED test (`NT-RW-GATES-NC-RAISE`) covers revision trust admission only.

Delivered: a static gate that fails when a production module reads `storage_ref`, or newly takes up the golden dataset
contracts, without calling `verify_content`. It is a reachability guard, not content admission, and does not follow
dynamic access such as `getattr`. An anchoring test fails when the contract names, the scan directories or the
metadata-only modules change, so a rename or move cannot make the gate pass vacuously.

## Finding state

D5-R002 stays OPEN. No PDC register row or FRZ status is changed by this record.

Decision needed from the D5 owner and independent acceptance (DEBT-04: fixed, N/A with evidence, or out of scope by OD):

1. Recommended: content admission is N/A while no consumer exists, with this gate as the standing condition.
2. Or name the repository golden fixtures as `GoldenDatasetAsset` records with pinned digests and make their loaders
   verify; someone must then own digest updates.
3. Or retire `GoldenDatasetAsset` in favour of `EvalDataset`.

EX-D5-03 is not implemented here; it stays with the Operator.

## Test contract

- `uv run pytest tests/unit/architecture/test_rw_gates_golden_dataset_content_admission.py` (red with a temporary
  unverified loader module under `intergrax/eval/`, green without it; the anchoring test red with `storage_ref` and
  `verify_content` temporarily renamed in the contract)

## Write set

- `tests/unit/architecture/test_rw_gates_golden_dataset_content_admission.py`
- `governance/tickets/T-IGX-189-A.md`

## Out of scope

A dataset loader or storage backend, changes to the Phase V report sample, EX-D5-03, merge.

## Lifecycle state

quality_gate

## Review

Independent review pending; the reviewer is not an implementer session of this ticket.

Review: PASS @ 7e44aaee7065263849e32b1e2f651b60f4b3396b
Reviewer session: local_3929cdf0-c485-48f5-b120-4db6cd822ddb
