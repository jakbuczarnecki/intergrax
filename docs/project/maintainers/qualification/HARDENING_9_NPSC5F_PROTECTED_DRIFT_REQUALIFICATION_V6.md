# HARDENING-9 - NPSC-5F Protected Drift Requalification V6

**Task:** `AFS-W2-08-P61` (delivery specification `ARCH_FREEZE_DELIVERY_SPECIFICATION.md`, task AFS-W2-08)
**Trigger:** CI runs 49111376021 and 49111687132 @ `564af5d48` (PR 1830, `AFS-W2-08-P57`): the Final sentinel (`test_npsc5f_final_protected_drift`, and through it `test_npsc5f_final_predecessor_drift_sentinels_empty`) reports two BREAKING paths.
**Baseline:** NOT moved. `NPSC5F_FINAL_EVIDENCE_PLANE_BASELINE_SHA` stays `9a33246a30e57f78ebb383b4baf5a08fea2f1cff` (V5).
**Review status:** this record is an author analysis. It is not an approval, an acceptance or an independent review, and none is claimed. R1, R2 and R3 sentinels report no drift for these paths (checked with their collectors).

## Drift

`collect_breaking_evidence_plane_production_drift` from the V5 baseline to `origin/development` lists exactly:

| Path | Change |
| --- | --- |
| `intergrax/runtime/observability/reconstruction/bundleless_policy_decisions.py` | new (53 lines) |
| `intergrax/runtime/observability/reconstruction/policy_provenance_projection.py` | modified (35 lines) |

Both come from one commit, `564af5d48` (PR 1830). The same commit also touches `intergrax/contracts/execution_reconstruction_policy_provenance.py` (one defaulted field), which is not a protected path.

## Per-file semantic analysis

Guarantees checked: tenant scope, run scope, no invented evidence, fail-closed integrity, lineage and identity coherence.

**`bundleless_policy_decisions.py` (new).** A closed, hard-coded registry of (evaluation point, rule id) pairs whose writers leave the policy bundle triple empty on purpose (access-list plan, declarative tool rules, post-run evaluation, engine default rules). Pure function `is_known_bundleless_decision`, no I/O, no tenant or run data, no state. Any pair not listed returns False. Result: compatible.

**`policy_provenance_projection.py`.** Before: all three bundle fields (id, version, digest) were required non-empty. After: `_require_bundle_provenance` returns True for a complete triple; returns False (marked `policy_bundle_attested=False`) only when the whole triple is empty AND the (point, rule) pair is in the closed registry; in every other case (unknown pair with empty bundle, any partial triple) it raises the same `ExecutionReconstructionIntegrityError` through `_require_non_empty` with the same field name. Unchanged in the diff: the tenant check (`event.tenant_id != tenant_id` raises), the task and run scope check, the evidence id, evaluation point, rule id, decision and action checks. The other hunks are line-wrapping only. Nothing is fabricated: bundle fields stay empty and the projection says so explicitly. Result: compatible, with one recorded narrowing of a strictness: a bundle-less record of a listed pair is no longer an integrity error. This is the intended behaviour of the change, it is explicit in the DTO, and the set is closed.

No real semantic break was found. Tenant, run scope and fail-closed behaviour of the projection are preserved.

## Executed tests (tested tree: `af-w2-08-p61-evidence-tenant-trace`, base `835dadafe`)

- `tests/unit/runtime/observability/reconstruction/test_decision_provenance_bundleless.py` (the behaviour tests of PR 1830, covering known pairs, a bundle-stamped decision, unknown pairs, a listed point with an unlisted rule, partial triples; the tenant check is unchanged in the diff and is not a subject of these tests).
- `tests/unit/testing_support/test_npsc5f_final_protected_drift.py` (including the new V6 classifier test).
- `tests/unit/runtime/architecture/test_npsc5f_final_evidence_plane_qualification.py::test_npsc5f_final_predecessor_drift_sentinels_empty`.

Result: 21 passed.

## Mechanism

The two files are added to `_QUALIFIED_COMPATIBLE_PREFIXES` in `testing_support/npsc5f_final_evidence_plane_drift.py` as exact paths (the existing mechanism for qualified compatible evolution). The baseline SHA is not moved and no directory is excluded: any other file under `intergrax/runtime/observability/reconstruction/` stays BREAKING (asserted by `test_final_drift_v6_exact_reconstruction_files_qualified_compatible`). No protected path list is shrunk.

Limit, stated openly: a path-level exemption does not detect a later edit of these two files. A later change to them needs its own analysis; the next baseline advance should fold both files into the new baseline and drop the two exact entries.
