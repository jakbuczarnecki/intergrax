# DECISION - OD-AF-30 (W7-05) re-baseline of the controlled-alignment source freeze and the NPSC-5F Evidence Plane pin (option A)

| Field | Value |
| --- | --- |
| **Record ID** | OD-AF-30-FIXPACK-REGRESSION-BASELINES-2026-12-19 |
| **Stage** | ARCH-FREEZE AFS-W7-05 (regressions found by CI full run 50505092092 on development `8cf56718`, after the held-path fix-pack #2219) |
| **Basis** | Operator chat reply on 2026-12-19, verbatim (Polish): "Zatwierdzam OD-AF-30, przepnij oba baseline'y". It approved the coordinator's escalation of two gate failures that only a baseline change clears. Authority: Operator. Ratification of this record is the Operator's merge. |
| **Date** | 2026-12-19 |
| **Transcribed by** | AFS-W7-05 implementer, on the orchestrator's instruction |

## Status

DECIDED (Operator approved option A, 2026-12-19).

## Finding

Two protected baselines fail after the fix-pack, because ruled items changed protected files on purpose:

1. `test_controlled_alignment_matrix.py::test_source_freeze_gate` ("semantic source blob drift"). Only `intergrax/runtime/nexus/orchestration/graph_runner.py` (group O1) drifted. The Q2-D2 item typed `decision_exposure_session` as `NexusDecisionExposureRunSession` and removed the `type(...) is` branches; `test_wf_exposure_payload_typed_seam.py` now requires that typed seam in the file.
2. `test_npsc5f_final_protected_drift.py` (2 tests) and `test_npsc5f_final_evidence_plane_qualification.py` (3 tests): "Evidence Plane BREAKING drift since baseline: intergrax/contracts/runtime_event.py". The change to `runtime_event.py` (modern annotations, `dict[str, str]` in `with_parent`) follows the ruled CTR-03 and the lowered pin in `test_rw_ctr03_pseudo_contract_dicts.py`. Reverting it is not possible: the pre-commit ruff gate rejects the old `Optional`/`Dict` syntax in any touched file, and the CTR-03 pin for that file is lowered.

## Ruling: option A

- Re-capture the O1 group of `testing_support/decision_e2e/controlled_alignment/data/source_freeze_baseline.json` with the official `write_source_freeze_baseline` tool, for the Q2-D2 typed seam. Only the `graph_runner.py` hash, the semantic fingerprint and `repository_head_sha` change; every other group is byte-identical.
- Re-pin `NPSC5F_FINAL_EVIDENCE_PLANE_BASELINE_SHA` from `9a33246a30e57f78ebb383b4baf5a08fea2f1cff` to `a49ce3dd0f419f0f545218d03d377746681c0e25` (the fix-pack squash commit on development, which contains the current `runtime_event.py`), in `testing_support/npsc5f_final_evidence_plane_drift.py` and the literal asserts of the two NPSC-5F test files. No protected-path list and no assertion logic changes.

Both gates still detect any later drift: the source freeze fails on any further change of a frozen blob, and the Evidence Plane gate classifies any later change of a protected path after `a49ce3dd` as BREAKING.

Rejected: B (a ruff exemption for `runtime_event.py` and a looser CTR-03 pin), because it weakens two gates. Rejected: C (revert the Q2-D2 and CTR-03 changes), because it reverts a ruled R item and reopens W7-11.

## G2 re-pin

**G2'''' = `65347cf4264a10e001be6404d5bc083506d6df2b`**, the last held-path commit of pull request #2222 (previous G2''' = `a49ce3dd0f419f0f545218d03d377746681c0e25`). Reason: the baseline re-pins and the typed fixes of this record change held paths, as the fix-pack did.

- The commit after G2'''' changes docs only: `held_path_freeze.v1.json` (`g2_sha` and one new history entry naming this record), the `G2` row of `ARCH_FREEZE_SHA_LADDER.md`, the republished final manifests and this section.
- Pull request #2222 MUST be merged with a merge commit (not squash), so that G2'''' stays an ancestor of development.
- FCS''' is proposed after a green full CI at the merge commit.
- The re-pin uses the mechanism ruled in OD-AF-29 option A: the fix-pack integration pull request, with G2 = its last held-path commit (record [`OD-AF-29-W7-R21-HELD-PATH-FIXPACK-2026-12-19.md`](./OD-AF-29-W7-R21-HELD-PATH-FIXPACK-2026-12-19.md); addenda [`OD-AF-29-ADDENDUM-G2-TRIPLE-PRIME-2026-12-19.md`](./OD-AF-29-ADDENDUM-G2-TRIPLE-PRIME-2026-12-19.md) and [`OD-AF-29-ADDENDUM-2-G2-SQUASH-CORRECTION-2026-12-19.md`](./OD-AF-29-ADDENDUM-2-G2-SQUASH-CORRECTION-2026-12-19.md)).
- The G2'''' re-pin is a reserved decision and is PENDING OPERATOR RATIFICATION. It is ratified by the Operator's merge of #2222 with a merge commit. The Operator's words quoted above cover the two baseline re-pins only, not the G2 re-pin.

## Not decided here

FCS''' (proposed after a green full CI at the merge commit), the M3'' pin, ENTRY and CLOSED; any PASS claim, qualification status or FRZ row status.
