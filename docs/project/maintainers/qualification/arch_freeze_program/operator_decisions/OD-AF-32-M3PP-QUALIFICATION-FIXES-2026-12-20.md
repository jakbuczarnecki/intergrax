# DECISION - OD-AF-32 (W7-07) fixes for the three M3'' qualification failures and the G2 re-pin

| Field | Value |
| --- | --- |
| **Record ID** | OD-AF-32-M3PP-QUALIFICATION-FIXES-2026-12-20 |
| **Stage** | ARCH-FREEZE AFS-W7-07 (qualification failures found at M3'' `6059d63488b0feb773a036c3c32e3c69a90781ec`) |
| **Basis** | Operator chat reply on 2026-12-20, verbatim (Polish): "Zatwierdzam OD-AF-32". It approved the proposal below: (A) re-key the three CMP wire-exclusion line keys; (B1) fix the h09 test wiring; (B2) h10 option (a); (G) re-pin G2 to the last held-path commit of this pull request (OD-AF-29 option A mechanism). Authority: Operator. Ratification of the G2 re-pin is the Operator's merge. |
| **Date** | 2026-12-20 |
| **Transcribed by** | AFS-W7-07 implementer, on the orchestrator's instruction |

## Status

DECIDED (Operator approved A, B1, B2 and G, 2026-12-20). The G2 re-pin is PENDING OPERATOR RATIFICATION (see below).

## A - CMP wire-exclusion line keys

Cause: the fix-pack #2219 added 9 lines in `package_gate_integration_profile` of `intergrax/applications/_shared/package_wiring.py`, so three internal wire calls moved down by 9 lines and the keys of `added_exclusion_ids` no longer matched.

Fix: in `tests/fixtures/compat_x/repin_pdc_x_p7_delta.json` only the three keys changed: `model_dump:416:2` to `model_dump:425:2`, `model_dump:463:3` to `model_dump:472:3`, `model_validate:455:1` to `model_validate:464:1`. The reason (`internal_wire_call_not_public_compat_surface`) is unchanged; `COMPAT_EXACT_DELTA.json` and the known-red register are untouched.

## B1 - h09 test wiring

Cause: `_project_qualified_bundle` in `test_prod_q_r1_h09_routability_recovery_regression.py` called `reproject_registry_with_strict_sanctioned_external_work` without the strict host environment and immutable policy bundle that the strict projection now needs.

Fix: it passes `environment=strict_host_environment()` and `immutable_policy_bundle=strict_host_policy_bundle()` from `strict_host_authority_test_support.py`. No production code changed for this item.

## B2 - h10 accept follow-on (option a)

Cause: the strict HTTP follow-on admission reused the CREATE `run_id`; `PostRunGovernanceBinding.follow_on_refusal` (EC-06/07) correctly refused an accept on an already recorded run (`run_already_recorded`).

Fix: an accept follow-on gets its own run id, deterministic and linked to the CREATE run: `follow_on_run_id(create_run_id, operation)` = `run_` + the first 32 hex digits of SHA-256 of `<create run id>:<operation>` (`strict_sanctioned_follow_on_http_execution_admission.py`). Task id, attempt id and execution id stay those of the CREATE execution. The orchestrator identity gate (`orchestrator.py`, `_require_canonical_execution_identity`) accepts for the ACCEPT_QUOTE operation exactly this derived run id as the active run, and the accept invocation and its correlation carry it. Cancel is unchanged (it is not refused by EC-06/07). The EC-06/07 refusal logic (`post_run_governance_binding.py`) is byte-unchanged and its tests pass; the h10 assertions are unchanged. A repeated accept derives the same run id and is still refused as already recorded.

## G2 re-pin

**G2''''' = `29b8ab4e326909d290aba898dd3ff098047680ef`**, the last held-path commit of the pull request of this item (previous G2'''' = `65347cf4264a10e001be6404d5bc083506d6df2b`). Reason: B2 changes held paths.

- The commit after G2''''' changes docs only: `held_path_freeze.v1.json` (`g2_sha` and one new history entry naming this record), the `G2` row of `ARCH_FREEZE_SHA_LADDER.md`, the republished final manifests, the register row and this record.
- The pull request MUST be merged with a merge commit (not squash), so that G2''''' stays an ancestor of development.
- The re-pin uses the mechanism ruled in OD-AF-29 option A (record [`OD-AF-29-W7-R21-HELD-PATH-FIXPACK-2026-12-19.md`](./OD-AF-29-W7-R21-HELD-PATH-FIXPACK-2026-12-19.md)).
- The re-pin is a reserved decision and is PENDING OPERATOR RATIFICATION by the Operator's merge with a merge commit.
- FCS'''' = M3''' is proposed at the merge commit after a green full CI (a later record, not in this pull request).

## Not decided here

FCS'''' and M3''' (later record), ENTRY, CLOSED; any PASS claim, qualification status or FRZ row status.
