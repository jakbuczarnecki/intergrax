# DECISION - OD-AF-37 (AFS-W7-05) final fix package before the M3'''' code freeze, G2 re-pin and proposed FCS/M3'''' ladder

| Field | Value |
| --- | --- |
| **Record ID** | OD-AF-37-W7-FINAL-PACKAGE-G2-FCS-M3-REPIN-2026-12-20 |
| **Stage** | ARCH-FREEZE AFS-W7-05 (last code change before the executable code is frozen) |
| **Basis** | Decision source: Operator chat order on 2026-12-20, verbatim (Polish): "Zidentyfikuj i usuń niespójność pinów igx-autonomy ... przygotuj jeden ostateczny pakiet niezbędnych napraw. Zweryfikuj pełny checkpoint §1.8, warunek N2 dotyczący G2 i R oraz zgodność wszystkich SHA certyfikacyjnych. Następnie zamroź kod wykonawczy". Precedents: [`OD-AF-36-PLG07-R22-REGISTRY-CLOSURE-2026-12-20.md`](./OD-AF-36-PLG07-R22-REGISTRY-CLOSURE-2026-12-20.md) and [`OD-AF-36-ADDENDUM-G2-SQUASH-CORRECTION-2026-12-20.md`](./OD-AF-36-ADDENDUM-G2-SQUASH-CORRECTION-2026-12-20.md). |
| **Date** | 2026-12-20 |
| **Transcribed by** | AFS-W7-05 implementer, on the orchestrator's instruction |

## Status

RATIFIED (G2 re-pin and FCS/M3''''): Operator chat decision 2026-12-20T16:47:15Z, verbatim: "Zatwierdzam aktywację RB-2 przy G3 eb81d8fd i ratyfikuję OD-AF-37". Publication of this record is not evidence.

## Scope: the five fixes of this package

- Layout slugs: `neptune`, `orientdb` and `arangodb` are named in the provider layout as `graph_store` (regression of #2244: the full preset no longer bootstrapped); a test bootstraps the full preset under the enforced registration policy.
- trace_x anchors: the two `runtime_config_bridge.py` composition sites are anchored on their calls instead of bare line numbers.
- Replay-X dispositions: one module (`_afs_w7_prod_delta.py`) rows every product path changed since the re-pin base without a scoped disposition, each with its PR or commit and reason.
- PDC impact map: eleven PDC-touched modules map to existing checks; the shipped SSOT is regenerated.
- r7 test: the scenario authority refusal is asserted under STRICT + PRODUCT (where the product still refuses, per #1698) and the LAB contract of #1698 is pinned in a second test.

## G2 re-pin

**G2 = `eb81d8fd5a9b476288756109799cf27eb298e986`** now, the last non-docs commit of this branch (previous G2 = `e8356313cd0abf0f3a9612a7b4e8de94e3ac814b`). The PR lands with a merge commit (`History: preserve`, `agent_merge.py` C7), so G2 stays an ancestor of development and no squash-correction PR follows. The final manifests and `FINAL_INDEX.json` are regenerated at G2.

Proposed ladder: G2 = `eb81d8fd`; R = the RB-2 phase-2 docs commit re-binding IIAC to G2, which follows on this branch and is prepared separately (until then the R row is unchanged and marked re-bind pending); FCS = M3'''' = the merge commit of this PR, recorded after it lands. Publication is not evidence.

## Conditions

- FCS / M3'''' status: RATIFIED (Operator chat decision 2026-12-20T16:47:15Z, see Status); met only as stated below.
- M3'''' is met only after the section 1.8 checkpoint at S (governance-fast push run and ci full at S) and the M3 qualification runs are green with known-red = ENV/OUT only.
- Acceptance criteria are unchanged.

## Not decided here

ENTRY, CLOSED, any PASS claim and any qualification status.

## Addendum (2026-12-20T18:11:35Z)

Operator chat decision 2026-12-20T18:11:35Z, verbatim: "Zatwierdzam addendum". It approves: **FCS = M3'''' = `62568be1ca2cd33e0d5365ce842372a41a72ce04`**; G2 (`eb81d8fd5a9b476288756109799cf27eb298e986`) and R are unchanged by this addendum.

Reason: the ratified FCS candidate `2299d6c04af5ac19f0ed16a87492919cb277f0d9` (merge commit of #2247) failed the section 1.8 checkpoint: governance-fast push run 50655185995 had 1 failure (`tests/unit/governance/test_claude_surface_unchanged.py`, stale pins after #2228/#2230/#2233). #2248 (squash `62568be1`) re-pinned them; it changes only that test file and no held path.

R = `82481db0ce991b045aaed8b5b558d22951e6cef6` (RB-2 phase-2 activation at G3; phase 1 `e9115ff0d91d6b644a91cf9efc7469335e98922e`; activation line "Approved IIAC policy activation IIAC-2026-11-05.1: operator @ 2026-12-20T16:47:15Z"; OD file `IIAC_OD_ACTIVATION_ARCH_FREEZE_RB2_G3_2026-12-20.md`); `git diff --name-only G2 R` is docs only. AUDIT_EXECUTION_SHA = `eb81d8fd`; CERTIFICATION_PUBLICATION_SHA = `111050dc7504588a3195f68b115839799eb326e0`.

Checkpoint section 1.8 evidence at `62568be1`:

- governance-fast push run 50657969259: Regression gate success, artifact `governance-fast-62568be1ca2cd33e0d5365ce842372a41a72ce04-50657969259-1`.
- ci full run 50658054834 success.
- pt_b01 50658058501, pt_b02 50658062121, pt_v03 50658065644, ENT-AUDIT FULL 50658069016 and FREEZE 50658072582 success.
- held-path-freeze 50657969205, arch-freeze-manifest-drift 50657969218, boundary-gates 50657969292 success.

Ratification is not evidence; the checkpoint runs cited above are. Not decided: ENTRY, CLOSED, any PASS claim and any qualification status.
