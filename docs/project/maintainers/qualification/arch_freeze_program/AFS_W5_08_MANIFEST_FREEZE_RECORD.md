# AFS-W5-08 final architecture manifests: freeze record

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (AFS-W5-08; N8).

## Basis

- G2 = `bcb445293091656b47c22d6589b23398c0c23666` (tree `bd817062afc0ebf386374893b38ecc1d179f96b0`), the G2 row of `ARCH_FREEZE_SHA_LADDER.md`.
- Superseded 2026-12-21: this G2 was re-pinned several times afterwards. At M3 the G2 row and `manifests/FINAL_INDEX.json` (`g2_commit`) hold `a07699795568a1778e1e7a49528eaccc4d3ee721` (see the section "Update at M3" below). The digests in this record belong to the earlier G2 and are history.
- Product paths at the base of this change (FCS candidate `65f08e048`) are identical to G2 (held paths equal G2). No product, `scripts/` or `.github/` file changed.
- The previous manifests in `manifests/` were the `*.draft.json` files generated from `332c5217c`; they were not G2 output, so the finals were generated.

## Generation

Generator and drift gate: `scripts/maintenance/check_arch_freeze_manifest_drift.py` (stdlib only, reads the committed HEAD tree). The generator ran on a detached checkout of G2:

```text
python scripts/maintenance/check_arch_freeze_manifest_drift.py generate --root <checkout of G2> --out manifests/
```

Cross-check: generation from the current HEAD tree gives content identical to the G2 generation for all four manifests (only the `provenance` block differs, which the gate ignores).

Generator SHA-256 (LF-normalized): `003818fc4a5348fe9f35e4d6c65363b5f3a199c6e622cccbc9f5e1cd2812aa61`.

## Frozen files and digests (SHA-256, CRLF normalized to LF; pinned in `FINAL_INDEX.json`)

| File | FRZ row | SHA-256 |
| --- | --- | --- |
| `layer_manifest.json` | FRZ-FRZ-06 | `fa08045adb12650c8655e7f11de00f677c39db5d53ada69b181cf3223a239582` |
| `contract_manifest.json` | FRZ-FRZ-05 | `968461f2af8937172d4a1c83b0acdf2d6211b948f94e4b330c5e67e5a97afe63` |
| `ownership_manifest.json` | FRZ-FRZ-07 | `082e92d506bb99b1dc2a5cbf90157c6cf861b729fb97b290089299a3bb8b16ee` |
| `composition_manifest.json` | FRZ-FRZ-08 | `fa455ea1763f20d8d53f86b6be6dda44523df751352d7d7a2c04256d88cdf5bd` |

`FINAL_SUMMARY.md` holds the generated counts. Layer: 91 units, 6 forbidden edges (all R4, all inside the gate scan roots). The draft files stay as history.

## N8 inputs

N8 = manifests frozen and drift-gated. Inputs: the four finals, `FINAL_INDEX.json` (g2_commit = G2, per-file digests), the G2 row of the ladder, the workflow `.github/workflows/arch-freeze-manifest-drift.yml` (`check --root .`), and `tests/unit/maintenance/test_check_arch_freeze_manifest_drift.py`.

## Gate result

`check --root .`: `OK: the final manifests of G2 bcb445293091656b47c22d6589b23398c0c23666 match the HEAD tree`. Test results are in the delivery report of the commit. This record does not set any FRZ row or independent-audit status.

## Update at M3 (2026-12-21)

Pin: `026479a835588a281517cf302e390e6770b725bc` (Operator chat 2026-12-21T18:07:33Z, verbatim: "Ratyfikuję FCS = M3"; it does not cover ENTRY or CLOSED). This section states facts and sets no FRZ row or independent-audit status.

- Final manifests at M3: `manifests/FINAL_INDEX.json` pins `g2_commit` = `a07699795568a1778e1e7a49528eaccc4d3ee721`; generator SHA-256 in `manifests/FINAL_SUMMARY.md` is unchanged (`003818fc...aa61`). Digests of the four files are those of `FINAL_INDEX.json` (they differ from the table above, which belongs to the earlier G2).
- Drift gate at M3: `uv run python scripts/maintenance/check_arch_freeze_manifest_drift.py check --root .` printed `OK: the final manifests of G2 a07699795568a1778e1e7a49528eaccc4d3ee721 match the HEAD tree`. The push run of `arch-freeze-manifest-drift` at M3 is 50853932566 (success).

### Composition questions named in the FRZ-FRZ-08 delta

The delta of `ARCH_FREEZE_FRZ_ACCEPTANCE_MATRIX.md` (row FRZ-FRZ-08) lists two open composition-root questions. Answers as read from the tree at M3:

1. Relaxed Tier-2 `RuntimeContext` construction (finding `EQOA-A4-015`, `FINDINGS.jsonl:139`). No Tier-2 module under `agents/` or `intergrax/agents/` calls `RuntimeContext(...)` or `RuntimeContext.build(...)` at M3 (search of both roots, tests excluded, returned nothing). The gate `tests/unit/architecture/test_rw_bnd05_runtime_context_construction.py` (markers `unit` and `gate`, so ci full selects it; module docstring names this question) asserts no hard-coded `production_mode` (`test_tier2_build_context_takes_posture_from_host_not_a_literal`) and no construction, and carries seeded detector controls. It ran in ci full run 50854742120 (success); the per-node JUnit of that run is not archived locally, so the run id is the reference. The four sites of its census constant are diagnostic history, not an assertion.
2. HITL store not injected (finding `EQOA-A4-037`, `FINDINGS.jsonl:161`). The silent no-op is closed by a refusal, not by injecting a store: `intergrax/runtime/nexus/nexus_loop.py:374-385` makes `NexusLoop(production_mode=True)` raise `HumanDecisionPersistenceNotConfiguredError` when no store is given and `disable_human_decision_persistence` is not set, and when the store is in-memory. `persist_human_decision` is unchanged and returns without writing for `None` (`intergrax/runtime/nexus/orchestration/human_response.py:91-92`), which is the lab path and the explicit acknowledgement path (decision `OD-037-GUARD=A`, locked by `tests/unit/runtime/nexus/test_od_037_guard_human_decision_persistence.py`, 4 tests; passed in the local M3 run `g_runtime`, 41 passed, see `AFS_W7_05_M3_RUN_INDEX.md`). The materialization passes `spec.human_decision_store` and the acknowledgement through (`intergrax/runtime/execution/environment_orchestration_materialization.py:110-111`), and `build_harness_host_runtime` refuses the acknowledgement together with an enabled HITL tool bundle (`intergrax/applications/_shared/harness_host_runtime.py:452-463`). Not shown by this record: that a shipped strict-production host injects a durable store. The two call sites that set the acknowledgement are `intergrax/applications/harness/app.py:179` and `intergrax/applications/_shared/scenario_runtime_baseline.py:593`.

   Correction (2026-12-25): the last sentence of the paragraph above was incomplete. At `14db7353cbb8aa74cf25cd76210d3f368e660809` the acknowledgement was set at nine places. Two are the call sites named above, `intergrax/applications/harness/app.py:179` and `intergrax/applications/_shared/scenario_runtime_baseline.py:593`; this change does not alter them and they keep the acknowledgement. Six are shipped application host factories, and each now hands the runtime a SQLite human decision store instead of the acknowledgement: `applications/governed_contractor_application/host/factory.py` (beside its task checkpoint database), `applications/local_workspace_application/host/host_runtime_composition.py` (in the host's SQLite data directory), `applications/research_application/host/factory.py`, `applications/legal_application/host/factory.py` and `applications/dispute_sim_application/host/factory.py` (default SQLite path resolution), and `applications/lab_application/host/factory.py` (the store of the lab SQLite persistence bundle). The ninth is the host factory template in `intergrax/scaffold/new_application_product.py`; a generated host now hands over a store beside its task checkpoint database.
