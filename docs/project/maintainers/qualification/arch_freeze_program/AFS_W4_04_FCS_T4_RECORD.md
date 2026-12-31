# FCS pin at T4 `277d417a70` (AFS-W4-04, AFS-W7-05-P309)

Transcribed by AFS-W7-05-P310 from the delegate's ruling, saved by the orchestrator from the delegate's reply. T3 record `AFS_W4_04_FCS_T3_RECORD.md` is kept as history.

Specification: docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md

**Ruling: FCS PIN at T4 `277d417a70050850833c078bab1818be92d36145`.** No required FCS input is missing. It does not decide M3, ENTRY, admission or CLOSED.

**Identity**
- FCS = T4, G2 = `75879377930b61c29c420ae3ab7aad2db47abc4e`, R unchanged (`e1e44ad2f24916e84a1274033b0e51b6302b3744`).
- Delegate under OD-AF-51 and OD-AF-61, not ratified by the Operator.
- I did not implement PR 2350 or 2353, and I am not the B6 auditor or a certifier.
- I wrote the g6 and T3 FCS rulings.

**Fresh at T4**

| Input | Result |
| --- | --- |
| IIAC validator, `--require-in-force` | exit 0, IN_FORCE @ IIAC-2026-11-05.1 |
| Held paths against G2 | 0 changed, exit 0 |
| G2 manifest drift check | exit 0 |
| G2..T4 on `intergrax`, `agents`, `applications`, `scripts`, `.github`, `pyproject.toml`, `uv.lock` | 0 files |
| Ancestry | G2 and T3 are ancestors of T4; T4 is an ancestor of `development` `0a0aa8b09d` |
| `governance-fast`, push run 51983167953 | 5000 tests, 0 failures, 0 errors, 2 skipped; `sha256:4a1d5aff5e7e4c6e18db2a930e0ba12863d58e54528a228569deb5fc4c443b67` |
| `adas-tests`, same run | 1833 tests, 0 failures |
| Push checks: boundary-gates, held-path-freeze, manifest-drift, debt-register | success |
| EBH-7 L3 run 51984358924, replay head `2dc968f62b`, TEST_EXECUTION_SHA = T4 | success; 760 passed, 9 skipped, 0 failed (count from the B6 auditor) |
| Local Windows: `tests/unit/docs` | 469 passed |
| Local Windows: five unit files that read changed documents | 6, 5, 29, 3 and 1 passed |
| Local Windows: ECS-S3-09 gate-files test | 8 passed |

The five unit files are `test_stage12_isolation_decision`, `test_platform_plugin_config_di_convention`, `test_check_arch_freeze_manifest_drift`, `test_ecap_w5_09_revision` and `test_check_agent_creation_guide_acp_canon`.

**Carried, with the equivalence basis (section 1.8a rule 2)**
- **`ci full` 51918289595 at `b7606d2721`** (success, 16/16 non-skipped jobs):
  - Outside `docs/`, `b7606d2721..T4` changes five files, all under `tests/qualification/` or `tests/fixtures/compat_x/`: one `ebh_7` constant, three `compat_x` files (one is the fixture) and one `prod_q` test.
  - No product, script, workflow or dependency file changed.
  - `ci full` collects `tests/unit`. Its imports from `tests.qualification.prod_q` and `compat_x` are helper modules that did not change.
  - Unit tests that read changed documents are covered by `governance-fast` or the local runs above. `evol-x-b4-preflight` succeeded in run 51983167953.
  - The closeout script's one changed-document check ("Harness SLO catalog" present) holds by direct search.
- **`compat_x` and `prod_q` d7, run 51979871987:** the log shows a checkout of `db4ad6f205`, and `db4ad6f205..T4` has no difference in `tests`, product paths, `scripts` or dependency files. The run's own head SHA is `8e2b8dc873` (evidence branch).

No source run is relabelled as a run of T4. No new `ci full` is required for FCS.

**Known-red register**
- 38 FIXED, 13 PROVEN-ENV, 6 OUT; no EXPECTED-RED-UNTIL and no PENDING-ENV rows. The AFS-W4-04 requirement holds.
- KR-31 still reads FIXED although its three nodes are red (OUT under OD-AF-79, record form OD-AF-81). Do not cite it as green.
- The red set of record at T4 is `AFS_W7_05_T4_RED_SET_ADDENDUM.md`, with OD-AF-79 and OD-AF-83.

**B6 merge condition (`B6_ADDENDUM.md` section 5): holds on `0a0aa8b09d`**
- All 25 files of T4..`c6e9db83f2` have the same blobs on `development`.
- `executable_identity_violations(T4, 0a0aa8b09d)` returns `()`.
- T4..`development` has no path outside `docs/project/maintainers/qualification/`.

**Limit of the earlier ruling**
My T3 ruling did not cover `compat_x` or ECS-S3-09. The auditor's correction (section 3) says both were red at T3, so that ruling is no evidence that T3 had no unregistered reds.

## Not verified
- The Operator's chat answers behind OD-AF-79 to OD-AF-83, and the substance of OD-AF-82's 14 points.
- The B6 substance (F09, F10, artifact digests, replay JUnit), which I took from the auditor.
- The 42-node enumeration of sweep run 51969581397, the `pdc_x/d3` provider-extras proof and the PROVEN-ENV proofs.
- The pass counts inside run 51979871987.
- There is no `ci full` at T4 and no CI run of ECS-S3-09. My local runs were on Windows only.
- `phase_w_ops_evidence.py`, local run at T4: exit 0, `slo_documentation` passed; `shadow_eval_gate` and `release_cycles` not passed, cause not investigated.
- The red set of the whole repository at T4, the review of PR 2353 and live GitHub settings.
