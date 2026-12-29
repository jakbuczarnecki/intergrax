# FCS determination at G2 `4d605cc0ce` (AFS-W4-04-P397, g9 round)

Specification: docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md

**Ruling: FCS PENDING. FCS is not declared and no SHA is pinned.** One required input is missing: checkpoint evidence for the tests that read documents changed after the source runs (section "Needs a run"). The ladder is not changed. The T4 record [`AFS_W4_04_FCS_T4_RECORD.md`](AFS_W4_04_FCS_T4_RECORD.md) and the FCS row for G2 `75879377` stay as history.

**Identity**
- Evaluated head: `a68cbc449e29b256710842a15d545c2aac360035` (tree `af7979e0d409ca8645d1399f8d5a8c096157c6f8`), `development` at the time of the fetch.
- G2 = `4d605cc0ce7ed1a469ee4b9a42441a91e411d999`; R = `24831cb8d05be44ae176e6b7445c55ebad2aa9da`; P1 = `4388aeea11b296a4289b3e8eca4f9a205a303f56`.
- Independent delegate (sub-agent) under OD-AF-51. I did not write the product changes, the R record or the earlier audits.

## Conditions of AFS-W4-04

| Condition | State | Basis |
| --- | --- | --- |
| IIAC validator reports IN_FORCE (exit 0) | MET | run at the evaluated head |
| Held paths equal G2 | MET | run at the evaluated head |
| Known-red register has no row of class EXPECTED-RED-UNTIL that is not FIXED | MET as worded, with the reservation below | register and JSON twin read |
| Checkpoint verification (section 1.8) green at the FCS SHA | **NOT MET** | equivalence not demonstrated for document-reading tests |

## Fresh at the evaluated head

| Input | Result |
| --- | --- |
| `verify_iiac_policy_activation --repo . --require-in-force` | exit 0, IN_FORCE @ IIAC-2026-11-05.1 from `4388aeea11`; product qualification IN_FORCE_PRODUCT_CERTIFIED |
| `scripts/governance/verify_held_path_freeze.py --repo-root . --head HEAD` | exit 0, FREEZE_HOLD, 0 held paths changed since G2 |
| `scripts/maintenance/check_arch_freeze_manifest_drift.py check --root .` | exit 0 |
| `git diff --name-only G2 HEAD` | 51 paths, 0 outside `docs/` |
| `git diff --name-only G2 R` | 50 paths, 0 outside `docs/` (I-3) |
| Ancestry | G2, P1 and R are ancestors of the evaluated head |
| Push checks at the evaluated head | boundary-gates 52465252158, arch-freeze-manifest-drift 52465252093, held-path-freeze 52465252054, enterprise-debt-register 52465252009: success |

## CI portfolio

No run is relabelled as a run of the evaluated head. Head SHAs and conclusions were read with `gh`; test counts and JUnit contents were not re-read.

| Run | Run SHA | Result | Inputs against the evaluated head | Use for FCS |
| --- | --- | --- | --- | --- |
| `ci full` 52233897973 (`unit-tests.yml`, dispatch) | `924360fe6139d3e9dbb49d865108dfbc734cca14` | success, all non-skipped jobs | ancestor; 22 paths differ, 0 outside `docs/` | equivalent for product and test code; not for tests that read the changed documents |
| `governance-fast` in push run 52175547677, artifact `sha256:df1325f5cbe79d2129799ef4b346ef721ff9d872880f3bcf8bddd6f22b5b1a1e` | `7f6de042208e7b643574bd4dbd73933fe78269f2` | success | ancestor; 39 paths differ, 0 outside `docs/` | equivalent for code; **not** for governance tests that read the changed documents |
| `adas-tests`, same run 52175547677 | same | success | 0 outside `docs/` | carried |
| Required check `Regression gate / ci-smoke`, PR 2388 run 52464586042 | `4d47a50375a9759b82afaa539caedf7a1d153810` (PR head) | success; `governance-fast` skipped in this run | PR head, not a `development` commit | required-check evidence of that publication only |
| Required check `boundary-gates`, push run 52465252158 | evaluated head | success | exact | exact |
| `pt_b01` 52265229407, `pt_b02` 52265251696, `pt_v03` 52268007694 | `6c0f71a0014a360bcf2464deeff20b237d054874` | success | ancestor; 0 outside `docs/` | not required by the AFS-W4-04 checkpoint contract; available |

Components of the T4 portfolio and their g9 counterparts:
- `compat_x` and `prod_q` d7 run: at T4 it covered test files changed after the full run. No file outside `docs/` differs from `924360fe`, so no such run is owed.
- EBH-7 L3 replay: not part of the checkpoint verification contract and not named by AFS-W4-04. It binds `TEST_EXECUTION_SHA` (M3). The evidence read shows none for this G2.
- Expected-red probe: waived for this G2 by OD-AF-101.

The `governance-fast` job cannot be refreshed for a documentation-only head: the push filter excludes `docs/**`, PR runs into `development` execute it only for governance code changes, and no dispatch profile selects it (DF-261).

## Needs a run

Section 1.8a rule 2: a changed document alone is no reason to run the suite, but a test that reads it is verified. No run listed above executed these files against the current documents, and no pytest was run by this item. Changed documents that are read by name include the SHA ladder, `IIAC_POLICY_ACTIVATION_RECORD.json` (now the g9 record), the Operator decision register, `KNOWN_RED_REGISTER.md`, the g9 `test_matrix.txt` and `audit_scope.json`.

**Missing run 1 (local, targeted, no CI dispatch and no CI consent needed), at the head that is to be pinned.** Run by area; exit codes and counts recorded.

- `tests/unit/docs/`: `test_known_red_classification.py`, `test_known_red_register_twins.py`.
- `tests/unit/governance/`: `test_agent_merge_guard.py`, `test_arch_freeze_plan_traceability.py`, `test_cursor_integrator.py`, `test_e05_role_separation_identity.py`, `test_evol_x_real_repo_fresh_clone.py`, `test_iiac_activation_gate.py`, `test_iiac_negative_guards.py`, `test_k3_held_path_freeze_workflow.py`, `test_lint_iiac_closure_regex.py`, `test_merge_autonomy.py`, `test_merge_classifiers.py`, `test_pfp_post_freeze_policy_gate.py`, `test_publication_contract.py`.
- `tests/unit/maintenance/test_check_arch_freeze_manifest_drift.py`.
- `tests/unit/qualification/test_evol_x_closure_preflight_b4.py`.
- Files that import a module naming a changed document; whether they read the live file was not determined, so they belong to the run: `tests/unit/governance/test_arch_freeze_counters.py`, `test_build_rw_plan.py`, `test_held_paths.py`, `test_iiac_g0_inventory.py`, `test_iiac_new_verifiers.py`; `tests/unit/qualification/test_evol_x_b4_ruff_evidence_exemption.py`, `test_eder_p30_agent_edits.py`; `tests/unit/runtime/architecture/test_npsc5f_final_evidence_plane_qualification.py`; `tests/unit/testing_support/test_npsc5f_baseline_provenance.py`, `test_npsc5f_final_protected_drift.py`.

The list comes from a search for file names and module imports; it can miss a test that reaches a document by a directory walk. If the run is green and nothing outside `docs/` differs from G2, a follow-up delegate can rule FCS by carrying 52233897973 and 52175547677 for everything else. The record and ladder commits that pin FCS change the ladder again; they pin an earlier, tested SHA.

## Known-red register

57 rows. Every row's class and JSON `status`:

| `red_class` | `status` in JSON | Rows | KR ids |
| --- | --- | --- | --- |
| FIXED | FIXED | 38 | 03, 04, 06, 07, 08, 09, 10, 11, 13, 14, 15, 16, 17, 18, 19, 20, 23, 24, 26, 27, 28, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 57 |
| OUT | no `status` field | 6 | 12, 47, 48, 49, 50, 51 |
| PROVEN-ENV | PROVEN-ENV | 13 | 01, 02, 05, 21, 22, 25, 29, 30, 52, 53, 54, 55, 56 |

- The six rows without a `status` field (KR-12, KR-47 to KR-51) are class OUT by cited Operator decisions (AF-PKG2-KR-43, OD-AF-45). They are not EXPECTED-RED-UNTIL rows.
- No row has class EXPECTED-RED-UNTIL, PENDING-ENV or FIX-OPEN. The R21h-ENV entries of section 2b are skips outside the table.
- **KR-09 (section 2c, R17 and PT-V04).** Under the specification wording this does **not** block FCS; it blocks M3. The FCS condition names only the class EXPECTED-RED-UNTIL; the F10 `--check` and the `test_b6_f10_*` nodes are not part of the checkpoint portfolio (`ci full` is green on the same non-`docs/` tree on which they are red); I-8 requires them green at M3. OD-AF-104 accepts them for PT-Q02 only and is not the basis of this reading.
- **Reservation.** The KR-09 row and its JSON twin still say FIXED while the nodes are red. PT-Q02 section 13.4 records the row update as agent work "before FCS or M3 relies on the register". It is not an AFS-W4-04 condition; it should be done before the pin. Section 12.4 of that audit states that an EXPECTED-RED-UNTIL row is not sufficient for these nodes, and such a row would block FCS.
- KR-31 reads FIXED while its nodes were red at T4 (OUT under OD-AF-79; DF-235, accepted until CLOSED by OD-AF-81). Not re-measured here. Do not cite it as green.

## Reserved and Operator acts

None is required for FCS itself. FCS is decided by the deciding authority or the independent delegate (section 1.7, I-9, section 1.8a rule 3, OD-AF-51). The OD-AF-12 activation for this G2 is recorded and validated above. Not needed for FCS and still with their own authority: a CI run that needs consent (for example the EBH-7 replay before M3), ratification of G2 (OD-AF-99 is not ratified), ENTRY and CLOSED.

## Not verified

- No pytest and no CI dispatch by this item.
- JUnit contents and test counts of the cited runs; live GitHub settings.
- The substance of PT-Q02, the RB-2 certification and the Operator chat answers behind the cited decisions.
- The red set of the whole repository at the evaluated head, including `tests/qualification/`.
- Whether the M3 re-pin will move a held path.
