# Addendum to `WP_K_ROW_VERDICTS.md`: re-ruling at T4 (AFS-W7-05-P314)

Recorded from the independent row auditor's reply (item id in the title).

T4 = `277d417a70050850833c078bab1818be92d36145`, T3 = `ef79ae447d20f71099aea0a045c25c93f777cbe8`. The requirement is "stale inventories = 0" (`ARCH_FREEZE_FRZ_ACCEPTANCE_MATRIX.md:520`; the same cell names "regression gate set; known-red classes"). No row status, register, product file or test was changed, and nothing was committed.

## 1. FRZ-REG-05: **PASS (scoped)**, was FAIL at T3

The scope is the in-scope inventories. Inventories behind nodes the Operator classed OUT are not counted (section 1.4).

### 1.1 Independent check of the COMPAT-X attribution: confirmed

I rebuilt the closed-world inventory with the T4 builder over the product tree (`intergrax`, `applications`, `agents`) of ten states: `fca028eaa`, T4, and each of the four named commits and its parent.

| State or commit | Raw / exclusions | Delta measured by id |
| --- | --- | --- |
| `fca028eaa` | 7643 / 5510 | previous pin |
| `088c969ddf` | 7643 / 5510 | 6 wire ids moved by line |
| `8d5b8a6c83` | 7641 / 5508 | 8 wire ids moved by line; 3 exports removed, 1 added (`build_contract_registry_snapshot`) |
| `9d0e184a1d` | 7640 / 5507 | 1 export removed (`hard_marketplace_tenant_isolation`) |
| `e9e59974f2` | 7643 / 5510 (own branch) | 1 wire id moved by line |
| T4 | **7640 / 5507** | surfaces 2133, unclassified 0 |

- The four commit deltas add up to the whole `fca028eaa` to T4 delta by id. The unexplained residue is empty for candidates and for exclusions.
- The 15 removed and 15 added wire exclusions pair one to one on file, method, ordinal and identical statement text.
- The change in `tests/fixtures/compat_x/repin_pdc_x_p7_delta.json` equals the measured exclusion delta (35 ids). The five export candidates sit in the groups of the commits that changed them.
- The fixture does not list the 30 `wire.*` candidate ids of the line moves. It records them only as exclusions, as it does elsewhere (none of its 313 added candidates is `wire.*`). The net is zero and the arithmetic holds.
- Remainder 7639 and fingerprint `9f3d067b38085bfa37d48e3706012b3d13d1325b9e3a3f7c98970942b4b7a5b6`, recomputed at T4, equal the pins in `tests/qualification/compat_x/_compat_x_semantic_identity_reconciliation.py`.

### 1.2 The "inventory runs missing" point: met

| Inventory | Evidence | Applies to T4 because |
| --- | --- | --- |
| COMPAT-X | run 51979871987, 435 passed, log shows `db4ad6f205` | no difference to T4 outside `docs/` |
| CONFIG-X | run 51969581397, 199 passed, log shows `d3fd1274c9` | outside `docs/`, only `test_prod_q_p0_integrity.py` differs |
| STATE-X | same run, 747 passed, 6 skipped (CF audit figure) | same |
| P3 (inside `qual_x`) | same run, 98 passed (CF audit figure) | same |
| TENANT-X | my T3 run, 3 pinning files, 41 passed | not in run 51969581397; product and `tenant_x` unchanged T3 to T4 |
| ECS S5-27 | `build_campaign_b_closure.py --check` at T4: "committed files equal the rebuild", exit 0 | run directly at T4 |

The S5-27 builder reads the enterprise campaign specification (`build_campaign_b_closure.py:25`), which differs between `d3fd1274c9` and T4. That is why I did not carry it from run 51969581397 and re-ran the check.

### 1.3 ECS-S3-09

It was red in run 51969581397, and its record was repaired in T4. My recount at T4 finds 23 stages, 238 listed paths and none untracked.

### 1.4 What the scope leaves out

My T3 verdict did not list the first two items. They do not change the COMPAT-X finding, but the deciding authority should see them.

- **PDC-X impact map.** Three nodes are red at T4 because product modules have no impact-map row (the decision record states 46). This is an incomplete inventory in the plain sense. OD-AF-79 classes those three nodes OUT and defers the map until after CLOSED (DF-234). It also says it decides no qualification status. My reading is that a node classed OUT is outside what this row counts. If the deciding authority holds that OUT for the nodes does not remove the map from FRZ-REG-05, this PASS does not stand. The row then needs a recorded RESIDUAL decision naming it, or the map completed.
- **ECS committed outputs** (S5-31, S5-32, S5-42, S6-01; KR-48 to KR-51). These are outside the ARCH-FREEZE scope by OD-AF-45 ruling 1.
- **KR-31** still reads `FIXED` although its three nodes are red. OD-AF-81 records this until after CLOSED.

## 2. FRZ-REG-07: stays **NOT DETERMINABLE (E)**

This is the condition I will apply, once, to the delta run.

1. **Revision:** the job log shows that exactly T4 was checked out. A branch head with only `docs/` differences is not enough, because tests read `docs/`.
2. **Clean checkout:** a new checkout with `git status --porcelain` empty before the run and recorded after it. Any modified tracked file must be listed and explained.
3. **File list:** `git diff --name-only --diff-filter=AMR 026479a835 277d417a70 -- ':(glob)tests/**/test_*.py'` gives **523 files**, LF list sha256 `6c5959e0b54d6b6509fcc5d31e64b008f26ac6fab653c7ffda9a9bb879ec3f1a`.
4. **Manifest:** OS, Python and uv versions, `uv.lock` sha256 `9a266804689b3bafe5ce16cab4184bb48dc5f6b7663539097135883d95877541`, sync command with extras, every pytest command and its exit code, JUnit XML for each invocation.
5. **Completeness:** every one of the 523 files is run. Several single-process invocations are fine if their union is the list. No `-k`, `-m`, `--deselect`, `--ignore`, `-x`, `--maxfail` or xdist. A file with no test case in the JUnit files is listed with its reason.
6. **Finished:** no collection error, cancelled or timed-out invocation, and no exit code other than 0 or 1.
7. **Reds:** each failed or error node is listed by id and matched to an existing authority:
   - T4 addendum group A (the three OD-AF-79 nodes and the OD-AF-83 node), group B (the 19 `pdc_x/d3` nodes, only if extras are absent) or group D (KR-12, KR-48 to KR-51);
   - or a `known_red_register.v1.json` row that names the node, with the environment cause visible in its output (including KR-01, 02, 05, 21, 22, 25, 29, 30 under OD-AF-82 point 10).
   A rerun to green does not remove a red.
8. **Skips:** counted and listed with reasons. A skip is never counted as a pass.

**Outcome:** all eight met gives PASS. Any unmatched red gives FAIL. Any gap in points 1 to 6 or 8 leaves NOT DETERMINABLE. The list covers `tests/` only, as in the T3 command, not test directories under `applications/` or `agents/`.

## 3. Not verified

- I ran no pytest at T4. The run figures come from CI logs; the STATE-X and `qual_x` totals come from the carry-forward audit. I did not open any JUnit file.
- I did not read the Windows `s3_09` log named in the T4 red-set addendum.
- I did not count the 46 unmapped modules.
- I did not examine the inner nodes of the KR-12 batch failures.
- `tests/qualification/harness_01` inventory gates are not in run 51969581397. I did not run them and did not check another auditor's run of them.
- CONFIG-X still has no independent counter recount, only its suite.
- I did not re-rule the other 15 WP-K rows.

DONE: FRZ-REG-05 at T4 is PASS (scoped; depends on reading OD-AF-79 and OD-AF-45 as outside the row, section 1.4); FRZ-REG-07 is NOT DETERMINABLE (E) with the acceptance condition in section 2.
