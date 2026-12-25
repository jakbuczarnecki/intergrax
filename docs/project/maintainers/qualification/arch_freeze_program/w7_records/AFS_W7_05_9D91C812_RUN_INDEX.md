# AFS-W7-05: local evidence run index at the M3 candidate 9d91c8120c

- Date: 2026-12-24. Item: AFS-W7-05-P70.
- Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md`.
- Commit under test: `9d91c8120c83b6de36e1d7f164f78e351ee97002` (the M3 candidate).
- M3 is not pinned when this record is written; the runs are evidence for a pin at exactly this SHA and for no other.
- Work list: the 138 `local run` items of `AFS_W7_M3_9D91C812_REQUALIFICATION_SCOPE_evidence/evidence_items.tsv`.

This record lists evidence only. It sets no row status and decides no requirement.

## 1. Summary

- 138 evidence items: 134 runs of their own, plus EV ids of `evolb4_0`, `_1`, `_3`, `_4` served by the one `evolb4_2` run. No item left without a run.
- 134 runs: 118 exit 0, 16 exit 1. JUnit totals: 12534 test cases, 87 failures, 43 errors, 140 skipped.
- Summed run time 23821 s; wall clock from first start to last end 10567 s (lane runs only).
- Read sections 3 and 4 before using any result: the first lane environment lacked extras, and part of the runs did not execute on an unmodified tree.

## 2. Environment and command

- Windows 11 (`Windows-11-10.0.26300-SP0`), Python 3.12.11, uv 0.13.4 (7456b60bc), pytest 8.4.2, duckdb 1.5.6. 12.62 GB free RAM before the first lane.
- `uv.lock` sha256 `9a266804689b3bafe5ce16cab4184bb48dc5f6b7663539097135883d95877541`, unchanged throughout.
- Lane environment (all 134 runs and the diagnostic/proof runs): a new venv in a harness worktree, `uv run --frozen --extra dev-ci --extra dev-unit-cert python -c "import duckdb, pytest; ..."` (exit 0), then `uv run --no-sync`.
- Workflow extras environment (`depfix_*` only, synced after the last lane ended): `uv sync --frozen --extra dev-ci --extra dev-unit-cert --extra integrations-postgresql --extra vector-chroma --extra llm-ollama --extra llm-langchain-ollama --extra parsing-web --group platform-proofs-vpi-dataset` (`.github/workflows/unit-tests.yml` lines 481-483).
- Command per scope: `uv run --no-sync python -m pytest <files> -q -rs -p no:randomly -o cache_dir=.tmp/pt/c<lane>_<n> --junitxml=.tmp/p70/out/<run>.xml --basetemp=<root>/<lane>_<n>`. `<files>` is the explicit list in `run_scopes.txt`. `dima_nodes` ran the files of its `needed_at_new` cell, with no further node selection.
- Basetemp roots: lanes 1-4 `.tmp/pt/` inside the worktree (long path); lanes 5-11 `D:/Projekty/_wt/intergrax/_scratch/p70/` (short, outside the repository); `eder_0` and `eder_1` inside the worktree.
- The 8 items whose files are all inside a CI run at NEW were run locally once; no node-count comparison with CI was made.

## 3. Lane history

- Lanes 1-4 started first. Five items (`evolb4_0`..`evolb4_4`) are one identical command at this SHA (the whole file `tests/unit/qualification/test_evol_x_closure_preflight_b4.py`). Three extra copies (`evolb4_0`, `evolb4_4`, `evolb4_3`, running in lanes 2-4) were cancelled as duplicates: cancelled, no result claimed, not counted as failed. `evolb4_1` was never started. Lane 1's copy (`evolb4_2`) ran to the end.
- Lanes 2, 3, 4 were replaced by lanes 5, 6, 7 (same scopes without the duplicates).
- Later lanes 1 and 5 were cancelled and their unfinished scopes moved to lanes 8-11. Two scopes were interrupted and run again once from the start: `qual_x_0` and `prod_q_1`. No finished scope ran twice.
- At most four lane processes ran at a time. One exception: the diagnostic `evolb4_diag3` ran as a fifth pytest process (48 s).

## 4. Tree modification during the runs

- `x_unit_platform_proofs` (lane 9; `test_canonical_cli_reproduces_scenario_proof` runs the canonical scenario) rewrote five tracked files under `platform_proofs/scenarios/ai_incident_investigation/output/` while other lanes were running. The files stayed modified until they were restored (`git restore`) after the last lane ended.
- Diff preserved as `tree_modification.diff` (sha256 `276345a39f2aba93ae875d7220d6286eed29551db0dc78ea67c0fbc94bacb3e5`).
- 53 runs ended with the modified tree (column `tree` = `modified` below). Their tree was not exactly the candidate tree. Two reds are caused by it (`state_x_2`, `state_x_3`; both nodes pass on the restored tree). This record does not claim that the passing results of the other runs in that set are unaffected, and they were not repeated.

## 5. Runs

Columns: entries = number of scope entries; basetemp = where the temporary root was; tree = `git status --porcelain` when the run ended.

| run | evidence item | exit | result line | entries | lane | basetemp | tree | JUnit sha256 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| bg_01_0 | EV-0001 | 0 | 22 passed in 5.50s | 2 | 9 | outside (short) | modified | `24a0697bf9c1696b155153cecf97a6161d03080ffc45052f9146caf183bee3d9` |
| ce_01_0 | EV-0002 | 0 | 20 passed in 154.30s (0:02:34) | 3 | 6 | outside (short) | clean | `4c083285ae461d4aa3295e0ae23cf53ea63c75dcd4eee2654599a69dba9d2912` |
| ce_02_0 | EV-0003 | 0 | 21 passed in 19.41s | 2 | 6 | outside (short) | clean | `1a9cb3db2907e3fa0fdd7d233b4dda8cf62534745b83b6128d82e34acc4d7bda` |
| compatx_0 | EV-0004 | 0 | 60 passed in 178.62s (0:02:58) | 6 | 6 | outside (short) | clean | `51af63e94401bd7a9ae83c7f04a2c3940623baac0bfabbf1b5d4b4fa3355fec7` |
| compatx_1 | EV-0005 | 0 | 137 passed in 102.25s (0:01:42) | 7 | 11 | outside (short) | modified | `e2b305a7459f1b0e494ae60395ba8b6849147e6673fdd0df61a4a911b434f58f` |
| compatx_2 | EV-0006 | 0 | 127 passed in 149.72s (0:02:29) | 6 | 7 | outside (short) | clean | `bdd62af2c616c7bc7912321e0e045da709e01cc80505fa9e68313443b0097c35` |
| compatx_3 | EV-0007 | 0 | 46 passed in 179.24s (0:02:59) | 6 | 10 | outside (short) | modified | `40b78cf02bd794e3e2c51d05759446113e1084c3c7ce262702ec010eac3acffc` |
| config_x_0 | EV-0008 | 0 | 24 passed, 1 warning in 27.45s | 2 | 7 | outside (short) | clean | `4475a2709630ebbdd5ad8adef721559aab1d8f027d4b6cc749a4bb03f9295021` |
| config_x_1 | EV-0009 | 0 | 43 passed, 2 warnings in 25.65s | 3 | 10 | outside (short) | modified | `fa0593b1c6e2eb9cd4ddab51806e526a84db55ceed5308d41a50af301c16fef3` |
| config_x_2 | EV-0010 | 0 | 132 passed in 281.22s (0:04:41) | 3 | 1 | inside (long) | clean | `4607463e859777874407af3f7f06a051dfdac55335596b1018f3fbd7c28be09e` |
| ctrl_x_0 | EV-0011 | 0 | 79 passed in 82.20s (0:01:22) | 11 | 6 | outside (short) | clean | `beb01bbaeaa4a220a5078be293aed815ed1218aa97fbcb6c630f0e3bf07bfa35` |
| cxr4_0 | EV-0012 | 0 | 27 passed in 567.01s (0:09:27) | 1 | 7 | outside (short) | clean | `8acccc1cc79d9571802424106f8ae5a15593af8005e39ff369aee817a365d67d` |
| cxr4_1 | EV-0013 | 0 | 27 passed in 590.53s (0:09:50) | 1 | 1 | inside (long) | clean | `3e309e297d85381ac28e387a6536eda8c97461dbc4bea833eaca9e4047c36c53` |
| cxr4_2 | EV-0014 | 0 | 27 passed in 640.20s (0:10:40) | 1 | 7 | outside (short) | clean | `2fcf624998e6f361452b737e79eb7a88cc59cc968edd819fef9ea1a75e4b3ad0` |
| cxr4_3 | EV-0015 | 0 | 27 passed in 568.09s (0:09:28) | 1 | 5 | outside (short) | clean | `17f133cc63bd9a3c5232784e168b9010b5345226fc2f2988ee843715d2f4a6b8` |
| cxr5_0 | EV-0016 | 0 | 37 passed in 1084.67s (0:18:04) | 1 | 5 | outside (short) | clean | `9ade9df41471e3ec3a8cf555069e1bbcebef97bdc6c6aeea93d1e537e020d7ef` |
| cxr5_1 | EV-0017 | 0 | 37 passed in 1082.59s (0:18:02) | 1 | 1 | inside (long) | clean | `6d09e523da5d42f940d864e426e7f8ea03665461c41d594a94629ac2c96c878b` |
| cxr5_2 | EV-0018 | 0 | 37 passed in 996.57s (0:16:36) | 1 | 5 | outside (short) | clean | `57c019aa3db2d9eb539722f5f4c7c9c8d4096da7bc559f1c0d5706029fbc49ce` |
| cxr5_3 | EV-0019 | 0 | 37 passed in 914.46s (0:15:14) | 1 | 5 | outside (short) | clean | `2395d56b6abd94a92313ce430f3eeaea928f63f0353b96e075c50215a807db36` |
| cxr5_4 | EV-0020 | 0 | 37 passed in 984.24s (0:16:24) | 1 | 6 | outside (short) | clean | `954e146375dcf39ed10f36a2681edd9ba4da5db9bfa0420300078226870642dc` |
| dima_nodes | EV-0021 | 0 | 279 passed in 76.45s (0:01:16) | 14 | 7 | outside (short) | clean | `496ea7e2bf6ed9566743fa1bbbea7df63012e749230edf87458d643726b2c5fb` |
| ecs309_0 | EV-0022 | 0 | 60 passed in 9.14s | 2 | 9 | outside (short) | modified | `d231f6d64a57118e6bfbe63e148d62edf95519852987dee43c6a5ae839fd9f4f` |
| eder_0 | EV-0023 | 0 | 87 passed, 1 skipped in 21.40s | 7 | 9 | inside (long) | modified | `72f7e1874d97ec52c459d704e7036b18665ab1fb7bb3bf8b00492a6358eb0279` |
| eder_1 | EV-0024 | 0 | 57 passed in 6.34s | 8 | 10 | inside (long) | modified | `f6adef63edbb2419655f3d8890eaece7ee58ae00038fa0270147b2d3b38baa61` |
| eder_2 | EV-0025 | 1 | 2 failed, 119 passed in 20.34s | 7 | 7 | outside (short) | clean | `9638242e9488810b10474ed7373a0266ebde044ad963b5e4c5d9e4007423dc7d` |
| evolb4_0 | EV-0026 | see `evolb4_2` | served by the run `evolb4_2` (identical command) | 1 | - | - | - | - |
| evolb4_1 | EV-0027 | see `evolb4_2` | served by the run `evolb4_2` (identical command) | 1 | - | - | - | - |
| evolb4_2 | EV-0028 | 1 | 6 failed, 499 passed, 3 skipped in 7496.46s (2:04:56) | 1 | 1 | inside (long) | clean | `bc673bd1777a024ce38ed0d33349fb580859d050779dfe08700e2adbab895f37` |
| evolb4_3 | EV-0029 | see `evolb4_2` | served by the run `evolb4_2` (identical command) | 1 | - | - | - | - |
| evolb4_4 | EV-0030 | see `evolb4_2` | served by the run `evolb4_2` (identical command) | 1 | - | - | - | - |
| g_agents | EV-0031 | 0 | 4 passed in 1.70s | 1 | 7 | outside (short) | clean | `dd92fbf4830af430604fcd14843497964d388611a83f4d613dd53a791e3fdd69` |
| g_apps | EV-0032 | 0 | 61 passed, 1 warning in 14.49s | 7 | 6 | outside (short) | clean | `a8ab4a39e70d03fe186f82dc1a0549f5d0cb2bf27ac2f3706d078d69e9954635` |
| g_evol_experiments | EV-0033 | 0 | 25 passed in 9.42s | 1 | 8 | outside (short) | modified | `07743ac4b751a026a9990f1189d97df9f382385202db0c07436c2580b3cc61fe` |
| g_evol_frz | EV-0034 | 0 | 22 passed in 25.88s | 1 | 11 | outside (short) | modified | `e1c6bdb1399afb5372320cc2dcb125764c78d938c977b4b9c7d8c361980a06ad` |
| g_evol_gates | EV-0035 | 0 | 219 passed in 688.02s (0:11:28) | 1 | 7 | outside (short) | clean | `fed2fac9040f5117167292e4da24c984cd8f4805f43ae867a332b67cc1739be1` |
| g_evol_metrics | EV-0036 | 0 | 26 passed in 176.60s (0:02:56) | 1 | 6 | outside (short) | clean | `cdd9d912db8c9954ef6d7f7fe419723a6daf0206dd30e8776cac82f9908571cc` |
| g_mp4r7 | EV-0037 | 0 | 11 passed in 4.19s | 1 | 10 | outside (short) | modified | `4fd2780efcfdf8c83d4233ace166fd2c3cdc2b4bd66fdd60a47679bbfd1a7ac0` |
| g_runtime | EV-0038 | 0 | 41 passed in 10.88s | 4 | 11 | outside (short) | modified | `79dda2bd65047ec6361a6ae868066acac7a6061d13363df24186d12dc24e1e9b` |
| g_vision | EV-0039 | 0 | 18 passed in 0.81s | 1 | 7 | outside (short) | clean | `8dc8c49f26dd16a477f7c52d83691e012843f6bc861e0d3f5ffa879abeef45c4` |
| gr12_0 | EV-0040 | 0 | 86 passed in 30.33s | 7 | 6 | outside (short) | clean | `c2ac683e26a21bee519e094662d3d8f0ec1efb29091f22841ded4eff09edb0a6` |
| gr12_1 | EV-0041 | 0 | 53 passed in 5.01s | 7 | 6 | outside (short) | clean | `ead8236ab2b86be2975ee99e71d1791c5487e31c2dbafa9d20aafcde6e766426` |
| guardrail | EV-0042 | 0 | 5 passed in 4.13s | 1 | 7 | outside (short) | clean | `2ac5c8161493e7a2f747d1356c61b3d61352493fd6ce96f564239dc8e6a27dd0` |
| harness_01_0 | EV-0043 | 0 | 134 passed in 101.90s (0:01:41) | 15 | 7 | outside (short) | clean | `341408e3883a5d076a15405fb5b0dfb7e5e111d2c76ae55c15179ade188350ba` |
| harness_02_0 | EV-0044 | 0 | 18 passed in 3.78s | 1 | 6 | outside (short) | clean | `367f0e45342dfcf6d6e72ce5f8865f06cfb78dda945450aa5ee6ff7adecd742e` |
| health | EV-0045 | 0 | 5 passed in 0.75s | 1 | 7 | outside (short) | clean | `4757927741aa32bddb888571184a72e602efd92d429a67a4f464cbd6c1497c5c` |
| host_01_0 | EV-0046 | 0 | 20 passed in 9.42s | 3 | 10 | outside (short) | modified | `f2544d907e1eb57a5b78e7501d6342837efada9ba842e7466b496240254d91df` |
| inspect_01_0 | EV-0047 | 0 | 97 passed in 1.70s | 9 | 9 | outside (short) | modified | `5f5bfb6220a4df49ec2a8ef98e56a7a41ccf5b46a7a513f52aaaba9d7142574a` |
| invapp | EV-0048 | 0 | 86 passed in 10.89s | 5 | 7 | outside (short) | clean | `125d122bd7889668a7b299b5f5f39fe180c90ffe6feda584049730e5626c3f43` |
| invarch | EV-0049 | 0 | 39 passed in 21.81s | 6 | 11 | outside (short) | modified | `b2f2c42d338424751ba4eb7a3df6e413d4544b391c0bb04050c6b309285dd994` |
| invcat | EV-0050 | 0 | 12 passed in 2.03s | 1 | 6 | outside (short) | clean | `2e49fc421d1a5a1f1fba7a35246aca95ed83170318c1247a07f9491ebf977f72` |
| invdist | EV-0051 | 0 | 26 passed in 0.88s | 1 | 7 | outside (short) | clean | `f6f574af644125e7e9686d9ce84d3b77b5700193a64c5a029aaa4b78661acec4` |
| invint | EV-0052 | 0 | 3 passed in 2.76s | 1 | 9 | outside (short) | modified | `fc36055b389cf977c9e93ae21773b509376407310f72c000268ba30521fe1167` |
| invrt | EV-0053 | 0 | 443 passed in 8.22s | 5 | 11 | outside (short) | modified | `9d30762f4318ca00e0eef419631654d967c9b9d651a4bd282866300dfeff2a4a` |
| invuarch | EV-0054 | 0 | 25 passed in 29.09s | 2 | 6 | outside (short) | clean | `70681cb30160b8097514704585d270fd0947b7cdedf4fff9cb7d2cba642313ae` |
| llmad_0 | EV-0055 | 1 | 13 failed, 296 passed, 7 skipped, 35 errors in 80.76s (0:01:20) | 29 | 11 | outside (short) | modified | `23d996327e3dad3671217e68d0d1cfbaf8180fd621f5664e746e415bc6f141d4` |
| llmad_1 | EV-0056 | 1 | 4 failed, 348 passed, 2 skipped in 41.77s | 33 | 10 | outside (short) | clean | `e9aafc60ea64d9c186b82ba620f2cfc0b64fb4695a8f241611fdc5eb76f41215` |
| mcp_server_x_0 | EV-0057 | 0 | 109 passed, 14 warnings in 94.12s (0:01:34) | 6 | 6 | outside (short) | clean | `61f6dc11b6336bdffde38f5e5014976bbe4df012836d66fe9c3164a70882197f` |
| mcp_server_x_1 | EV-0058 | 0 | 74 passed, 67 warnings in 117.43s (0:01:57) | 6 | 9 | outside (short) | modified | `3b4c3c629ac28286958ae69fcabc7dcb85c257d39c55a87d35c6e6ee041e36a0` |
| pdcx_0 | EV-0059 | 0 | 408 passed in 40.95s | 29 | 8 | outside (short) | clean | `ff8aeda88aa7f5411492485f96572d7369b7327167a6e04431ce6cf34933db4b` |
| pdcx_1 | EV-0060 | 1 | 5 failed, 259 passed in 76.39s (0:01:16) | 30 | 11 | outside (short) | clean | `e51b6f72b7515aefb89f484ca62bd36bc37d3b6571cadafca5abb712c20ff063` |
| pdcx_2 | EV-0061 | 1 | 6 failed, 260 passed, 8 skipped in 43.84s | 30 | 7 | outside (short) | clean | `00570721ac6242935bdefc3ffea7ac28f26cef0b530a924f24906f24bd9f3235` |
| pdcx_3 | EV-0062 | 1 | 20 failed, 313 passed in 47.78s | 29 | 10 | outside (short) | clean | `a530613dd9e0728120e8443d50001d9e6ee1de01bc69122a1bd3a47127cfe706` |
| pdcx_4 | EV-0063 | 0 | 235 passed in 67.39s (0:01:07) | 29 | 6 | outside (short) | clean | `7af57212abe72fa1bae6d4502d4ce0615581991a3a9829202d23d414295911f8` |
| plug_03_0 | EV-0064 | 0 | 18 passed in 71.33s (0:01:11) | 2 | 6 | outside (short) | clean | `72273790195926e05403c4da5513718c9b882f7d22ed0724da49b4d9415694dd` |
| plug_04_0 | EV-0065 | 0 | 4 passed in 10.95s | 1 | 6 | outside (short) | clean | `67a5c35fafee573cd099a3385f707e59442a2a1d1b44857778bcb76666f05062` |
| prod_q_0 | EV-0066 | 0 | 233 passed, 1 warning in 341.28s (0:05:41) | 23 | 5 | outside (short) | clean | `80a8cb425f1d546186f2646b2ed440263d293335081bada9d675b8d0c6a92b45` |
| prod_q_1 | EV-0067 | 0 | 261 passed, 2 skipped, 1 warning in 141.44s (0:02:21) | 23 | 10 | outside (short) | modified | `2d971d0fe9650cd6698add656397bff84daf0555b1a715f1d923e68a8f27b08a` |
| qual_x_0 | EV-0068 | 0 | 30 passed in 142.10s (0:02:22) | 2 | 11 | outside (short) | modified | `8fa4e93344db87d086e3cc1830581d05621c8fba3a2c558dc9094abe5df0bb2b` |
| qual_x_1 | EV-0069 | 0 | 36 passed in 223.69s (0:03:43) | 3 | 7 | outside (short) | clean | `ad2cdcdbb192591288022d4ad826e5f96ecda445fe2ac21a61f607040560d23c` |
| qual_x_2 | EV-0070 | 0 | 32 passed in 66.07s (0:01:06) | 3 | 10 | outside (short) | modified | `2febb4c60d5cbe9fd8990b3a3c5cddd5acce63d745901dfa17fbf14314e6131c` |
| roadmap_replay_x_0 | EV-0071 | 0 | 217 passed in 1494.45s (0:24:54) | 7 | 6 | outside (short) | clean | `338f33c46b2fa285b92486ae43e4ef4970c9f738d9ba8191abded958ee609280` |
| rt | EV-0072 | 0 | 53 passed, 1 warning in 7.48s | 5 | 6 | outside (short) | clean | `4f1147458f3b9b1f0d69a4b855b069ccbc50bfab4a3ed267124a222a457a87e8` |
| sched_01_0 | EV-0073 | 0 | 20 passed in 8.86s | 2 | 7 | outside (short) | clean | `e19a82bd132aedba41b8f2fad1bcf4d8b9e5fffc6a04de99e18a7b2d724e6d3f` |
| sec | EV-0074 | 0 | 21 passed in 10.10s | 2 | 11 | outside (short) | modified | `11ba9c272b76440df8bc177246246b2ab168e10f26c342046e6cdb217cfdb09d` |
| sec42_applications_shared | EV-0075 | 0 | 3 passed in 0.67s | 1 | 8 | outside (short) | modified | `ee64b480d96415c72f5855bf1799587463be50d0a0ead2d296568ee21e020537` |
| sec42_runtime_security | EV-0076 | 0 | 12 passed in 9.59s | 1 | 11 | outside (short) | modified | `d994ca2123b00a43179d178ae05155981b94f044e52ab59a253fa96da8dae15a` |
| session_01_0 | EV-0077 | 0 | 26 passed in 29.30s | 3 | 11 | outside (short) | modified | `a6340a3c30e36b62598e057cea6ce144fcd583778fdccc776b4cd81935279279` |
| skills | EV-0078 | 0 | 36 passed in 18.31s | 3 | 9 | outside (short) | modified | `cc49c99c3a974aae6b6cd53a577c3f00758327c8345722c3d381617fc1ffe3ef` |
| state_x_0 | EV-0079 | 0 | 135 passed in 115.68s (0:01:55) | 3 | 6 | outside (short) | clean | `93d46127ca80512c754a3d6d5ddcc47168d284b3c095c2b1b6c4be0419cf0aaf` |
| state_x_1 | EV-0080 | 0 | 434 passed, 6 skipped in 290.14s (0:04:50) | 4 | 5 | outside (short) | clean | `e9dc1e6c00934bdaedcec757139c440587c92943346008d1e2ded54ed9047342` |
| state_x_2 | EV-0081 | 1 | 1 failed, 87 passed, 1 warning in 46.86s | 3 | 11 | outside (short) | modified | `020ddd36183f13f0b8066c328febaf676184cf41ad923e9bbe132be78fba76e9` |
| state_x_3 | EV-0082 | 1 | 1 failed, 89 passed in 21.33s | 3 | 9 | outside (short) | modified | `41cf90cc2ffeb4dd95b7beeec0235bc041e8c904e6cb2eb408174d1dd15cab84` |
| strategy_0 | EV-0083 | 0 | 74 passed in 31.65s | 12 | 7 | outside (short) | clean | `f843fe3683835c0f20720da6798d9e7f2c1a4ed3177d6cc984b079ed09a3a5a9` |
| strategy_1 | EV-0084 | 0 | 121 passed in 11.87s | 12 | 7 | outside (short) | clean | `d7c7f4c56903ea00667780d4c6c6a244fb178adbb3be4596369f5dba9d0fae5e` |
| t_ten10_detector | EV-0085 | 0 | 4 passed in 13.58s | 1 | 6 | outside (short) | clean | `83e6ac0db7aa7f1c32e94a490c10cb8dfde08c852f9d700eb95b0dfede89e769` |
| t_ten10_mcp | EV-0086 | 0 | 5 passed, 1 warning in 1.64s | 1 | 11 | outside (short) | modified | `0eb8bd9bf9905a33c80dad60948a6a2747829bd4eeb74468512aebafbd7ae852` |
| tenant_x_0 | EV-0087 | 0 | 238 passed in 124.09s (0:02:04) | 17 | 9 | outside (short) | modified | `4c371a665c3193ae3e12bf2e548375372968ee09917780d23a7ece9e6d9f378f` |
| toolloop | EV-0088 | 0 | 31 passed, 1 warning in 1.57s | 1 | 10 | outside (short) | modified | `e6ca8c37f7d5c34043bb09155205a980f273cbcb57dd315a9881366ade94c088` |
| toolprov_0 | EV-0089 | 0 | 159 passed, 4 skipped in 15.04s | 29 | 6 | outside (short) | clean | `72a3c43cebab921a09ec4435cfd0f76c0cedaea5703fab2f3c1cc2e622d5272e` |
| toolprov_1 | EV-0090 | 0 | 192 passed in 11.96s | 33 | 7 | outside (short) | clean | `321acda3032ff94599ed336f4b5ee52ee6d62932b3c7dae91cea951e9ea78888` |
| x_acceptance_agent_os | EV-0091 | 0 | 18 passed, 10 warnings in 2.19s | 4 | 9 | outside (short) | modified | `ebab7f28a7cc08ba1173ab85b79c8609f181edb8c131e4a87bd8c8436244bbbb` |
| x_conformance_runtime | EV-0092 | 0 | 92 passed in 9.96s | 12 | 7 | outside (short) | clean | `3cce0110586b67978f7e6fa290893f58ae509b1a90b2d1ebd3a7fe1e94ae1911` |
| x_e2e_collaborative_work | EV-0093 | 0 | 3 passed in 0.43s | 1 | 6 | outside (short) | clean | `c8d9e65617e7cb6ef228b67266b783151a13a681ed98bc0b96b1e5e371cc3ee7` |
| x_e2e_rag | EV-0094 | 1 | 1 failed, 1 skipped in 5.72s | 2 | 9 | outside (short) | modified | `289125453c48f734b27245c5ecdd29fa811f54bf596d55237c54c907bfd284f4` |
| x_integration_applications | EV-0095 | 0 | 4 passed in 5.06s | 1 | 8 | outside (short) | modified | `cdcfa4cfd4ee102ab510cd131bab2293577b66afdd534065e7a8064eec011103` |
| x_integration_autonomous_work | EV-0096 | 0 | 7 passed, 17 skipped in 5.48s | 2 | 7 | outside (short) | clean | `68c20114bfac160699076c3ba919cdc690d350b1e8208eb87910854b41f126d5` |
| x_integration_core | EV-0097 | 0 | 2 skipped, 1 warning in 13.55s | 1 | 6 | outside (short) | clean | `feebb3744d44e991f9eab0d7efb1a3794d4916ca8d1273343406d17d5d962bf0` |
| x_integration_debug | EV-0098 | 0 | 4 passed, 1 warning in 6.20s | 2 | 10 | outside (short) | modified | `0755a66f624bb2edd820178b5533149538c8e21cd0ef46d0aa856eeea9a6dbbc` |
| x_integration_decision_system | EV-0099 | 0 | 3 passed, 1 skipped in 5.06s | 2 | 10 | outside (short) | modified | `990fd8c2ba2d54a247ae106990e0518fb60670120a64ac64f2c00c82848ca8d5` |
| x_integration_distributed | EV-0100 | 1 | 3 failed, 5 errors in 396.32s (0:06:36) | 2 | 7 | outside (short) | clean | `a01c09e7b399a68ef95bf8e152eae2b1ad83e20a2ac4b58bc2daf549841cb311` |
| x_integration_marketplace | EV-0101 | 0 | 23 passed in 8.19s | 2 | 6 | outside (short) | clean | `f2b3966fb44496346100c510d552ae3ab720d22959ab1a34f14c4cb069bb2b08` |
| x_integration_memory | EV-0102 | 0 | 3 passed, 15 skipped, 1 warning in 16.53s | 1 | 8 | outside (short) | modified | `ddec3b390902a389621b08f432a3715d04a001f10814496774a64ea4ac867bcb` |
| x_integration_platform_plugins | EV-0103 | 0 | 2 passed in 20.16s | 1 | 9 | outside (short) | modified | `904f4cca1802f58caa863a20ee29515d2c7e6645695b824c86e97ca3ad8057cb` |
| x_integration_platform_proofs | EV-0104 | 1 | 2 failed, 7 passed in 15.63s | 1 | 7 | outside (short) | clean | `68f066601c59860b552700b097fb9e826c6907a79e7598fe932b08798f76973a` |
| x_integration_providers | EV-0105 | 0 | 30 passed, 6 skipped in 0.57s | 3 | 6 | outside (short) | clean | `f021d62c378ff19837deffcf6eaf91eb5a810116d09c2f2d85e188f1524048e1` |
| x_integration_queueing | EV-0106 | 1 | 4 failed in 0.75s | 4 | 9 | outside (short) | modified | `cd4cc19ce92c4ccdae833355c30ac1f823cc8a5b420ff7e3467227d2d6e23104` |
| x_integration_rag | EV-0107 | 1 | 5 failed, 49 passed, 29 skipped, 3 errors in 101.83s (0:01:41) | 34 | 9 | outside (short) | clean | `741c695b4bcadb692f2837c0fe3d2af9e73c01871a3e7919a4fc8f72f8b64b2f` |
| x_integration_runtime | EV-0108 | 0 | 81 passed, 11 skipped, 3 warnings in 7.86s | 7 | 7 | outside (short) | clean | `0a926ab3e2a54f708fb09b84d26abdefe6ce32dd34b2b4d89fb37e310c88caa0` |
| x_qualification_ebh_6 | EV-0109 | 0 | 8 passed in 10.14s | 1 | 6 | outside (short) | clean | `0134c28f21eac000ec977fba823f12431417d125508c3a8cfd0bd6d8a2c40714` |
| x_qualification_enterprise_campaign | EV-0110 | 1 | 13 failed, 281 passed, 1 warning in 238.13s (0:03:58) | 28 | 11 | outside (short) | modified | `5c919e10a8a53276b9f1725d0de46fe34cfedbfd2ba1b33af1359bc67e8165ff` |
| x_qualification_existing_capability_configuration | EV-0111 | 0 | 58 passed in 0.87s | 1 | 10 | outside (short) | modified | `eadb0a268577d001093b020685b54aafad9a6e3d75b20d68dd45c287eaa67e7f` |
| x_qualification_external_contract_compatibility | EV-0112 | 0 | 27 passed in 0.56s | 1 | 7 | outside (short) | clean | `47ef480efb6dfc4468d0695807b627333947524599fbe60abdf48b38c2073486` |
| x_qualification_governance | EV-0113 | 0 | 73 passed in 102.12s (0:01:42) | 11 | 6 | outside (short) | clean | `c7709f30870a144acf10683ebe5ee217dddbf9abad1a9f78102d416c3c44ef1d` |
| x_qualification_memory_behavior | EV-0114 | 0 | 5 passed in 4.05s | 1 | 9 | outside (short) | modified | `0469f7436875d42b00153955a9fbeeb3cdb94ba3c4622617eed2ee8c110c1866` |
| x_unit_agents | EV-0115 | 0 | 14 passed in 2.86s | 2 | 11 | outside (short) | modified | `8a7d3cce07387460fa0ed5712f565ab036fa77a9e89acc83b791a54d2b29f121` |
| x_unit_applications | EV-0116 | 0 | 157 passed, 2 skipped, 1 warning in 138.06s (0:02:18) | 14 | 7 | outside (short) | clean | `91a1a63b3361e9577121e5b00e05ba5a80599b6a7c451f57d596f296a3a7c30a` |
| x_unit_architecture | EV-0117 | 0 | 31 passed in 22.72s | 2 | 6 | outside (short) | clean | `3e73092401a59c099b04f0078153158cb96a1a18c544e18de931e0c3254ba6fc` |
| x_unit_autonomous_work | EV-0118 | 0 | 40 passed in 5.46s | 5 | 10 | outside (short) | modified | `56fa7b95b665e8aceb834600d677f2239cabff4ff03d7ee8a468791d282c25de` |
| x_unit_campaign_b | EV-0119 | 0 | 5 passed in 0.37s | 1 | 11 | outside (short) | modified | `de163928d5727a32a1517ec94658728e5ffdfe1c31dec09560c4d9f82fdc2404` |
| x_unit_capability_catalog | EV-0120 | 0 | 9 passed in 3.41s | 1 | 7 | outside (short) | clean | `fc31b24defe3b516dad475f6153d6b40636a0566c9a95e878411e86b814a7e99` |
| x_unit_collaborative_work | EV-0121 | 0 | 24 passed in 0.97s | 1 | 6 | outside (short) | clean | `1170e4d6a9ef9871da6554868c038cf888bf943b6180d3296b19de1c8ac8fdbd` |
| x_unit_compat_x | EV-0122 | 0 | 10 passed in 3.20s | 1 | 10 | outside (short) | modified | `5a8e862e3e767eb747beff9f4864eb3fe9cb9c26bb9f748854d787741a4ecd3a` |
| x_unit_contracts | EV-0123 | 0 | 4 passed in 0.66s | 1 | 8 | outside (short) | modified | `bf2cda4ee5c7762fd86fcd0af3e02add1fcfed6a8d58619b097d429d99579fe2` |
| x_unit_core | EV-0124 | 0 | 29 passed in 2.16s | 1 | 7 | outside (short) | clean | `06909293472b12494884293a5148f50fbea393852dbe792e96bafd387c832f9c` |
| x_unit_debug | EV-0125 | 0 | 29 passed, 1 warning in 9.67s | 1 | 6 | outside (short) | clean | `aeb16b0e8f83c86314514220ba1065bfc1a042166ae1590f83ad662d2019b6e9` |
| x_unit_distributed | EV-0126 | 0 | 13 passed in 1.50s | 1 | 11 | outside (short) | modified | `ff1f5e4ba3561453fb48e7b8572263e9d8baee339d91b6a2a495abe828b4e203` |
| x_unit_experiments | EV-0127 | 0 | 2 passed in 0.34s | 1 | 9 | outside (short) | modified | `462a5208379d32a6075ace8f39c0d44cd8b8bbfb8cfccafc9a3a2a645e49a136` |
| x_unit_integrations | EV-0128 | 0 | 721 passed in 39.95s | 12 | 7 | outside (short) | clean | `08119d1fca98f7f26d4a48d28d529c6d5517414b2c39b0a1dd862397df21c5b9` |
| x_unit_llm_adapters | EV-0129 | 0 | 8 skipped in 7.47s | 3 | 6 | outside (short) | clean | `332c19b4437ce9d47b68712e6d02b150a7b64d44f5204761e18355ecd9103e83` |
| x_unit_model_inference | EV-0130 | 0 | 10 passed, 1 skipped in 2.30s | 4 | 10 | outside (short) | modified | `e2d2616d097934951d976cc7fc3da08cb16237474ba0c6734ed9e27a7cb5c9e0` |
| x_unit_platform_proofs | EV-0131 | 0 | 272 passed, 9 skipped in 219.58s (0:03:39) | 29 | 9 | outside (short) | modified | `be2ad40a20f72f138512562451cf434531d7df27257085a97174a7a43c9a6da8` |
| x_unit_queueing | EV-0132 | 0 | 88 passed in 12.30s | 3 | 7 | outside (short) | clean | `2d27a8cab0f4fefc73394ed2df0ce4b7035b814861cefb6478ae5f8ad807fb9f` |
| x_unit_rag | EV-0133 | 0 | 592 passed, 3 skipped in 181.83s (0:03:01) | 79 | 6 | outside (short) | clean | `571c8aa3b3b21445132092647bdba86d1bb0e0b1348f6604997f6622d61c2ce4` |
| x_unit_runtime | EV-0134 | 1 | 1 failed, 917 passed, 2 skipped, 1 warning in 95.41s (0:01:35) | 92 | 8 | outside (short) | clean | `97cbcdc4da73ea19ac78a9fdc13131e7bbc41e8629d5711ef59548343c34229e` |
| x_unit_scripts | EV-0135 | 0 | 4 passed in 24.61s | 1 | 10 | outside (short) | modified | `edc5ef86392084473783bd349119e7dcb15b5aacb680ecec6372888a912cb537` |
| x_unit_skills | EV-0136 | 0 | 47 passed in 6.01s | 2 | 7 | outside (short) | clean | `406a415fcc5cdf1f9ef6ec74891900217892258c3c1514104f32a5e162694a81` |
| x_unit_test_dep1_dependency_foundation.py | EV-0137 | 0 | 6 passed in 26.99s | 1 | 6 | outside (short) | clean | `c16ca8e2fb89cb6cb0969ca30b17eb459c0edb4fef6b05b391dd3666af1d02f5` |
| x_unit_tools | EV-0138 | 0 | 5 passed in 0.54s | 1 | 8 | outside (short) | modified | `99f66fdcd2080f98742370fb55a7acebda512f3836f1089c8c649c2439d5c91c` |

## 6. Diagnostic, proof and dependency runs

Only the named nodes ran. A first red stays recorded in section 8 beside its re-run.

| run | nodes | environment | exit | result | JUnit sha256 |
| --- | --- | --- | --- | --- | --- |
| evolb4_diag3 | three ra_b4_01 nodes, long basetemp (diagnostic) | initial | 1 | 0 passed, 3 failed, 0 errors, 0 skipped | `b668738435b1b8e8ef1a311ede899b8195e6f89603f33e81eb37afbcdf7d0327` |
| evolb4_diag3_short | three ra_b4_01 nodes, short basetemp | initial | 0 | 3 passed, 0 failed, 0 errors, 0 skipped | `70c32e0aa1b82b1cd36d273ec84a8597240e6a1a3293f2550770a61fed873131` |
| evolb4_diag_w402_short | three w402_01 nodes, short basetemp | initial | 0 | 3 passed, 0 failed, 0 errors, 0 skipped | `0e840093f1834c11279a9313e3406b6ba38dff4d3e97fd7e8dbaad4872a0ebcc` |
| eder_2_diag_inside | two eder_2 nodes, basetemp inside the worktree | initial | 0 | 2 passed, 0 failed, 0 errors, 0 skipped | `c85f60a9378603bf4d4991c46de2b7e94973e38df565d9a6720deca325cce2ad` |
| proof_state_x | two state_x nodes, restored tree | initial | 0 | 2 passed, 0 failed, 0 errors, 0 skipped | `506fd7e27ef398535c4fd65d99253b2a2c2d4dd2540e0dc6e190f10de674a571` |
| proof_indent | one pdcx_1 node, basetemp inside the worktree | initial | 0 | 1 passed, 0 failed, 0 errors, 0 skipped | `4d8ede69b2339ef3196ce7d656d1919680b25387859eaf5784ad5f338eed1177` |
| depfix_1 | 51 missing-dependency nodes under tests/unit and tests/integration | workflow extras | 1 | 50 passed, 1 failed, 0 errors, 0 skipped | `e06e92369e5160cf625d823a1735a783711cd4ce6d26838c51fe0dd86689e159` |
| depfix_2 | 14 missing-dependency nodes under tests/qualification | workflow extras | 0 | 14 passed, 0 failed, 0 errors, 0 skipped | `554747310a05bfcaae6be1fadecb0f13d822eb4dda149a11fd1aa310a6a82180` |

- `evolb4_diag_path.log`: a read-only probe on the clone left by `evolb4_diag3`. The preflight's `git show <sha>:<path>` exits 128 with `Filename too long` (clone path plus revision spec = 261 characters) and exits 0 with `-c core.longpaths=true`. The probe covered the LF clone only.

## 7. Red nodes by scope

Later classification runs for reds without a known-red row: see the addendum at the end.

| scope | red nodes | cause key | register row | basis |
| --- | --- | --- | --- | --- |
| eder_2 | 2 | CK-BASETEMP | no register row | proven by eder_2_diag_inside |
| evolb4_2 | 6 | CK-PATHLEN | no register row | proven by evolb4_diag3_short and evolb4_diag_w402_short (all six pass on a short path); git error text probed on the LF clone only (evolb4_diag_path.log) |
| llmad_0 | 44 | CK-DEPS | no register row | proven by depfix_1 / depfix_2 (nodes pass with the workflow extras) |
| llmad_0 | 4 | CK-NOEXTRA | no register row | failure text names the module; not installable under the workflow extras; not re-run |
| llmad_1 | 4 | CK-DEPS | no register row | proven by depfix_1 / depfix_2 (nodes pass with the workflow extras) |
| pdcx_1 | 1 | CK-BASETEMP | no register row | proven by proof_indent |
| pdcx_1 | 4 | CK-DEPS | no register row | proven by depfix_1 / depfix_2 (nodes pass with the workflow extras) |
| pdcx_2 | 6 | CK-DEPS | no register row | proven by depfix_1 / depfix_2 (nodes pass with the workflow extras) |
| pdcx_3 | 4 | CK-DEPS | no register row | proven by depfix_1 / depfix_2 (nodes pass with the workflow extras) |
| pdcx_3 | 16 | CK-NOEXTRA | no register row | failure text names the module; not installable under the workflow extras; not re-run |
| state_x_2 | 1 | CK-TREE | no register row | proven by proof_state_x and tree_modification.diff |
| state_x_3 | 1 | CK-TREE | no register row | proven by proof_state_x and tree_modification.diff |
| x_e2e_rag | 1 | CK-E2E-RAG | KR-56 | inferred from the failure text; not re-run |
| x_integration_distributed | 8 | CK-SVC-REDIS | KR-54 | inferred from the failure text; not re-run |
| x_integration_platform_proofs | 2 | CK-DEPS | no register row | proven by depfix_1 / depfix_2 (nodes pass with the workflow extras) |
| x_integration_queueing | 4 | CK-NOEXTRA | KR-53 | failure text names the module; not installable under the workflow extras; not re-run |
| x_integration_rag | 3 | CK-EMBED | KR-56 | inferred from the failure text; not re-run |
| x_integration_rag | 5 | CK-SVC-QDRANT | KR-52 | inferred from the failure text; not re-run |
| x_qualification_enterprise_campaign | 2 | CK-ECS-ANCHOR | no register row | inferred from the failure text; not re-run |
| x_qualification_enterprise_campaign | 3 | CK-ECS-DELTA | KR-47 | inferred from the failure text; not re-run |
| x_qualification_enterprise_campaign | 1 | CK-ECS-DOSSIER | KR-49 | inferred from the failure text; not re-run |
| x_qualification_enterprise_campaign | 1 | CK-ECS-LADDER | KR-48 | inferred from the failure text; not re-run |
| x_qualification_enterprise_campaign | 1 | CK-ECS-PIN | KR-51 | inferred from the failure text; not re-run |
| x_qualification_enterprise_campaign | 5 | CK-ECS-REGISTER | KR-50 | inferred from the failure text; not re-run |
| x_unit_runtime | 1 | CK-DEPS, then CK-SVC-POSTGRES | KR-55 | first red: psycopg missing; re-run red (depfix_1): connection timeout localhost:5434 |

### Cause keys

All at SHA `9d91c8120c83b6de36e1d7f164f78e351ee97002`, environment of section 2.

- **CK-PATHLEN**: Windows path length: fixture clones do not inherit `core.longpaths`; `git show <sha>:<path>` fails (`Filename too long`), reported by the preflight as "scope baseline unavailable".
- **CK-BASETEMP**: `ValueError: ... is not in the subpath of ...`: the test needs its temporary directory inside the repository; this package's short basetemp was outside it.
- **CK-TREE**: `AssertionError` naming `platform_proofs/scenarios/ai_incident_investigation/output/domain_result.json`: tree modified by a sibling run (section 4).
- **CK-DEPS**: A module or extra was missing from the lane environment (`ollama`, `langchain_ollama`, `psycopg`). The first lane environment lacked these extras, which the workflow installs; the nodes had no valid result until the re-run.
- **CK-NOEXTRA**: A module is missing (`google.genai`, `cohere`, `mistralai`, `confluent_kafka`, `pika`). Red here and not installable under the workflow's own extras set: `unit-tests.yml` lines 481-483 and `llm-adapters-guard.yml` line 32 install none of them. `llm-network-smoke.yml` installs `llm-all` for `test_network_smoke.py` only. No workflow file names `tests/qualification/pdc_x`.
- **CK-SVC-REDIS**: `redis.exceptions.ConnectionError`, `localhost:6379`: no Redis service.
- **CK-SVC-QDRANT**: `IntegrationDependencyError: qdrant get_collection failed`: inferred as no Qdrant service.
- **CK-SVC-POSTGRES**: `psycopg.errors.ConnectionTimeout`, `localhost:5434`: no PostgreSQL service.
- **CK-EMBED**: `RuntimeError: Embedding failed after retries`. The server state was not checked here.
- **CK-E2E-RAG**: `assert []` at `tests/e2e/rag/test_rag_full_runtime_e2e.py:74`; the log names `langchain_community`, which the workflow extras set does not include.
- **CK-ECS-ANCHOR**: `SystemExit: anchor check failed: refresh anchor moved: applications/lab_application/serving/fastapi_router.py:23`.
- **CK-ECS-DELTA**: Recomputed surface delta differs from the committed file.
- **CK-ECS-LADDER**: Owner quote does not resolve in the specification at line 1004.
- **CK-ECS-DOSSIER**: Committed dossier differs from builder output.
- **CK-ECS-REGISTER**: `RegisterError: enumeration rule ... cited by no row` and a drifted quote citation.
- **CK-ECS-PIN**: Qualification revision `20ce093db8` does not match HEAD under the metadata-only rule.

### KR-54 as written in the register

- `red_class`: "PENDING-ENV"; `disposition`: "ENV"; `env_proof`: "PENDING".
- `how_to_prove_env`: "Run the two files against a native Redis server on localhost:6379; all 8 pass proves ENV. Proof route: the OD-AF-45 workflow run (service containers on the GitHub runner, no secrets)."
- `pending_reason`: "No proving run yet. Route (OD-AF-45 ruling 2): one GitHub workflow run after M3 with the service in a container on the runner, without secrets; the Operator merges the workflow file. Not proven until that run passes the nodes."

## 8. Red nodes

Register = the rows of `known_red_register.v1.json` (sha256 `fe81c935ddb82303ce33b4869f042dbd3573c2c33c84216acd830304a84d3373`) whose `nodes` list this exact node id. Signatures and frames: `red_nodes.tsv`.

| scope | node | outcome | cause key | register | re-run |
| --- | --- | --- | --- | --- | --- |
| eder_2 | `tests/unit/qualification/test_run_campaign_b_w2_alpha.py::test_evidence_paths_separate_by_execution_context` | failure | CK-BASETEMP | no register row | passed in eder_2_diag_inside |
| eder_2 | `tests/unit/qualification/test_run_campaign_b_w2_alpha.py::test_evidence_persisted_and_digests` | failure | CK-BASETEMP | no register row | passed in eder_2_diag_inside |
| evolb4_2 | `tests/unit/qualification/test_evol_x_closure_preflight_b4.py::test_ra_b4_01_clean_crlf_checkout_with_text_attribute_passes` | failure | CK-PATHLEN | no register row | passed in evolb4_diag3_short |
| evolb4_2 | `tests/unit/qualification/test_evol_x_closure_preflight_b4.py::test_ra_b4_01_clean_crlf_checkout_without_attribute_passes_via_blob_contract` | failure | CK-PATHLEN | no register row | passed in evolb4_diag3_short |
| evolb4_2 | `tests/unit/qualification/test_evol_x_closure_preflight_b4.py::test_ra_b4_01_clean_lf_checkout_passes` | failure | CK-PATHLEN | no register row | passed in evolb4_diag3_short |
| evolb4_2 | `tests/unit/qualification/test_evol_x_closure_preflight_b4.py::test_w402_01_fresh_clones_with_every_autocrlf_setting_are_clean[false]` | failure | CK-PATHLEN | no register row | passed in evolb4_diag_w402_short |
| evolb4_2 | `tests/unit/qualification/test_evol_x_closure_preflight_b4.py::test_w402_01_fresh_clones_with_every_autocrlf_setting_are_clean[input]` | failure | CK-PATHLEN | no register row | passed in evolb4_diag_w402_short |
| evolb4_2 | `tests/unit/qualification/test_evol_x_closure_preflight_b4.py::test_w402_01_fresh_clones_with_every_autocrlf_setting_are_clean[true]` | failure | CK-PATHLEN | no register row | passed in evolb4_diag_w402_short |
| llmad_0 | `tests/unit/llm_adapters/test_builtin_conformance.py::test_builtin_provider_conformance[cohere_native]` | failure | CK-NOEXTRA | no register row | not re-run |
| llmad_0 | `tests/unit/llm_adapters/test_builtin_conformance.py::test_builtin_provider_conformance[gemini]` | failure | CK-NOEXTRA | no register row | not re-run |
| llmad_0 | `tests/unit/llm_adapters/test_builtin_conformance.py::test_builtin_provider_conformance[mistral]` | failure | CK-NOEXTRA | no register row | not re-run |
| llmad_0 | `tests/unit/llm_adapters/test_builtin_conformance.py::test_builtin_provider_conformance[vertex_gemini]` | failure | CK-NOEXTRA | no register row | not re-run |
| llmad_0 | `tests/unit/llm_adapters/test_native_ollama_adapter.py::test_side_by_side_plain_request_harness_normalizes_both_adapters` | failure | CK-DEPS | no register row | passed in depfix_1 |
| llmad_0 | `tests/unit/llm_adapters/test_native_ollama_adapter.py::test_side_by_side_stream_harness_compares_event_kinds_and_order` | failure | CK-DEPS | no register row | passed in depfix_1 |
| llmad_0 | `tests/unit/llm_adapters/test_ollama_structured_output.py::test_adapter_passes_projected_dictionary_schema` | error | CK-DEPS | no register row | passed in depfix_1 |
| llmad_0 | `tests/unit/llm_adapters/test_ollama_structured_output.py::test_broader_generation_schema_payload_still_fails_model_validation` | error | CK-DEPS | no register row | passed in depfix_1 |
| llmad_0 | `tests/unit/llm_adapters/test_ollama_structured_output.py::test_dictionary_is_revalidated` | error | CK-DEPS | no register row | passed in depfix_1 |
| llmad_0 | `tests/unit/llm_adapters/test_ollama_structured_output.py::test_failure_usage_lifecycle` | error | CK-DEPS | no register row | passed in depfix_1 |
| llmad_0 | `tests/unit/llm_adapters/test_ollama_structured_output.py::test_generation_options_preserved` | error | CK-DEPS | no register row | passed in depfix_1 |
| llmad_0 | `tests/unit/llm_adapters/test_ollama_structured_output.py::test_invalid_parsed_dictionary_fails_closed` | error | CK-DEPS | no register row | passed in depfix_1 |
| llmad_0 | `tests/unit/llm_adapters/test_ollama_structured_output.py::test_missing_parsed_result_fails` | error | CK-DEPS | no register row | passed in depfix_1 |
| llmad_0 | `tests/unit/llm_adapters/test_ollama_structured_output.py::test_native_json_schema_method_selected` | error | CK-DEPS | no register row | passed in depfix_1 |
| llmad_0 | `tests/unit/llm_adapters/test_ollama_structured_output.py::test_no_legacy_json_extraction` | error | CK-DEPS | no register row | passed in depfix_1 |
| llmad_0 | `tests/unit/llm_adapters/test_ollama_structured_output.py::test_original_messages_only_no_synthetic_schema` | error | CK-DEPS | no register row | passed in depfix_1 |
| llmad_0 | `tests/unit/llm_adapters/test_ollama_structured_output.py::test_parsing_error_propagates` | error | CK-DEPS | no register row | passed in depfix_1 |
| llmad_0 | `tests/unit/llm_adapters/test_ollama_structured_output.py::test_successful_pydantic_result` | error | CK-DEPS | no register row | passed in depfix_1 |
| llmad_0 | `tests/unit/llm_adapters/test_ollama_tool_calling.py::test_accepted_tool_choice_reaches_native_binding[None]` | error | CK-DEPS | no register row | passed in depfix_1 |
| llmad_0 | `tests/unit/llm_adapters/test_ollama_tool_calling.py::test_accepted_tool_choice_reaches_native_binding[auto]` | error | CK-DEPS | no register row | passed in depfix_1 |
| llmad_0 | `tests/unit/llm_adapters/test_ollama_tool_calling.py::test_accepted_tool_choice_reaches_native_binding[required]` | error | CK-DEPS | no register row | passed in depfix_1 |
| llmad_0 | `tests/unit/llm_adapters/test_ollama_tool_calling.py::test_assistant_langchain_style_tool_calls_convert` | error | CK-DEPS | no register row | passed in depfix_1 |
| llmad_0 | `tests/unit/llm_adapters/test_ollama_tool_calling.py::test_assistant_openai_style_tool_calls_convert_to_ai_message` | error | CK-DEPS | no register row | passed in depfix_1 |
| llmad_0 | `tests/unit/llm_adapters/test_ollama_tool_calling.py::test_capabilities_with_tools_enable_support` | failure | CK-DEPS | no register row | passed in depfix_1 |
| llmad_0 | `tests/unit/llm_adapters/test_ollama_tool_calling.py::test_capabilities_without_tools_disable_support` | failure | CK-DEPS | no register row | passed in depfix_1 |
| llmad_0 | `tests/unit/llm_adapters/test_ollama_tool_calling.py::test_capability_resolution_cached` | failure | CK-DEPS | no register row | passed in depfix_1 |
| llmad_0 | `tests/unit/llm_adapters/test_ollama_tool_calling.py::test_empty_content_with_tool_calls_valid` | error | CK-DEPS | no register row | passed in depfix_1 |
| llmad_0 | `tests/unit/llm_adapters/test_ollama_tool_calling.py::test_generate_structured_not_called_from_tools_method` | error | CK-DEPS | no register row | passed in depfix_1 |
| llmad_0 | `tests/unit/llm_adapters/test_ollama_tool_calling.py::test_generate_with_tools_rejects_unsupported_model` | failure | CK-DEPS | no register row | passed in depfix_1 |
| llmad_0 | `tests/unit/llm_adapters/test_ollama_tool_calling.py::test_injected_resolver_avoids_network` | failure | CK-DEPS | no register row | passed in depfix_1 |
| llmad_0 | `tests/unit/llm_adapters/test_ollama_tool_calling.py::test_invalid_tool_calls_raise_stable_error` | error | CK-DEPS | no register row | passed in depfix_1 |
| llmad_0 | `tests/unit/llm_adapters/test_ollama_tool_calling.py::test_malformed_internal_arguments_rejected` | error | CK-DEPS | no register row | passed in depfix_1 |
| llmad_0 | `tests/unit/llm_adapters/test_ollama_tool_calling.py::test_missing_tool_call_id_raises` | error | CK-DEPS | no register row | passed in depfix_1 |
| llmad_0 | `tests/unit/llm_adapters/test_ollama_tool_calling.py::test_multiple_tool_calls_preserve_order` | error | CK-DEPS | no register row | passed in depfix_1 |
| llmad_0 | `tests/unit/llm_adapters/test_ollama_tool_calling.py::test_native_binding_receives_schema_and_options` | error | CK-DEPS | no register row | passed in depfix_1 |
| llmad_0 | `tests/unit/llm_adapters/test_ollama_tool_calling.py::test_no_tool_call_returns_completed` | error | CK-DEPS | no register row | passed in depfix_1 |
| llmad_0 | `tests/unit/llm_adapters/test_ollama_tool_calling.py::test_ordinary_message_conversion_unchanged` | error | CK-DEPS | no register row | passed in depfix_1 |
| llmad_0 | `tests/unit/llm_adapters/test_ollama_tool_calling.py::test_provider_and_model_populated` | error | CK-DEPS | no register row | passed in depfix_1 |
| llmad_0 | `tests/unit/llm_adapters/test_ollama_tool_calling.py::test_refresh_performs_new_resolution` | failure | CK-DEPS | no register row | passed in depfix_1 |
| llmad_0 | `tests/unit/llm_adapters/test_ollama_tool_calling.py::test_supports_tools_and_structured_output` | error | CK-DEPS | no register row | passed in depfix_1 |
| llmad_0 | `tests/unit/llm_adapters/test_ollama_tool_calling.py::test_tool_result_converts_to_tool_message` | error | CK-DEPS | no register row | passed in depfix_1 |
| llmad_0 | `tests/unit/llm_adapters/test_ollama_tool_calling.py::test_typed_tool_call_result` | error | CK-DEPS | no register row | passed in depfix_1 |
| llmad_0 | `tests/unit/llm_adapters/test_ollama_tool_calling.py::test_unicode_arguments_preserved` | error | CK-DEPS | no register row | passed in depfix_1 |
| llmad_0 | `tests/unit/llm_adapters/test_ollama_tool_calling.py::test_unresolved_capabilities_fail_closed` | failure | CK-DEPS | no register row | passed in depfix_1 |
| llmad_0 | `tests/unit/llm_adapters/test_ollama_tool_calling.py::test_unsupported_tool_choice_rejects_before_provider[lookup]` | error | CK-DEPS | no register row | passed in depfix_1 |
| llmad_0 | `tests/unit/llm_adapters/test_ollama_tool_calling.py::test_unsupported_tool_choice_rejects_before_provider[none]` | error | CK-DEPS | no register row | passed in depfix_1 |
| llmad_0 | `tests/unit/llm_adapters/test_ollama_tool_calling.py::test_unsupported_tool_choice_rejects_before_provider[tool_choice1]` | error | CK-DEPS | no register row | passed in depfix_1 |
| llmad_0 | `tests/unit/llm_adapters/test_ollama_tool_calling.py::test_usage_tracking_registers_run_id` | error | CK-DEPS | no register row | passed in depfix_1 |
| llmad_1 | `tests/unit/llm_adapters/test_fixture_strict_adapter_parity.py::test_atomic_planner_accepts_strict_capable_fixture` | failure | CK-DEPS | no register row | passed in depfix_1 |
| llmad_1 | `tests/unit/llm_adapters/test_fixture_strict_adapter_parity.py::test_fixture_adapter_accepts_valid_arguments` | failure | CK-DEPS | no register row | passed in depfix_1 |
| llmad_1 | `tests/unit/llm_adapters/test_fixture_strict_adapter_parity.py::test_fixture_adapter_rejects_invalid_arguments` | failure | CK-DEPS | no register row | passed in depfix_1 |
| llmad_1 | `tests/unit/llm_adapters/test_fixture_strict_adapter_parity.py::test_non_strict_adapter_fails_closed_before_dispatch` | failure | CK-DEPS | no register row | passed in depfix_1 |
| pdcx_1 | `tests/qualification/pdc_x/d2_repair/test_d2r_test_tree_syntax_gate.py::test_f_d2_09_the_gate_detects_an_indentation_error` | failure | CK-BASETEMP | no register row | passed in proof_indent |
| pdcx_1 | `tests/qualification/pdc_x/d3/test_d3_f08_langchain_ollama_stream.py::test_error_after_partial_output_is_raised_and_the_call_is_not_reissued` | failure | CK-DEPS | no register row | passed in depfix_2 |
| pdcx_1 | `tests/qualification/pdc_x/d3/test_d3_f08_langchain_ollama_stream.py::test_failure_before_any_chunk_falls_back_to_one_buffered_call` | failure | CK-DEPS | no register row | passed in depfix_2 |
| pdcx_1 | `tests/qualification/pdc_x/d3/test_d3_f08_langchain_ollama_stream.py::test_persistent_stream_failure_with_retry_budget_raises_and_is_not_reissued_buffered` | failure | CK-DEPS | no register row | passed in depfix_2 |
| pdcx_1 | `tests/qualification/pdc_x/d3/test_d3_f08_langchain_ollama_stream.py::test_policy_denial_is_not_swallowed_by_the_buffered_fallback` | failure | CK-DEPS | no register row | passed in depfix_2 |
| pdcx_2 | `tests/qualification/pdc_x/d3/test_d3_f01_stream_guard.py::test_stream_messages_consults_the_tenant_quota[langchain-ollama]` | failure | CK-DEPS | no register row | passed in depfix_2 |
| pdcx_2 | `tests/qualification/pdc_x/d3/test_d3_f01_stream_guard.py::test_stream_messages_is_denied_by_the_protected_work_guard_before_the_sdk[langchain-ollama]` | failure | CK-DEPS | no register row | passed in depfix_2 |
| pdcx_2 | `tests/qualification/pdc_x/d3/test_d3_f01_stream_guard.py::test_stream_messages_registers_and_closes_the_stream_transport[langchain-ollama]` | failure | CK-DEPS | no register row | passed in depfix_2 |
| pdcx_2 | `tests/qualification/pdc_x/d3/test_d3_f01_stream_guard.py::test_stream_messages_releases_the_permit_when_the_consumer_closes_early[langchain-ollama]` | failure | CK-DEPS | no register row | passed in depfix_2 |
| pdcx_2 | `tests/qualification/pdc_x/d3/test_d3_f01_stream_guard.py::test_stream_messages_releases_the_permit_when_the_sdk_stream_fails_mid_way[langchain-ollama]` | failure | CK-DEPS | no register row | passed in depfix_2 |
| pdcx_2 | `tests/qualification/pdc_x/d3/test_d3_f01_stream_guard.py::test_stream_messages_releases_the_provider_permit_exactly_once[langchain-ollama]` | failure | CK-DEPS | no register row | passed in depfix_2 |
| pdcx_3 | `tests/qualification/pdc_x/d3/test_d3_f02_refusal_paths.py::test_gemini_prompt_block_is_a_content_filter_not_an_empty_success` | failure | CK-NOEXTRA | no register row | not re-run |
| pdcx_3 | `tests/qualification/pdc_x/d3/test_d3_f02_refusal_paths.py::test_provider_stop_signal_reaches_the_response[cohere/generate_messages:content_filter]` | failure | CK-NOEXTRA | no register row | not re-run |
| pdcx_3 | `tests/qualification/pdc_x/d3/test_d3_f02_refusal_paths.py::test_provider_stop_signal_reaches_the_response[cohere/generate_messages:length]` | failure | CK-NOEXTRA | no register row | not re-run |
| pdcx_3 | `tests/qualification/pdc_x/d3/test_d3_f02_refusal_paths.py::test_provider_stop_signal_reaches_the_response[cohere/generate_messages:normal]` | failure | CK-NOEXTRA | no register row | not re-run |
| pdcx_3 | `tests/qualification/pdc_x/d3/test_d3_f02_refusal_paths.py::test_provider_stop_signal_reaches_the_response[cohere/stream_messages:content_filter]` | failure | CK-NOEXTRA | no register row | not re-run |
| pdcx_3 | `tests/qualification/pdc_x/d3/test_d3_f02_refusal_paths.py::test_provider_stop_signal_reaches_the_response[cohere/stream_messages:length]` | failure | CK-NOEXTRA | no register row | not re-run |
| pdcx_3 | `tests/qualification/pdc_x/d3/test_d3_f02_refusal_paths.py::test_provider_stop_signal_reaches_the_response[cohere/stream_messages:normal]` | failure | CK-NOEXTRA | no register row | not re-run |
| pdcx_3 | `tests/qualification/pdc_x/d3/test_d3_f02_refusal_paths.py::test_provider_stop_signal_reaches_the_response[gemini/generate_messages:content_filter]` | failure | CK-NOEXTRA | no register row | not re-run |
| pdcx_3 | `tests/qualification/pdc_x/d3/test_d3_f02_refusal_paths.py::test_provider_stop_signal_reaches_the_response[gemini/generate_messages:length]` | failure | CK-NOEXTRA | no register row | not re-run |
| pdcx_3 | `tests/qualification/pdc_x/d3/test_d3_f02_refusal_paths.py::test_provider_stop_signal_reaches_the_response[gemini/generate_messages:normal]` | failure | CK-NOEXTRA | no register row | not re-run |
| pdcx_3 | `tests/qualification/pdc_x/d3/test_d3_f02_refusal_paths.py::test_provider_stop_signal_reaches_the_response[gemini/stream_messages:content_filter]` | failure | CK-NOEXTRA | no register row | not re-run |
| pdcx_3 | `tests/qualification/pdc_x/d3/test_d3_f02_refusal_paths.py::test_provider_stop_signal_reaches_the_response[gemini/stream_messages:length]` | failure | CK-NOEXTRA | no register row | not re-run |
| pdcx_3 | `tests/qualification/pdc_x/d3/test_d3_f02_refusal_paths.py::test_provider_stop_signal_reaches_the_response[gemini/stream_messages:normal]` | failure | CK-NOEXTRA | no register row | not re-run |
| pdcx_3 | `tests/qualification/pdc_x/d3/test_d3_f02_refusal_paths.py::test_provider_stop_signal_reaches_the_response[langchain-ollama/generate_messages:length]` | failure | CK-DEPS | no register row | passed in depfix_2 |
| pdcx_3 | `tests/qualification/pdc_x/d3/test_d3_f02_refusal_paths.py::test_provider_stop_signal_reaches_the_response[langchain-ollama/generate_messages:normal]` | failure | CK-DEPS | no register row | passed in depfix_2 |
| pdcx_3 | `tests/qualification/pdc_x/d3/test_d3_f02_refusal_paths.py::test_provider_stop_signal_reaches_the_response[langchain-ollama/stream_messages:length]` | failure | CK-DEPS | no register row | passed in depfix_2 |
| pdcx_3 | `tests/qualification/pdc_x/d3/test_d3_f02_refusal_paths.py::test_provider_stop_signal_reaches_the_response[langchain-ollama/stream_messages:normal]` | failure | CK-DEPS | no register row | passed in depfix_2 |
| pdcx_3 | `tests/qualification/pdc_x/d3/test_d3_f02_refusal_paths.py::test_provider_stop_signal_reaches_the_response[mistral/stream_messages:content_filter]` | failure | CK-NOEXTRA | no register row | not re-run |
| pdcx_3 | `tests/qualification/pdc_x/d3/test_d3_f02_refusal_paths.py::test_provider_stop_signal_reaches_the_response[mistral/stream_messages:length]` | failure | CK-NOEXTRA | no register row | not re-run |
| pdcx_3 | `tests/qualification/pdc_x/d3/test_d3_f02_refusal_paths.py::test_provider_stop_signal_reaches_the_response[mistral/stream_messages:normal]` | failure | CK-NOEXTRA | no register row | not re-run |
| state_x_2 | `tests/qualification/state_x/test_state_x_p0_baseline.py::test_sx_p0_q24_no_production_file_changed_since_audited_head` | failure | CK-TREE | no register row | passed in proof_state_x |
| state_x_3 | `tests/qualification/state_x/test_state_x_final_parent.py::test_sxf_q31_production_delta_qualification_only` | failure | CK-TREE | no register row | passed in proof_state_x |
| x_e2e_rag | `tests/e2e/rag/test_rag_full_runtime_e2e.py::test_rag_full_runtime_e2e` | failure | CK-E2E-RAG | KR-56 | not re-run |
| x_integration_distributed | `tests/integration/distributed/test_redis_idempotency_store.py::test_duplicate_started_fails` | failure | CK-SVC-REDIS | KR-54 | not re-run |
| x_integration_distributed | `tests/integration/distributed/test_redis_idempotency_store.py::test_full_ledger_flow` | failure | CK-SVC-REDIS | KR-54 | not re-run |
| x_integration_distributed | `tests/integration/distributed/test_redis_idempotency_store.py::test_invalid_transition_fails` | failure | CK-SVC-REDIS | KR-54 | not re-run |
| x_integration_distributed | `tests/integration/distributed/test_redis_kv_store.py::test_compare_and_set_fails_when_expected_does_not_match` | error | CK-SVC-REDIS | KR-54 | not re-run |
| x_integration_distributed | `tests/integration/distributed/test_redis_kv_store.py::test_compare_and_set_fails_when_key_exists_and_expected_none` | error | CK-SVC-REDIS | KR-54 | not re-run |
| x_integration_distributed | `tests/integration/distributed/test_redis_kv_store.py::test_compare_and_set_succeeds_when_expected_matches` | error | CK-SVC-REDIS | KR-54 | not re-run |
| x_integration_distributed | `tests/integration/distributed/test_redis_kv_store.py::test_compare_and_set_when_key_does_not_exist_and_expected_none` | error | CK-SVC-REDIS | KR-54 | not re-run |
| x_integration_distributed | `tests/integration/distributed/test_redis_kv_store.py::test_compare_and_set_with_ttl` | error | CK-SVC-REDIS | KR-54 | not re-run |
| x_integration_platform_proofs | `tests/integration/platform_proofs/test_ai_incident_investigation_agent_platform_e2e.py::test_ai_incident_investigator_executes_from_canonical_active_revision` | failure | CK-DEPS | no register row | passed in depfix_1 |
| x_integration_platform_proofs | `tests/integration/platform_proofs/test_ai_incident_investigation_agent_platform_e2e.py::test_lab_authoring_runtime_remains_independent` | failure | CK-DEPS | no register row | passed in depfix_1 |
| x_integration_queueing | `tests/integration/queueing/providers/test_kafka_transport_roundtrip.py::test_kafka_transport_roundtrip` | failure | CK-NOEXTRA | KR-53 | not re-run |
| x_integration_queueing | `tests/integration/queueing/providers/test_kafka_worker_integration.py::test_kafka_worker_end_to_end` | failure | CK-NOEXTRA | KR-53 | not re-run |
| x_integration_queueing | `tests/integration/queueing/providers/test_rabbitmq_transport_roundtrip.py::test_rabbitmq_transport_roundtrip` | failure | CK-NOEXTRA | KR-53 | not re-run |
| x_integration_queueing | `tests/integration/queueing/providers/test_rabbitmq_worker_integration.py::test_rabbitmq_worker_end_to_end` | failure | CK-NOEXTRA | KR-53 | not re-run |
| x_integration_rag | `tests/integration/rag/embedding/test_ollama_embedding_pipeline_integration.py::test_ollama_embedding_documents` | failure | CK-EMBED | KR-56 | not re-run |
| x_integration_rag | `tests/integration/rag/rerankers/test_embedding_cosine_reranker.py::test_embedding_cosine_reranker_basic` | failure | CK-EMBED | KR-56 | not re-run |
| x_integration_rag | `tests/integration/rag/rerankers/test_embedding_cosine_reranker.py::test_embedding_cosine_reranker_limit` | failure | CK-EMBED | KR-56 | not re-run |
| x_integration_rag | `tests/integration/rag/vectorstore/test_vectorstore_real_backends.py::test_full_lifecycle[qdrant]` | error | CK-SVC-QDRANT | KR-52 | not re-run |
| x_integration_rag | `tests/integration/rag/vectorstore/test_vectorstore_real_backends.py::test_metadata_filter[qdrant]` | error | CK-SVC-QDRANT | KR-52 | not re-run |
| x_integration_rag | `tests/integration/rag/vectorstore/test_vectorstore_real_backends.py::test_prod_slo_soak_gate[qdrant]` | failure | CK-SVC-QDRANT | KR-52 | not re-run |
| x_integration_rag | `tests/integration/rag/vectorstore/test_vectorstore_real_backends.py::test_source_replacement_and_scope_negative_gate[qdrant]` | error | CK-SVC-QDRANT | KR-52 | not re-run |
| x_integration_rag | `tests/integration/rag/vectorstore/test_vectorstore_real_backends.py::test_tenant_isolation_qdrant_live` | failure | CK-SVC-QDRANT | KR-52 | not re-run |
| x_qualification_enterprise_campaign | `tests/qualification/enterprise_campaign/s5_27/test_ecs_s5_27_campaign_b_closure.py::test_builder_check_is_green` | failure | CK-ECS-ANCHOR | no register row | not re-run |
| x_qualification_enterprise_campaign | `tests/qualification/enterprise_campaign/s5_27/test_ecs_s5_27_campaign_b_closure.py::test_committed_output_equals_rebuild` | failure | CK-ECS-ANCHOR | no register row | not re-run |
| x_qualification_enterprise_campaign | `tests/qualification/enterprise_campaign/s5_30/test_ecs_s5_30_surface_classification.py::test_check_reproduces_the_whole_file` | failure | CK-ECS-DELTA | KR-47 | not re-run |
| x_qualification_enterprise_campaign | `tests/qualification/enterprise_campaign/s5_30/test_ecs_s5_30_surface_classification.py::test_delta_of_a_single_surface_is_recomputed_exactly[GOV-X]` | failure | CK-ECS-DELTA | KR-47 | not re-run |
| x_qualification_enterprise_campaign | `tests/qualification/enterprise_campaign/s5_30/test_ecs_s5_30_surface_classification.py::test_negative_tampered_delta_differs_from_recomputation` | failure | CK-ECS-DELTA | KR-47 | not re-run |
| x_qualification_enterprise_campaign | `tests/qualification/enterprise_campaign/s5_31/test_ecs_s5_31_requalification_bindings.py::test_owner_references_and_quotes_resolve` | failure | CK-ECS-LADDER | KR-48 | not re-run |
| x_qualification_enterprise_campaign | `tests/qualification/enterprise_campaign/s5_32/test_ecs_s5_32_campaign_c_dossier.py::test_committed_output_equals_builder_output` | failure | CK-ECS-DOSSIER | KR-49 | not re-run |
| x_qualification_enterprise_campaign | `tests/qualification/enterprise_campaign/s5_32/test_ecs_s5_42_register.py::test_check_mode_detects_drift` | failure | CK-ECS-REGISTER | KR-50 | not re-run |
| x_qualification_enterprise_campaign | `tests/qualification/enterprise_campaign/s5_32/test_ecs_s5_42_register.py::test_check_mode_is_line_ending_independent` | failure | CK-ECS-REGISTER | KR-50 | not re-run |
| x_qualification_enterprise_campaign | `tests/qualification/enterprise_campaign/s5_32/test_ecs_s5_42_register.py::test_committed_output_equals_builder_output` | failure | CK-ECS-REGISTER | KR-50 | not re-run |
| x_qualification_enterprise_campaign | `tests/qualification/enterprise_campaign/s5_32/test_ecs_s5_42_register.py::test_committed_register_is_valid_and_closed_world` | failure | CK-ECS-REGISTER | KR-50 | not re-run |
| x_qualification_enterprise_campaign | `tests/qualification/enterprise_campaign/s5_32/test_ecs_s5_42_register.py::test_no_open_row_waits_on_a_roadmap_item_that_is_done` | failure | CK-ECS-REGISTER | KR-50 | not re-run |
| x_qualification_enterprise_campaign | `tests/qualification/enterprise_campaign/s6_01/test_ecs_s6_01_joint_qualification_gate.py::test_ecs_s6_01_joint_qualification_revision_allows_metadata_only_follow_up` | failure | CK-ECS-PIN | KR-51 | not re-run |
| x_unit_runtime | `tests/unit/runtime/execution/suspended_operation/test_uca6c_r6_r5_9_r4_final_distributed_recovery_e2e.py::test_r59_r4_real_durable_postgres_host_failover_preserves_single_effect` | failure | CK-DEPS, then CK-SVC-POSTGRES | KR-55 | re-run red (depfix_1): connection timeout localhost:5434 |

## 9. Coverage line: LKW launcher path (DF-140)

- `tests/qualification/pdc_x/p6_repair/test_p6r_lkw_launcher_path.py`: 5 passed, 0 skipped, run `pdcx_2` (lane 7, tree clean), SHA `9d91c8120c83b6de36e1d7f164f78e351ee97002`.

## 10. Skips

140 skips, 51 distinct reasons. Scopes per reason: `skips.tsv`. Skips caused by a missing extra or by path length were not re-run; a skip is not a pass.

| count | reason |
| --- | --- |
| 17 | PostgreSQL backend unavailable: IntegrationConfigurationError: PostgreSQL integration requires psycopg. Install with: uv sync --extra integrations-postgresql |
| 17 | docker daemon unavailable for HARDEN-4F Mongo external proof |
| 11 | reference substrate physical qualification requires Linux/WSL2 |
| 7 | could not import 'google.genai': No module named 'google.genai' |
| 6 | E2B credentials unavailable from environment |
| 6 | P0-B: evaluator loop is not Scenario decision authority; revision proofs move to Decision System |
| 5 | Redis unavailable for R3-R2 qualification: Timeout connecting to server |
| 4 | opencv-python-headless runtime unavailable |
| 4 | pgvector backend unavailable: SQL integration requires DSN or connection_string |
| 4 | chroma backend unavailable: Chroma integration requires chromadb. Install with: Intergrax-ai[vector-chroma]. |
| 2 | GROQ_API_KEY not set |
| 2 | OPENAI_API_KEY not set |
| 2 | ANTHROPIC_API_KEY not set |
| 2 | Bedrock env not set |
| 2 | INTERGRAX_VERTEX_PROJECT not set |
| 2 | vLLM not reachable at http://127.0.0.1:8000/v1: <urlopen error [WinError 10061] (localized OS message: connection refused) |
| 2 | INTERGRAX_OLLAMA_STRUCTURED_E2E is not set |
| 2 | INTERGRAX_OLLAMA_TOOL_CALLING_E2E is not set |
| 2 | collection skipped |
| 2 | requires the 'parsing-pdf' extra (PyMuPDF) |
| 2 | requires the 'rag-langchain-loaders' extra (unstructured) |
| 2 | COHERE_API_KEY not set |
| 2 | JINA_API_KEY not set |
| 2 | ChromaDB Rust backend crashes on Windows during upsert |
| 2 | set INTERGRAX_RUN_NEO4J_LIVE=1 to run the Neo4j generation fencing qualification |
| 2 | Redis unavailable: Error 10061 connecting to localhost:6379. (localized OS message: connection refused) |
| 2 | P0-B: post-hoc reconciliation is not on the Scenario decision authority path |
| 2 | PostgreSQL qual infra unavailable |
| 1 | R2 session report not present locally |
| 1 | B6 acceptance published; canonical pre-B6 assertion no longer applies |
| 1 | blockers resolved / B6 published; canonical pre-closure assertion no longer applies |
| 1 | cannot clone the repository: error: unable to create file docs/project/maintainers/qualification/ent_audit_x/b6_independent_handoff/freeze_normal_at_0ad6511acaa29f18428c10dd8ad6a29262548aec/l3-cli-ful |
| 1 | could not import 'langchain_ollama': No module named 'langchain_ollama' |
| 1 | optional extra llm-langchain-ollama; covered by the source gate |
| 1 | POSIX-only: owned process-group ID is the Popen PID under start_new_session |
| 1 | Windows: after parent exit, bounded subprocess cannot verify owned descendant termination without a job-object ownership mechanism (STOP ? ARCHITECTURE DECISION REQUIRED) |
| 1 | baseline worktree not present; operator may add at 4ed4c01d3ce5417fc902ace213d3a4f53c9064bc |
| 1 | symlink privilege varies on Windows CI hosts |
| 1 | NETWORK test requires PDF corpus directory at: <worktree>\documents\hybrid-corpus\pdf |
| 1 | INTERGRAX_DECISION_E2E_QUALIFICATION is not enabled |
| 1 | requires the 'rag-langchain-loaders' extra (langchain-community) |
| 1 | requires the 'parsing-office' extra (pandas) |
| 1 | vLLM embeddings not reachable at http://127.0.0.1:8101/v1: <urlopen error [WinError 10061] (localized OS message: connection refused) |
| 1 | set INTERGRAX_RUN_NEO4J_LIVE=1 to run the Neo4j generation fencing smoke |
| 1 | set INTERGRAX_RUN_NEO4J_LIVE=1 to run the Neo4j live qualification |
| 1 | set INTERGRAX_RUN_CHROMA_LIVE=1 to run the Chroma live qualification |
| 1 | PgVector qualification requires INTERGRAX_PGVECTOR_DSN and INTERGRAX_PGVECTOR_DIMENSION |
| 1 | P0-B: legacy critic verdict is not Scenario decision authority |
| 1 | requires the docling extra (docling-core) |
| 1 | could not import 'fastembed': No module named 'fastembed' |
| 1 | PgVector requires the explicit Docker-backed runtime in integration tests |

## 11. CI runs at NEW

Copied from Part B of the scope record; not fetched again.

| run | name | head SHA | conclusion |
| --- | --- | --- | --- |
| 51549282721 | Regression gate, push | NEW | success (governance-fast job 159317050470 success) |
| 51549282779 | boundary-gates, push | NEW | success |
| 51553389970 | ci full, dispatch | NEW | success, attempt 2 |
| 51549521490 | ci full, dispatch | NEW | failure, attempt 1: shard `runtime`, `test_l3r8_cross_process_terminal_wins_before_revocation` failed with `OperationalError: disk I/O error` from SQLite; the cause is not established |
| 51549501975 | ENT-AUDIT-X nightly, dispatch (artifact FULL) | NEW | success |
| 51549507150 | ENT-AUDIT-X nightly, dispatch (artifact FREEZE) | NEW | success |
| 51549532238 | ci pt_b01 | NEW | success |
| 51553403412 | ci pt_b02 | NEW | success |
| 51553964131 | ci pt_v03 | `280bb9eb19af1df634258d7ad1ae82231a984025` | success; the workflow checks out `qualification_sha` (NEW, per the run title) and fails unless HEAD equals it |
| 51553970662 | ci ebh7_p3_l3 | `280bb9eb19af1df634258d7ad1ae82231a984025` | success; `TEST_EXECUTION_SHA` = NEW in the run log, replay HEAD 280bb9eb, which differs from NEW under `docs/` only |

## 12. Not run

- No scope of the work list is without a result. Nodes not re-run are listed in section 8.

## 13. Preserved evidence

- Logs, JUnit files, lane result rows, cancelled partial logs and the tree diff: `D:/Projekty/intergrax/.tmp/proof/w7-05-p70/` (outside the repository). JUnit files are not committed; their digests are in sections 5 and 6.
- Committed: `AFS_W7_05_9D91C812_evidence/` (`runs.txt`, `run_scopes.txt`, `red_nodes.tsv`, `skips.tsv`, `missing_dep_nodes.txt`, script copies, `SHA256SUMS.txt`).

## Addendum: classification runs for the reds without a known-red row

- Item: AFS-W7-05-P86, 2026-12-24. Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md`. Like the rest of this record it lists evidence only: it sets no row status and decides no requirement.
- Tree under test: `9d91c8120c83b6de36e1d7f164f78e351ee97002` (the same M3 candidate), checked out clean; `git status --porcelain` empty after each of the three pytest commands. `uv.lock` sha256 unchanged (`9a266804...7541`).
- Environment: `uv sync --frozen --extra dev-ci --extra dev-unit-cert --extra integrations-postgresql --extra vector-chroma --extra llm-ollama --extra llm-langchain-ollama --extra parsing-web --extra llm-mistral --extra llm-gemini --extra llm-vertex --extra llm-cohere-native --group platform-proofs-vpi-dataset` (exit 0). Installed: `google-genai` 1.59.0, `cohere` 5.20.7, `mistralai` 1.12.4.
- The four added extras are declared in `pyproject.toml`; no workflow that runs these nodes installs them.
- Command form: `uv run --no-sync python -m pytest <target> -q -rs -p no:randomly -o cache_dir=.tmp/pt/p86_<n> --junitxml=.tmp/p70/p86/<run>.xml --basetemp=D:/Projekty/_wt/intergrax/_scratch/p70/p86_<n>` (the third command also has `--tb=long`). No `-m` expression, so `no_ci` nodes were selected.

### A. The 20 CK-NOEXTRA nodes

| run | target | exit | result |
| --- | --- | --- | --- |
| p86_conformance | `tests/unit/llm_adapters/test_builtin_conformance.py` | 0 | 20 tests: 20 passed, 0 failed, 0 errors, 0 skipped |
| p86_d3f02 | `tests/qualification/pdc_x/d3/test_d3_f02_refusal_paths.py` | 0 | 52 tests: 52 passed, 0 failed, 0 errors, 0 skipped |

| node | first run (section 8) | with the four extras |
| --- | --- | --- |
| `tests/qualification/pdc_x/d3/test_d3_f02_refusal_paths.py::test_gemini_prompt_block_is_a_content_filter_not_an_empty_success` | red, CK-NOEXTRA | passed |
| `tests/qualification/pdc_x/d3/test_d3_f02_refusal_paths.py::test_provider_stop_signal_reaches_the_response[cohere/generate_messages:content_filter]` | red, CK-NOEXTRA | passed |
| `tests/qualification/pdc_x/d3/test_d3_f02_refusal_paths.py::test_provider_stop_signal_reaches_the_response[cohere/generate_messages:length]` | red, CK-NOEXTRA | passed |
| `tests/qualification/pdc_x/d3/test_d3_f02_refusal_paths.py::test_provider_stop_signal_reaches_the_response[cohere/generate_messages:normal]` | red, CK-NOEXTRA | passed |
| `tests/qualification/pdc_x/d3/test_d3_f02_refusal_paths.py::test_provider_stop_signal_reaches_the_response[cohere/stream_messages:content_filter]` | red, CK-NOEXTRA | passed |
| `tests/qualification/pdc_x/d3/test_d3_f02_refusal_paths.py::test_provider_stop_signal_reaches_the_response[cohere/stream_messages:length]` | red, CK-NOEXTRA | passed |
| `tests/qualification/pdc_x/d3/test_d3_f02_refusal_paths.py::test_provider_stop_signal_reaches_the_response[cohere/stream_messages:normal]` | red, CK-NOEXTRA | passed |
| `tests/qualification/pdc_x/d3/test_d3_f02_refusal_paths.py::test_provider_stop_signal_reaches_the_response[gemini/generate_messages:content_filter]` | red, CK-NOEXTRA | passed |
| `tests/qualification/pdc_x/d3/test_d3_f02_refusal_paths.py::test_provider_stop_signal_reaches_the_response[gemini/generate_messages:length]` | red, CK-NOEXTRA | passed |
| `tests/qualification/pdc_x/d3/test_d3_f02_refusal_paths.py::test_provider_stop_signal_reaches_the_response[gemini/generate_messages:normal]` | red, CK-NOEXTRA | passed |
| `tests/qualification/pdc_x/d3/test_d3_f02_refusal_paths.py::test_provider_stop_signal_reaches_the_response[gemini/stream_messages:content_filter]` | red, CK-NOEXTRA | passed |
| `tests/qualification/pdc_x/d3/test_d3_f02_refusal_paths.py::test_provider_stop_signal_reaches_the_response[gemini/stream_messages:length]` | red, CK-NOEXTRA | passed |
| `tests/qualification/pdc_x/d3/test_d3_f02_refusal_paths.py::test_provider_stop_signal_reaches_the_response[gemini/stream_messages:normal]` | red, CK-NOEXTRA | passed |
| `tests/qualification/pdc_x/d3/test_d3_f02_refusal_paths.py::test_provider_stop_signal_reaches_the_response[mistral/stream_messages:content_filter]` | red, CK-NOEXTRA | passed |
| `tests/qualification/pdc_x/d3/test_d3_f02_refusal_paths.py::test_provider_stop_signal_reaches_the_response[mistral/stream_messages:length]` | red, CK-NOEXTRA | passed |
| `tests/qualification/pdc_x/d3/test_d3_f02_refusal_paths.py::test_provider_stop_signal_reaches_the_response[mistral/stream_messages:normal]` | red, CK-NOEXTRA | passed |
| `tests/unit/llm_adapters/test_builtin_conformance.py::test_builtin_provider_conformance[cohere_native]` | red, CK-NOEXTRA | passed |
| `tests/unit/llm_adapters/test_builtin_conformance.py::test_builtin_provider_conformance[gemini]` | red, CK-NOEXTRA | passed |
| `tests/unit/llm_adapters/test_builtin_conformance.py::test_builtin_provider_conformance[mistral]` | red, CK-NOEXTRA | passed |
| `tests/unit/llm_adapters/test_builtin_conformance.py::test_builtin_provider_conformance[vertex_gemini]` | red, CK-NOEXTRA | passed |

### B. The 2 CK-ECS-ANCHOR nodes

Run `p86_s5_27` (exactly the two nodes): exit 1, 2 tests: 0 passed, 2 failed, 0 errors, 0 skipped. Full text: `p86_s5_27.log.txt`. Both nodes fail alike:

```text
SystemExit: anchor check failed: refresh anchor moved: applications/lab_application/serving/fastapi_router.py:23 tenant_id: str = Field(min_length=1, pattern=r"\S")
  raised in need(), docs/project/maintainers/qualification/enterprise_campaign/ECS-S5-27/build_campaign_b_closure.py:1547,
  called from build_rows() line 1569; entry points: test file line 456 (main(["--check"])) and line 161 (B.outputs())
```

Facts from git (no further runs). Line of `applications/lab_application/serving/fastapi_router.py` holding the anchored text:

| commit | committed | subject | line in parent | line in commit |
| --- | --- | --- | --- | --- |
| `858144cf4c` | 2026-12-22T09:37:29+01:00 | AFS-W7-05: answer refused task-state claims with 422 (INV-27) | 23 | 24 |
| `48ecb35ffa` | 2026-12-22T14:26:07+01:00 | AFS-W7-10: bind the lab sandbox tenant without changing host composition | 23 | 25 |
| `db0e0139f4` | 2026-12-22T14:52:03+01:00 | AFS-W7-05: refuse host-owned execution keys in caller metadata at every ingress | 24 | 25 |

- `858144cf4c` and `48ecb35ffa` each moved the text off line 23 on their own line of history; with all changes merged it is at line 27, both at G2 `ac333eac83a428f0db1f986fe63234cfb826320f` and at the commit under test.
- All three commits are ancestors of G2 and of the commit under test. None is an ancestor of the old M3 `026479a835588a281517cf302e390e6770b725bc`, where the text is at line 23.
- Old M3 run index: the two nodes were in the run `x_qualification_enterprise_campaign` (11 failed, 283 passed). That record gives all 11 failures as KR-47 to KR-51, which do not list these two nodes. Their green result there is inferred from those counts; the index has no per-node result.
- Workflows: none under `.github/workflows/` runs these two nodes. No workflow file names `tests/qualification/enterprise_campaign` or `s5_27`; the `unit-tests.yml` gate shards target `tests/unit`, and the EBH-7 replay manifest command does not include `enterprise_campaign`.

### Closing table: the 130 reds

| group | cause key | nodes | evidence |
| --- | --- | --- | --- |
| maps to a known-red row | KR-47 to KR-56 | 33 | section 8 |
| no row, green on a targeted re-run | CK-DEPS | 64 | depfix_1, depfix_2 |
| no row, green on a targeted re-run | CK-NOEXTRA | 20 | p86_conformance, p86_d3f02 |
| no row, green on a targeted re-run | CK-PATHLEN | 6 | evolb4_diag3_short, evolb4_diag_w402_short |
| no row, green on a targeted re-run | CK-BASETEMP | 3 | eder_2_diag_inside, proof_indent |
| no row, green on a targeted re-run | CK-TREE | 2 | proof_state_x |
| red without a known-red row | CK-ECS-ANCHOR | 2 | p86_s5_27 |
| total | | 130 | |

Red without a row:

- `tests/qualification/enterprise_campaign/s5_27/test_ecs_s5_27_campaign_b_closure.py::test_committed_output_equals_rebuild`
- `tests/qualification/enterprise_campaign/s5_27/test_ecs_s5_27_campaign_b_closure.py::test_builder_check_is_green`

### Addendum files

Committed copies have the worktree and home paths and the JUnit `hostname` attribute removed; digests of the committed copies are in `SHA256SUMS.txt`. Originals are preserved in `D:/Projekty/intergrax/.tmp/proof/w7-05-p70/addendum/`:

| original file | sha256 |
| --- | --- |
| sync.log | `dc32db064fb55ca6a56d56bf31bfecdbf96492d987e982bcee716c1ee380cdb9` |
| p86_conformance.log | `b6950dc5903e1e2a63576e41081d0b05294ad5281706213ed214e41a6bcff407` |
| p86_conformance.xml | `cce8f8c1538ae907f364d78d94f06682080e3622d0faa51c16060172c974db0a` |
| p86_d3f02.log | `8056e6ea0ca81aae842ec43ccb1de223c85b7888ce6e2d44cbea2f16fd9edfd6` |
| p86_d3f02.xml | `c7d79e2bd2789f0085c274b5e1318a7c2b99aa652f55cf4bd91124f184efcb33` |
| p86_s5_27.log | `d94e08115bf152bb9f6eb2edff18d97164f6ead9eb9b2ea409393f49e487b4df` |
| p86_s5_27.xml | `20c40193173db52c628db01b3962abb3ae5da0ddbd145449c095f64f4b1c5e9b` |
