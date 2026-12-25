# AFS-W7-05 M3 run index

Date: 2026-12-21. Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md`.
Commit under test: M3 = FCS = `026479a835588a281517cf302e390e6770b725bc` (Operator ratification, chat 2026-12-21T18:07:33Z: "Ratyfikuję FCS = M3"; it does not cover ENTRY or CLOSED).

This record lists evidence only. It sets no row status and decides no requirement. A run listed here is a fact about one command at one commit, not an acceptance.

## 1. Checkout and environment

- Local runs executed in a separate worktree at M3 (`w7-m3ev`). The run scripts abort unless `HEAD` equals M3 and `git status --porcelain` is empty; the header of the gap runs file reads `sha=026479a835588a281517cf302e390e6770b725bc clean checkout w7-m3ev`. Read back after the runs: `HEAD` = M3 and `git status --porcelain` empty. The worktree was not changed to read these values.
- OS: Windows-11-10.0.26300-SP0 (Windows 11 Home).
- Python: 3.12.11 (MSC v.1944 64 bit AMD64); `requires-python` is `>=3.12,<3.13`.
- uv: 0.13.4 (7456b60bc 2026-10-20 x86_64-pc-windows-msvc).
- `uv.lock` sha256 (REG-07): `9a266804689b3bafe5ce16cab4184bb48dc5f6b7663539097135883d95877541`.
- Command shape of every local run: `uv run --no-sync python -m pytest <explicit file or node list> -q -rs -p no:randomly -o cache_dir=<per-run> --junitxml=<run>.xml` (a few runs add `--basetemp`). Each run takes an explicit list; no run was started without a path. The lists are in `AFS_W7_05_M3_evidence/run_scopes.txt`, sha256 `a656ee251168bc041394708f308f94a6c8d6216eb4671c693b30883f6edf3068`. The gap runs carry their full command in the table of section 4.

## 2. Evidence files kept beside this record

In `AFS_W7_05_M3_evidence/` (copies of the run logs; line endings normalized to LF, so the sha256 of a copy can differ from that of the source file):

| File | sha256 |
| --- | --- |
| `runs.txt` | `237d6d4cc1b6b9c1300052506f4fd9337b33bf2af9eefe2ebf3ed7324d7bdfb8` |
| `extra_runs.txt` | `ca389aa8e2f561cda0fb3ee9a3f50c2555562d36c15fb56b33d1d29a6d2b8b0e` |
| `gap_runs.txt` | `74c348d9673476089a370741b1659b6235839c45e28f94c5b86563b7ef6fdc9c` |
| `dima_runs.txt` | `df71c4a997b53aa9efa85c9a9b986973efe01a0f98a3cb85171dbd14ed1f5bca` |
| `run_scopes.txt` | `a656ee251168bc041394708f308f94a6c8d6216eb4671c693b30883f6edf3068` |
| `eder_counters.log` | `73475f05f81a9f026176dbc263a3ea1a7b9510590827ff260f0e4a45420023a1` |

The JUnit files themselves stay in the evidence store of the run; their sha256 is given per run below so a copy can be checked.

## 3. Local runs (`runs.txt`)

78 runs. Every run has exit 0 except `eder_counters` (section 6). The `Scope entries` column counts the lines of the run's list in `run_scopes.txt`.

| Run | Exit | Result line | Scope entries | JUnit sha256 |
| --- | --- | --- | --- | --- |
| `config_x_0` | 0 | 24 passed, 1 warning in 60.57s (0:01:00) | 2 | `90cc8e3a7a5e742c04a2d4d76f471ee955a1bd24d84286dee10123d40aa645ae` |
| `config_x_1` | 0 | 43 passed, 2 warnings in 62.07s (0:01:02) | 3 | `77fff8e4040a807adc4071f3095f2c7f0ec5adc4c6968ed1bb8965041a70eedb` |
| `compatx_1` | 0 | 137 passed in 134.07s (0:02:14) | 7 | `55af036d31e203246dc440abe5079c509e7745f320de38c383e4f143ed24ca41` |
| `compatx_3` | 0 | 46 passed in 145.15s (0:02:25) | 6 | `9cedf67bf2b21aefc43c92aa31dca3dc2739bb73976c6bed6a3ae511f2d1ffd4` |
| `cxr4_0` | 0 | 6 passed in 155.26s (0:02:35) | 6 | `fd607fe377a166a2ea418fe74c49b978d0426a8d2330f71076a843e38809fbb2` |
| `compatx_0` | 0 | 60 passed in 169.86s (0:02:49) | 6 | `08f6eb965ceaf06a23bd055f22c2e989408826ad7ccf7f13e1b4a988a7904337` |
| `compatx_2` | 0 | 127 passed in 172.54s (0:02:52) | 6 | `b7431bd23f44a111c2385daf3e60e59ab9f8f3972838eb4f16dbfcd6b34f071c` |
| `cxr4_2` | 0 | 7 passed in 109.56s (0:01:49) | 7 | `034fc320c8823c071df1eb52aa9dc60627479c835f16c81ff3c04cc11c2e3e64` |
| `config_x_2` | 0 | 132 passed in 257.91s (0:04:17) | 3 | `7492e504725744bb481ebd1e7607160fbc30a312934563831e6e74560384f4f8` |
| `cxr4_1` | 0 | 7 passed in 211.39s (0:03:31) | 7 | `c866735a8be5d36f6755f01147705c895cbf3c66aaa8683dffaf3764e11fd989` |
| `cxr4_3` | 0 | 7 passed in 155.82s (0:02:35) | 7 | `ee31f75dfe7057b612f030b4b80632487a9408eef01b72e8c6ff3aec37f0242e` |
| `cxr5_0` | 0 | 7 passed in 175.26s (0:02:55) | 7 | `ff967f4d836c7a6c1382306ae3d8326e60725d64659ae750942ad3ed048157d7` |
| `cxr5_2` | 0 | 8 passed in 221.49s (0:03:41) | 8 | `05bfbf6f80afa3fbeb121fc6223ecefc7fc4c6c9c48d33ee6918f29201e13c78` |
| `cxr5_4` | 0 | 7 passed in 221.70s (0:03:41) | 7 | `e9a7897c247c79f20d338a552df34f4710cfede768fe085493574798580bf7d5` |
| `cxr5_1` | 0 | 8 passed in 247.35s (0:04:07) | 8 | `4c3ea80541779ce80b9957a72687d404cc988bc81e59ebe7e503ae2f2991122e` |
| `cxr5_3` | 0 | 7 passed in 233.57s (0:03:53) | 7 | `820a64abe562668147474260f2e695c7a10fbea4c3b5f96e50e72b241f31515f` |
| `qual_x_2` | 0 | 32 passed in 76.77s (0:01:16) | 3 | `c915bba5b580e7c32dc8529ed940b2234c73d8284bcdf03cf402a521a644dfc8` |
| `qual_x_0` | 0 | 30 passed in 182.85s (0:03:02) | 2 | `39dc5cfb20213f4c643ea9a62b46a2c05af944410c2337698eee4debb6bc3a34` |
| `qual_x_1` | 0 | 36 passed in 192.81s (0:03:12) | 3 | `d6c55dec52d46b7b08975ffbd3077e58be1f35718f6c630052ff72b1a82e9dab` |
| `state_x_2` | 0 | 88 passed, 1 warning in 42.47s | 3 | `d830130827141849b6498558e03ed8454ce6b57bda38a5fe4c9b73ad6132e7ba` |
| `state_x_3` | 0 | 90 passed in 26.58s | 3 | `71574c9eac28b261039b856070d49fc85047a681a635abf1167c2a428ef8c2d3` |
| `state_x_0` | 0 | 135 passed in 192.33s (0:03:12) | 3 | `f89c516247d6f3f09c95a88e06ff05c7062e0ba208c401d8b9f293e18370b465` |
| `llmad_1` | 0 | 392 passed, 2 skipped in 111.08s (0:01:51) | 43 | `8411139c760706270218bda4a0d286947972dbed9eb0e850cd52bf1c4ecaf559` |
| `toolprov_0` | 0 | 272 passed, 4 skipped, 8 warnings in 143.28s (0:02:23) | 39 | `da2954f56064b6d4a67a87d6d2d3eb8ff426f7e2d52ef92069bb8f5e1e7eb76d` |
| `toolprov_1` | 0 | 223 passed, 6 warnings in 44.20s | 39 | `fce272356b9fc2417ca51c1b030e827fe542041fab3252699309260217b7bf84` |
| `state_x_1` | 0 | 435 passed, 5 skipped in 293.90s (0:04:53) | 4 | `be8da1fe96758200cfb9868d3eb7784b0c6c503267a5732e26aed9ab4234899b` |
| `llmad_0` | 0 | 402 passed, 6 skipped in 92.24s (0:01:32) | 43 | `2d8f986b5964b9cda9a49ac54465933266a7a8fe8266c497b3b92b92b8134969` |
| `pdcx_2` | 0 | 274 passed in 42.06s | 30 | `d6c5b92662e81a71c2038c8e1c17bb45fb1ca0ab2d630c9efe455463214144c5` |
| `pdcx_1` | 0 | 264 passed in 84.74s (0:01:24) | 30 | `7c5cc211470e9cfc45df678eb0296993479db31dd8538dfafea9992848164d01` |
| `prod_q_1` | 0 | 261 passed, 2 skipped, 1 warning in 126.94s (0:02:06) | 23 | `1986b5b4a7df1f8d45412e32255928d660778669d0505798c10d93975da42052` |
| `pdcx_4` | 0 | 235 passed in 63.42s (0:01:03) | 29 | `703f8963c73d7f5a5582e0b18bacfdef911717d180ba332b0bda1a189bd06cc8` |
| `pdcx_0` | 0 | 408 passed in 42.68s | 29 | `d6e755b9e564d083a4d15a8e44a89ebcfb8e89507ec6602a5e81c611225143b7` |
| `pdcx_3` | 0 | 333 passed in 56.63s | 29 | `ca9c0918cd9c6bd45e7f42c94658575da70987d8086fb8d4925579309798c5ac` |
| `strategy_1` | 0 | 121 passed in 8.01s | 12 | `43b7c82d2e94f641d7e3fa78982e60d0c905f67dc090faf982253003c269423c` |
| `strategy_0` | 0 | 74 passed in 26.16s | 12 | `89891347e5334a37113e8aee552861920bbe1c115bf70dcba2fd625cf8f2d91e` |
| `harness_01_0` | 0 | 134 passed in 73.21s (0:01:13) | 15 | `2cbe98bcb59a6fd7d6aea80ae14dc248827bb94d9a1c7d3876679715cc28cf74` |
| `tenant_x_0` | 0 | 222 passed in 58.34s | 17 | `ce2ce0785c7e795e999009f7bb836d8074cd94f521a6623edb989f20c3fa17b5` |
| `prod_q_0` | 0 | 233 passed, 1 warning in 276.85s (0:04:36) | 23 | `907a6059c0fa28bceb4377a0d0d63d1dff0a0a29d532989381c76364905a8d2e` |
| `gr12_1` | 0 | 53 passed in 5.13s | 7 | `c324d936b496f487061cda09e845323c4833a4e3a465d1112e49f6069f5a1813` |
| `inspect_01_0` | 0 | 97 passed in 1.66s | 9 | `da95d528741498088bd742da7eeee6531c5a5b4c5a94d27e157491ec829e47b7` |
| `ctrl_x_0` | 0 | 79 passed in 78.58s (0:01:18) | 11 | `2263d50cad6d799002b65170c479ed153d6f69dd9986bd99493a0d823b8afd27` |
| `invrt` | 0 | 480 passed in 10.15s | 9 | `d868af363e3816bbd2daa520077f9b3172c6d80ef558d39cf57382b47d2f2ec0` |
| `gr12_0` | 0 | 86 passed in 28.05s | 7 | `7d9f368770df683213c373d514342683c79629b9c2ac13eef097694858b538ac` |
| `eder_1` | 0 | 57 passed in 6.21s | 8 | `94921db4f07bb2bc1f9cfefe76361859810d42df1e9e17bd5637263c19643839` |
| `invarch` | 0 | 39 passed in 24.05s | 6 | `512ecd50f9274890362580fed3c655633886a1fa394ada84b2f76f379d5b503c` |
| `evolb4_1` | 0 | 83 passed in 1057.64s (0:17:37) | 45 | `df4e001a06e91aabd1f715bf75b85f80d774a7bce9082f6eb1abccf2f034c25a` |
| `invapp` | 0 | 109 passed, 1 warning in 11.15s | 7 | `78d75703286c3a308c98987072c08aa911a914358606819df514d685822fa041` |
| `mcp_server_x_1` | 0 | 74 passed, 67 warnings in 112.96s (0:01:52) | 6 | `4c6b98c1c332f30cc4848f0caf0758651c58f0fa1b75c55ce615d04c4b80f7f2` |
| `eder_0` | 0 | 87 passed, 1 skipped in 16.08s | 7 | `a9d4b5ffac4f69defe5a9d4f2c7c349847b42fed292d9fc3f327e062a6f0c1db` |
| `mcp_server_x_0` | 0 | 109 passed, 14 warnings in 97.87s (0:01:37) | 6 | `d6b93ca9f930c72c44d303aeee702a3b458cc4f8bdfdc53bde39f93a8afcc1de` |
| `rt` | 0 | 53 passed, 1 warning in 8.10s | 5 | `7879ae3bd65eb2d92d1edfb6d8c94c0de37ef5d754bbe668f91a217246bec585` |
| `eder_2` | 0 | 121 passed in 18.04s | 7 | `7c372873c26ead0b2dfc255efef17bf632cedacde01eddab18e824c0cb386c79` |
| `skills` | 0 | 36 passed in 11.25s | 3 | `531425debf1b7252252e673a2f0b144bb82c7e8c7e50d8918f719ba7a8d360fd` |
| `host_01_0` | 0 | 20 passed in 11.40s | 3 | `529c9030906b8fab692cf9966b18d60bad093f51f85b31d34140321f7a0560f5` |
| `ecs309_0` | 0 | 60 passed in 10.12s | 2 | `ec306ab77c2bf26c400a6db5f7e9859b0e60e9f14b6dd5cba328f1faf550e776` |
| `session_01_0` | 0 | 26 passed in 35.25s | 3 | `f519eeee81ec52faef806a94e1c85f610ea416e34fe58678d0e7a467d56d3de9` |
| `sched_01_0` | 0 | 20 passed in 8.17s | 2 | `92d728d0a1b6d697f929f21b0d6851c5452016ed7a3f067c3acd96ab20c3cfa3` |
| `invuarch` | 0 | 25 passed in 26.70s | 2 | `1a29c2dd326dfc2c759c6487838677df1be86659153e37da0d9d4091d1b6913c` |
| `evolb4_3` | 0 | 85 passed, 1 skipped in 1137.88s (0:18:57) | 45 | `c8f9949a41451da314becb6743b6377192ce5bd0852633e218fbfd67c60f73f8` |
| `bg_01_0` | 0 | 22 passed in 6.29s | 2 | `dd4b42d11aaf245e43099546750ee8a3d640118efde63ea509f04de316983c90` |
| `sec` | 0 | 21 passed in 13.90s | 2 | `c63645332c47b733d06f0d50b92450f24cd00b8d5eae7a337bfd6859ed5f322a` |
| `ce_02_0` | 0 | 21 passed in 20.59s | 2 | `28821bf5543a39acb02e7294ab099198533443b1bc3d53728efde5d09d0d73ac` |
| `guardrail` | 0 | 5 passed in 3.16s | 1 | `0311d9d406b8af279461982dfc4d11c4e18eb3efe4f5b060c8dbeaa3708dd03a` |
| `sec42_runtime_security` | 0 | 12 passed in 3.66s | 1 | `77ea49619b03479b1ab14dec5df92511bda609a945efd6ba4b5485f2d1c9e560` |
| `sec42_applications_shared` | 0 | 3 passed in 0.77s | 1 | `d5e2510ff31ed6b54bc306f1cd4ffa8b0d483c945e48a016e539c4a104c0dfe4` |
| `plug_03_0` | 0 | 18 passed in 58.08s | 2 | `88688b9ff75d61836ec07f43fba8618d87a5ffaa39d7783b76a2e302f6695dc0` |
| `invcat` | 0 | 12 passed in 2.37s | 1 | `7c23c8d2c5c2e48cc6bfa90d261d0d53fee6d8670eb7d1421eb6ebd9a2e53091` |
| `invdist` | 0 | 26 passed in 1.02s | 1 | `715a330b840d7eed3ada720000fe409d0e073390c4e8d4135fe32aa9adda5cfa` |
| `harness_02_0` | 0 | 18 passed in 3.94s | 1 | `45131f5f067d31d26e6557aec9e939f53e494d06c876eb9f63490c06e33d05d5` |
| `invint` | 0 | 3 passed in 3.61s | 1 | `38a6856e5c7f61f07cb32adef299f27e3d09916344e317f81fb172dc445f814a` |
| `health` | 0 | 5 passed in 0.61s | 1 | `16e066dc2d62fe2370785a678d43e06b5b81e84d3aa85966cd4aeed96dce9f52` |
| `toolloop` | 0 | 31 passed, 1 warning in 1.33s | 1 | `36a91ddd98a37f003094433b58145d030d2e814cd4152314d9e44aafb50a32e2` |
| `plug_04_0` | 0 | 4 passed in 10.51s | 1 | `1613ae76180ac853b3871c05a13f223febd47ed3d1380d5f76aac15e7348328d` |
| `ce_01_0` | 0 | 20 passed in 129.17s (0:02:09) | 3 | `6b1bc9adde7262f67766d99ff80682421502b037754de1dfbce85afed8fe8b32` |
| `evolb4_4` | 0 | 92 passed, 1 skipped in 1161.78s (0:19:21) | 44 | `8e3c7c1420de57ca98e88ed721e958049fecefac7680d54f51f1a310b1c8f774` |
| `evolb4_0` | 0 | 135 passed in 1327.47s (0:22:07) | 44 | `a3ecba56a5f35b054232852c78567b2793c455cb9c9e9ec6167a68e5aa4b832f` |
| `evolb4_2` | 0 | 111 passed in 1646.56s (0:27:26) | 45 | `f6bab9b9a64de941b23ce0e2cac22d94af8e0fdeb3daf2a8acdc9f7d0af05576` |
| `roadmap_replay_x_0` | 0 | 160 passed in 805.52s (0:13:25) | 7 | `d6bb9d056a20e1a8fffe9db78b2f02ac9dc8e939951fa618c9953ca1c996f6ca` |

## 4. Extra runs (`extra_runs.txt`) and gap runs (`gap_runs.txt`)

Extra runs (49). Exit 0 unless the table says otherwise; red runs are mapped to the register in section 6. `x_vbn` runs an explicit node selection with a deselect and has no separate list.

| Run | Exit | Result line | Scope entries | JUnit sha256 |
| --- | --- | --- | --- | --- |
| `x_conformance_runtime` | 0 | 92 passed in 9.03s | 12 | `9a070d79d2a8a6c818ae42cec0d3d4ff965bd065db5d7f03164cdeb8ff871011` |
| `x_unit_runtime` | 1 | 1 failed, 917 passed, 2 skipped, 1 warning in 78.56s (0:01:18) | 92 | `466cb921186d32365fd89f21d4ec1a928f986d8784a65c96473c02809c7090a4` |
| `x_qualification_governance` | 0 | 73 passed in 73.77s (0:01:13) | 11 | `b58701a03a1a3510d2784688b5f6ac427b2bd91d59e789735dab9a797f4d2f0a` |
| `x_vbn` | 0 | 12 passed, 95 deselected in 103.69s (0:01:43) | n/a | `54cb8092501ca0178a4f6ae0e2ed5401254e446ee71f8168680123b74f14c098` |
| `x_integration_runtime` | 0 | 81 passed, 11 skipped, 3 warnings in 5.19s | 7 | `219f26ca4886ee3f5b52ca4917b97cf805a7c244d28985c38ea1a9305eff984c` |
| `x_unit_autonomous_work` | 0 | 40 passed in 3.33s | 5 | `0af78d50fa7668652e9542e1b6d19bc53a71953f205f676308a33192f1e38eb9` |
| `x_unit_integrations` | 0 | 721 passed in 27.53s | 12 | `e7943ae5b6292cbd89baf0af16230c542f687f06eff64d236a9b860dae6512d4` |
| `x_integration_queueing` | 1 | 4 failed in 0.70s | 4 | `2a2a85a59634946b8a9c75782892cea87355d30c5075c1e4bd27bd698508f6f2` |
| `x_integration_providers` | 0 | 30 passed, 6 skipped in 0.42s | 3 | `be4760777a67ac836b37eb25453adabe8e3da136fe49648487ee884bf71dbb02` |
| `x_unit_model_inference` | 0 | 10 passed, 1 skipped in 0.80s | 4 | `1b533c111f1f757f124084ec3ded7285ef466cf272aad3f1da7b292193fd50a3` |
| `x_integration_rag` | 1 | 5 failed, 49 passed, 29 skipped, 3 errors in 123.41s (0:02:03) | 34 | `73a525b8a82bcb8d7774ac3a0df05a21b6136562d1103b1ff2236914b7188de0` |
| `x_acceptance_agent_os` | 0 | 18 passed, 10 warnings in 1.95s | 4 | `a7c0a1d5eaa47bc33a0ab0d828dc54accfee45f7b406ffb2a2748815bc9bcb41` |
| `x_unit_rag` | 0 | 592 passed, 3 skipped in 124.38s (0:02:04) | 79 | `7fff2b37892c100b4f3112f214c6db1b1093c847c25dfec3066ca28a2af2e404` |
| `x_unit_applications` | 0 | 157 passed, 2 skipped, 1 warning in 122.20s (0:02:02) | 14 | `5051d43af7cf7d6c469ca5b526838002880fbcd0966201a0bf18cdc6fa6d8e96` |
| `x_unit_queueing` | 0 | 88 passed in 8.89s | 3 | `d743bbae6e8579e407a56d9d8fd0ad801447dd53c8153762ca0b17d1eee50676` |
| `x_integration_autonomous_work` | 0 | 7 passed, 17 skipped in 4.23s | 2 | `81fc75101ff48b952e623b6568671a54c3ccfe7ae1ffe8caa6d8d14618a1423c` |
| `x_unit_llm_adapters` | 0 | 8 skipped in 6.28s | 3 | `7b60c6b174526c2f96777fdbae2375a6761dc5bfa4aa8122d29c0c57d6d04dbb` |
| `x_unit_agents` | 0 | 14 passed in 2.90s | 2 | `6895bfe084cab3d5d8fdcec4beef8ce83d141961335fd4cd76e2690b308f6743` |
| `x_integration_marketplace` | 0 | 23 passed in 6.66s | 2 | `cff5179527f587386438e7bb3bb36774887aefe601ee29b64ce27808f1086de2` |
| `x_integration_decision_system` | 0 | 3 passed, 1 skipped in 5.60s | 2 | `89c6be5e82c41d287a69ba22a4b1d8e82319e3cc46c80fb324328426922c745b` |
| `x_unit_skills` | 0 | 47 passed in 4.37s | 2 | `98a889d9e96881c4fe6f790bd0f001732c1943958662eced3e5cacc074ed4f47` |
| `x_integration_debug` | 0 | 4 passed, 1 warning in 6.66s | 2 | `cb0ae86ad9637c1c6353d77d20d03d0e0fcd5449149c755b59a46bb3fd5ce401` |
| `x_qualification_external_contract_compatibility` | 0 | 27 passed in 0.41s | 1 | `780a2ba80c71730d6c6a468b8bef2e28f2e5708979991b20f0d99c58731828d0` |
| `x_qualification_existing_capability_configuration` | 0 | 58 passed in 0.70s | 1 | `f07ac237d03315196a5887832b7c3ac1bd80dbf6ec426ab0785d50a830bd9f31` |
| `x_unit_contracts` | 0 | 4 passed in 0.46s | 1 | `c32786aacaa4ab368ba56ef0af2f253a6e3dc6268d344785037be011d9d75042` |
| `x_e2e_rag` | 1 | 1 failed, 1 skipped in 5.58s | 2 | `0806cf3a43301a47f05bf60cc5a654cd8c29d08330eb2ced3b0ecd655673aac0` |
| `x_unit_architecture` | 0 | 31 passed in 16.16s | 2 | `3f348e20b14c81b48f27bd6318efddb030a9c5aa9ee4048e8d4dffd89dc6edac` |
| `x_integration_memory` | 0 | 3 passed, 15 skipped, 1 warning in 14.44s | 1 | `a999fe7c8f980b32d496b6daca3701f883b14695faf7c6ce3654755d96bf46f2` |
| `x_integration_core` | 0 | 2 skipped, 1 warning in 8.96s | 1 | `d08a7f73965c806f228cc1da980f3167164bfa8e38ca10187d8638d21c866bd4` |
| `x_integration_platform_proofs` | 0 | 9 passed in 14.31s | 1 | `e5e959b87321b9d6a1ba4cd4bf15e031898e46dd2dc42059fbf23ee19ce35b30` |
| `x_unit_tools` | 0 | 5 passed in 0.47s | 1 | `ba8f2f397ecda4d87022f62d26a323ee0a13e15eec65fed976965e17457db7c7` |
| `x_qualification_memory_behavior` | 0 | 5 passed in 3.64s | 1 | `1655fe297b665b3c4c37455d6b51660739e62fbdea988bee3e4e62db705834dd` |
| `x_unit_experiments` | 0 | 2 passed in 0.35s | 1 | `2778212621dc79383ffd2efa9258bafaebff355f9d30c6a8b3f195fdd07e2437` |
| `x_unit_collaborative_work` | 0 | 24 passed in 0.81s | 1 | `b1ddfd4c7f4f01c85a8123b368d1e36c8621efe5dbab6df12e74562dfc7b7d7c` |
| `x_unit_platform_proofs` | 0 | 272 passed, 9 skipped in 167.93s (0:02:47) | 29 | `07d41e8e2d6edeadd697633a3af2317d387d1a9fa328bee9752b0f3903abeb1b` |
| `x_unit_distributed` | 0 | 13 passed in 1.62s | 1 | `2b791a0019e77f1b67740ef078ff2cd64e5b6ecd10a529921a4c2bdd8279dddd` |
| `x_e2e_collaborative_work` | 0 | 3 passed in 0.30s | 1 | `9d015ce41b0efcd5ff48431e1526160774a749a8ea8eea1ac2990f60204a7651` |
| `x_unit_capability_catalog` | 0 | 9 passed in 2.18s | 1 | `b82b7204c30606a54e4ae022c3078ada957f20028d494219eb469e666c76aa88` |
| `x_unit_campaign_b` | 0 | 5 passed in 0.36s | 1 | `ef87ac667c8df5cb9650781b762e2e592f13ff8b3d8d38f7309064d8791e3c4f` |
| `x_qualification_enterprise_campaign` | 1 | 11 failed, 283 passed, 1 warning in 184.70s (0:03:04) | 28 | `5a8c2ec77cb5fe73280c8243224a08aa9461c5dc8fe072d68cc3f90f957f9529` |
| `x_integration_applications` | 0 | 4 passed in 4.24s | 1 | `85e9bbf6d9e190538d01ef2fa27028bd272b20fd77b15569b872cad46350cd60` |
| `x_unit_compat_x` | 0 | 10 passed in 3.44s | 1 | `e734148600c5740641664130a81b9a284434d2ca0ca00c9786b553bee8ea169b` |
| `x_unit_scripts` | 0 | 4 passed in 14.01s | 1 | `af8562e11f17c023fb001d741812331f9966e930125939a5cd1525e827870151` |
| `x_integration_platform_plugins` | 0 | 2 passed in 18.44s | 1 | `0a9b71a5b309362008148834c37ce42526236c4b1fecba5085f5877cace64797` |
| `x_unit_core` | 0 | 29 passed in 1.41s | 1 | `cd0f73521b765655d3126b386a759df1fa75f9c311e4ece25102279d78d17294` |
| `x_qualification_ebh_6` | 0 | 8 passed in 6.88s | 1 | `fd12bc980cad60e55d1db7388ba6ca9c124c13c73c9e68d4e52e1c4263b61a0a` |
| `x_unit_debug` | 0 | 29 passed, 1 warning in 6.94s | 1 | `4f5df45d0013968be4283685befc34dfc79dd79d8ddb0ace71f5ae76e1158380` |
| `x_unit_test_dep1_dependency_foundation.py` | 0 | 6 passed in 14.72s | 1 | `b7872647aa642fb21e6578200b9c51ade2dcce54677ff110908f97efda0e0acf` |
| `x_integration_distributed` | 1 | 3 failed, 5 errors in 396.82s (0:06:36) | 2 | `ba5a52e91e5565914b47aef470ba1f35a1254a362e82e5858cf6581f051a75a7` |

Gap runs (9), for the verdict gaps of the evolution, plugin-composition and experiment rows. Each is evidence for the named test files only.

| Run | Exit | Result line | Command | JUnit sha256 |
| --- | --- | --- | --- | --- |
| `g_vision` | 0 | 18 passed in 3.77s | `pytest tests/unit/model_inference/test_fc3_vision_fail_closed.py` | `8c81d9a8e7082e1f2fb7af7177d32f612d5af26b79c5adf78ab774abf8557046` |
| `g_mp4r7` | 0 | 11 passed in 17.72s | `pytest tests/unit/mp4r7/test_enterprise_integration_qualification.py` | `5a50adbf80a427610eda163fcaf054aa1063cf0208ab9844abd4506da7c9592c` |
| `g_agents` | 0 | 4 passed in 10.34s | `pytest tests/unit/agents/test_uaep_executor_context_assembly_posture.py` | `a00e25fec04b5493f0d0bad1cb3600fc28af711d6a962223bbc2a84a489027d2` |
| `g_runtime` | 0 | 41 passed in 61.10s (0:01:01) | `pytest tests/unit/runtime/governance/test_gr2_r3_root_execution_launcher.py tests/unit/runtime/nexus/test_od_037_guard_human_decision_persistence.py tests/unit/runtime/nexus/test_wf_exposure_payload_typed_seam.py tests/unit/runtime/notifications/test_fc3_notification_selector_fail_closed.py` | `efc0c3621a4076b45bac51c159c34a0df8470904b84e22b3a03ff37e5eb7064e` |
| `g_apps` | 0 | 61 passed, 1 warning in 41.90s | `pytest tests/unit/applications/test_nt_ten_red_first_probes.py tests/unit/applications/test_wf_serving_tenant_fail_closed.py tests/unit/applications/test_serving_defaults_tenant_fail_closed.py tests/unit/applications/test_wf_tenant_evaluation_fail_closed.py tests/unit/applications/test_rw_tenant_online_evaluation_observation.py tests/unit/applications/test_rw_supply_host_strict_security_composition.py tests/unit/applications/test_rw_plg05_strict_composition_installed_digest.py` | `f68f53ce61b6ad0f4bcdab4286ee8461ef9d15e3e127dc8acc0b8586e506c749` |
| `g_evol_experiments` | 0 | 25 passed in 201.18s (0:03:21) | `pytest tests/qualification/evol_x/experiments` | `3a57d4b9015b56e7e27d573500d6df76bf6856d69e3e2eadc2400deb9e3cf64d` |
| `g_evol_frz` | 0 | 22 passed in 223.29s (0:03:43) | `pytest tests/qualification/evol_x/frz` | `53e48d41dd53b34c7cbbafce15cfade8a433ec7cc0e7d85d7fa243f4db2bfeb0` |
| `g_evol_metrics` | 0 | 26 passed in 426.23s (0:07:06) | `pytest tests/qualification/evol_x/metrics` | `66d112e91418ef759f1ea2e3ac554bb1d4104f3790490471c730db7d71839737` |
| `g_evol_gates` | 0 | 219 passed in 810.05s (0:13:30) | `pytest tests/qualification/evol_x/gates` | `a28829cbf197ee4c959e02872f381d08909000d54a861da979f1bee304238b02` |

## 5. Dimension A runs (`dima_runs.txt`)

delegated nodes=57 passed=57 not_passed=[]. The modules and delegated nodes are in `run_scopes.txt` (section `dima_nodes`).

| Run | Exit | Result line | JUnit sha256 |
| --- | --- | --- | --- |
| `dima_qualification_harness_01` | 0 | 41 passed in 95.64s (0:01:35) | `4e18e38edb0c6d03dc56ab233d46c2da3708c3fe7f327c2e2e0b68e63f05a96c` |
| `dima_qualification_qual_x` | 0 | 29 passed in 54.66s | `378afbe7a754a735544eb06da0eaec98287f596329873b0579530cbc046900de` |
| `dima_unit_architecture` | 0 | 64 passed in 97.83s (0:01:37) | `da8885fbd9328b88614fc7cef45153882bcec4de052f1fe067ce869a44e3d72b` |
| `dima_unit_runtime_architecture` | 0 | 49 passed in 15.25s | `57382890c7ae60b16424f4f3041e5842719906ed72330d17c8dcbb8b7083d3ca` |
| `dima_unit_runtime_events` | 0 | 23 passed in 1.97s | `f6d3574106c8e4db926e91bb7260c32c311ffb42aaf1f270d184f5b58be6a33c` |
| `dima_qualification_control_planes_ctrl_x` | 0 | 2 passed in 7.06s | `b0f8334fb634fea31df9f284d5a92a7a4519643850af37cb77c82b9cb8e5b6dc` |
| `dima_qualification_existing_capability_configuration` | 0 | 3 passed in 0.60s | `bbcb5064e0fa45f67b5827f4a8706ca43829dfabe079bdb49157e57fa156a3c7` |
| `dima_qualification_inspect_01` | 0 | 2 passed in 1.58s | `1d61b5d17b663a8e8fc4216df2ddbf08b4b3d6b76bd241c95b2b359cd3e78faf` |
| `dima_qualification_state_x` | 0 | 7 passed in 2.32s | `4bfc0981a00c8e85c6a4cfad27a668fd9415616b55d6a20a7506cbca0416782e` |
| `dima_qualification_tenant_x` | 0 | 4 passed in 85.98s (0:01:25) | `96b0c3643abbae860d7a99432db5580cb049224adbddd999b69043d5af8625d8` |
| `dima_qualification_trace_x` | 0 | 3 passed in 0.78s | `984c7adaaf44b0b3ebbcbde8d0ffef0495300a2d3bdfcf993e5e24e1944dd0b5` |
| `dima_unit_runtime_governance` | 0 | 9 passed in 11.49s | `0f16ef63cf318564f9b8049b7010f1f17771b3e96a5c71516769d50aba2d98f1` |
| `dima_unit_runtime_nexus_tools` | 0 | 1 passed in 12.60s | `90f1a4c5e5dee0a5c7efb68cd452ac5b57053c9f0e80eb1d8dfd52f9f1843111` |
| `dima_unit_tools` | 0 | 3 passed in 5.85s | `3e92d6a486ffaefd90d873300803d525f53eceaae74fa56bf0c29e94da6792e6` |

## 6. What is red and why

Sum of the result lines of sections 3 and 4: 12095 passed, 25 failed, 8 errors (33 red), 129 skipped, 95 deselected (all in `x_vbn`).

Skips: 129 is the raw sum over the JUnit files of sections 3 and 4; 121 is the number of unique (classname, name) pairs, because 8 nodes were run in two groups. Re-checked by a count over every `*.xml` of the evidence folder: raw 129, unique 121, and none of the 121 passed in another group. The runs of sections 5 and 8 contain no skips. Reasons of the 121 unique skipped tests (first reason per test):

| Unique skipped tests | Skip reason (first 110 characters, env var names and paths masked) |
| --- | --- |
| 17 | PostgreSQL backend unavailable: IntegrationConfigurationError: PostgreSQL integration requires psycopg. Instal |
| 17 | docker daemon unavailable for HARDEN-4F Mongo external proof |
| 11 | reference substrate physical qualification requires Linux/WSL2 |
| 6 | E2B credentials unavailable from environment |
| 6 | P0-B: evaluator loop is not Scenario decision authority; revision proofs move to Decision System |
| 5 | Redis unavailable for R3-R2 qualification: Timeout connecting to server |
| 4 | opencv-python-headless runtime unavailable |
| 4 | pgvector backend unavailable: SQL integration requires DSN or connection_string |
| 4 | chroma backend unavailable: Chroma integration requires chromadb. Install with: Intergrax-ai[vector-chroma]. |
| 2 | collection skipped |
| 2 | requires the 'parsing-pdf' extra (PyMuPDF) |
| 2 | requires the 'rag-langchain-loaders' extra (unstructured) |
| 2 | COHERE_API_KEY not set |
| 2 | JINA_API_KEY not set |
| 2 | ChromaDB Rust backend crashes on Windows during upsert |
| 2 | set <env var>=1 to run the Neo4j generation fencing qualification |
| 2 | Redis unavailable: Error 10061 connecting to localhost:6379. Nie mona nawiza poczenia, poniewa komputer |
| 2 | P0-B: post-hoc reconciliation is not on the Scenario decision authority path |
| 2 | PostgreSQL qual infra unavailable |
| 1 | R2 session report not present locally |
| 1 | B6 acceptance published; canonical pre-B6 assertion no longer applies |
| 1 | blockers resolved / B6 published; canonical pre-closure assertion no longer applies |
| 1 | GROQ_API_KEY not set |
| 1 | OPENAI_API_KEY not set |
| 1 | ANTHROPIC_API_KEY not set |
| 1 | Bedrock env not set |
| 1 | <env var> not set |
| 1 | vLLM not reachable at http://127.0.0.1:8000/v1: <urlopen error [WinError 10061] Nie mona nawiza poczenia, |
| 1 | <env var> is not set |
| 1 | <env var> is not set |
| 1 | POSIX-only: owned process-group ID is the Popen PID under start_new_session |
| 1 | Windows: after parent exit, bounded subprocess cannot verify owned descendant termination without a job-object |
| 1 | symlink privilege varies on Windows CI hosts |
| 1 | NETWORK test requires PDF corpus directory at: <path> |
| 1 | <env var> is not enabled |
| 1 | requires the 'rag-langchain-loaders' extra (langchain-community) |
| 1 | requires the 'parsing-office' extra (pandas) |
| 1 | vLLM embeddings not reachable at http://127.0.0.1:8101/v1: <urlopen error [WinError 10061] Nie mona nawiza |
| 1 | set <env var>=1 to run the Neo4j generation fencing smoke |
| 1 | set <env var>=1 to run the Neo4j live qualification |
| 1 | set <env var>=1 to run the Chroma live qualification |
| 1 | PgVector qualification requires <env var> and <env var> |
| 1 | P0-B: legacy critic verdict is not Scenario decision authority |
| 1 | requires the docling extra (docling-core) |
| 1 | could not import 'fastembed': No module named 'fastembed' |
| 1 | PgVector requires the explicit Docker-backed runtime in integration tests |

- 33 red = 22 environment-bound + 11 out-of-environment, all registered in `known_red_register.v1.json`:
  - KR-52 to KR-56 (22, ENV): `x_integration_rag` 5 failed and 3 errors (Qdrant client double, Ollama; KR-52, KR-56), `x_integration_queueing` 4 (Kafka and RabbitMQ worker wiring; KR-53), `x_integration_distributed` 3 failed and 5 errors (Redis, PostgreSQL driver; KR-54), `x_unit_runtime` 1 (KR-55), `x_e2e_rag` 1 (KR-56). Status PENDING; the proof route is Operator decision OD-AF-45.
  - KR-47 to KR-51 (11, OUT): `x_qualification_enterprise_campaign` 11, tests of the ECS enterprise campaign (OD-AF-45).
  - KR-57 is registered FIXED (stale test repair, commit `eddc46167e`); its tests pass in the runs above.
- `eder_counters` exit 1: the counters read UNDISPOSED 6 (the six EDER rows), PARTIAL 7, `freeze_ready` false. Log sha256 `73475f05f81a9f026176dbc263a3ea1a7b9510590827ff260f0e4a45420023a1`.
- Skips are not evidence. A skipped test is not counted as passed anywhere in this index.
- A red run in this list is evidence of the red state at M3; it is not evidence that the red case is acceptable. Only the register and its Operator decision say what is accepted.

## 7. CI runs at M3

All on head `026479a835588a281517cf302e390e6770b725bc`, conclusion success when read.

| Run | Workflow | Note |
| --- | --- | --- |
| 50853932454 | Regression gate (push) | artifact `governance-fast-026479a835588a281517cf302e390e6770b725bc-50853932454-1`, sha256 `1e27c4a39c1b9aa0aa2bcf4a6e1fcb876a888d68e174832f522f056f9df716c8`; JUnit `governance-fast` 4936 tests, 0 failures, 2 skipped, sha256 `a485969b3462cab10744d25ad4b4e17255946523386476567d21ef95edc07f17`; JUnit `adas-tests` 1833 tests, 0 failures, sha256 `7b2dc4998f3d3c1ccec4a72ad8a3feca4619ca535a40ab0d875df20aba7c1efb` |
| 50854742120 | ci full | shard run that carries the gate tests named in the verdicts |
| 50854163421 | pt_b01 | JUnit files dup_x 44, roadmap_replay_x 1, tenant_x 222, trace_x 743 tests, 0 failures |
| 50854169213 | pt_b02 | JUnit harness_01 134 tests, 0 failures |
| 50854175555 | pt_v03 | JUnit ebh_5 248 and harness_01 134 tests, 0 failures |
| 50854181566 | ENT-AUDIT FULL | status PASS, exit 0, certifying run yes, 91 planned, 91 executed, 0 skipped; report sha256 `d6e650dab2009be8b5c015f7239dfe83a2f0ae1822600e8fe7155755f88524a9` (json), `29ff7a62a0105d2a739be0d05e00cf7fdd360f30426e17745fe912d180c6e5f6` (md); baseline `38db01540ecb797108ae6d9a054f23205f96f675` |
| 50854187977 | FREEZE | certifying run, 91 planned, 91 executed, 0 skipped, report SHA = M3, baseline `38db01540ecb797108ae6d9a054f23205f96f675`; lists FRZ-AUD-10 as not exercised in `frz_coverage.v1.json` (see `AFS_W7_05_FRZ_AUD10_LIVE_RULESET_RECORD.md`) |
| 50853932421 | boundary-gates | success |
| 50853932697 | held-path-freeze | success |
| 50853932566 | manifest-drift | success |
| 50853932388 | enterprise-debt-register | success |
| 50868502521 | FREEZE (second run) | read 2026-12-21: conclusion success, head `026479a835588a281517cf302e390e6770b725bc`, created 2026-12-21T18:23:09Z, job `ent-audit-nightly` success (step `Enterprise audit run (FREEZE real)` 18:24:34Z to 18:40:12Z); artifact `ent-audit-nightly-FREEZE`, digest `sha256:40cd8d6a45bea4d74c8fd2ec7576a674ffe1dfe3ab738da69e20ff0c8f1f9e40`, 7163 bytes |

The JUnit sha256 values of the CI runs are taken from the downloaded artifacts of runs 50853932454, 50854163421, 50854169213 and 50854175555.

## 8. Additional runs at M3 (`hv_runs.txt`)

Five groups, all exit 0, 57 passed, run in the same clean checkout of M3 (each line of the log carries `sha=026479a8...`). Log sha256 `31ca1f01aae3b1379fa84c809724c5327a016551fa0f3332fe7521d21b7a04eb` (copy in `AFS_W7_05_M3_evidence/hv_runs.txt`).

| Run | Exit | Result line | Command (explicit files) | JUnit sha256 |
| --- | --- | --- | --- | --- |
| `hv_posture` | 0 | 4 passed in 1.14s | `uv run --no-sync python -m pytest tests/unit/agents/test_uaep_executor_sandbox_manager_posture.py -q -p no:randomly --junitxml=hv_posture.xml` | `73e5fa85e46a248501fa001ab8ad69aa72014afebe01ff4d79caed05a7349c23` |
| `hv_r9r3` | 0 | 11 passed in 7.62s | `uv run --no-sync python -m pytest tests/unit/runtime/architecture/test_gr10_r9_r3_canonical_topology_slot_mse.py tests/unit/runtime/architecture/test_gr10_r9_r2_mse_architecture_gates.py -q -p no:randomly --junitxml=hv_r9r3.xml` | `e5551657ce1b43c14892e65219bc9674930c0c75e59a34b69229f85b52a7c93d` |
| `hv_gca` | 0 | 12 passed in 2.13s | `uv run --no-sync python -m pytest tests/unit/applications/governed_contractor/test_prod_q_r1_r7_q_impl_01_dual_sqlite_restart_qualification_q2.py tests/unit/applications/governed_contractor/test_prod_q_r1_r7_q_impl_01_stable_create_invocation_identity.py -q -p no:randomly --junitxml=hv_gca.xml` | `2eaddd50a1a4cb0e3a56ac55e56adaef663dfabd310bc872148c4353d795c932` |
| `hv_ntprd08` | 0 | 9 passed in 15.58s | `uv run --no-sync python -m pytest tests/unit/architecture/test_rw_gates_production_only_bypass.py -q -p no:randomly --junitxml=hv_ntprd08.xml` | `b0af8c0cdbef19601b0eab9be7dcb08ef3992965424bb3083352d6650a751b91` |
| `hv_q18` | 0 | 21 passed in 16.41s | `uv run --no-sync python -m pytest tests/qualification/trace_x/test_trace_x_p4_r2_qualification_gates.py -q -p no:randomly --junitxml=hv_q18.xml` | `5b6de9fb5c788b6d114466f677470064e25cb62c632cb1342ae1b2110e16a59b` |

An earlier attempt of the groups `ntprd08`, `r9r3` and `posture` ended with exit 4 and `no tests ran`: a command-line error, 0 tests collected. It is not evidence of anything; its log (`hv_runs_usage_error.txt`) sha256 is `f5da765c74d43c1da6707d4ff67839c6a3fc29a70b64b1046cea51169ad514e8`.

## 9. Further runs at M3 (`inv_runs.txt`)

Four groups, all exit 0, 219 passed (15 + 115 + 6 + 83), run in the same clean checkout of M3 (each log line carries `sha=026479a8...`). Log sha256 `7eaa1a91085623dbe4c01c5d009b1dadf9362d3bdf9b810c7905f14fb3c63cc1` (copy in `AFS_W7_05_M3_evidence/inv_runs.txt`, line endings normalized to LF). The tests are listed as run; which invariants they bear on is a matter of the harness certification and is not stated here.

| Run | Exit | Result line | Command (explicit files) | JUnit sha256 |
| --- | --- | --- | --- | --- |
| `inv_08` | 0 | 15 passed in 4.44s | `uv run --no-sync python -m pytest tests/unit/runtime/architecture/test_eec1_execution_engine_cross_plane_certification.py -q -p no:randomly --junitxml=inv_08.xml` | `cdfce11574e0d1b85e7106510779d6f6c53ce2e9a991449fef51b5333078c07e` |
| `inv_27u` | 0 | 115 passed in 15.25s | `uv run --no-sync python -m pytest tests/unit/runtime/human/test_human_request_v2.py tests/unit/runtime/long_running/test_p16_delayed_resume_human_gate.py tests/unit/runtime/test_decision_human_review.py tests/unit/runtime/human/test_g5c1_hitl_resume_authorization.py tests/unit/runtime/nexus/tools/test_declarative_hitl_acceptance.py tests/unit/runtime/nexus/tools/test_afs_w3_22_p23_autonomy_human_required.py tests/unit/runtime/architecture/test_gr10_r11_r4_exact_proposal_correlation.py -q -p no:randomly --junitxml=inv_27u.xml` | `1ba8ebd7bc962930880bd3eb7ae9991f8c5a1ba734459fadb01e23598ef4c3b1` |
| `inv_27i` | 0 | 6 passed, 8 warnings in 2.46s | `uv run --no-sync python -m pytest tests/integration/runtime/long_running/test_long_running_scheduler_j4.py tests/integration/runtime/test_nexus_loop_human_request_v2.py tests/integration/runtime/test_declarative_policy_hitl_nexus_e2e.py -q -p no:randomly --junitxml=inv_27i.xml` | `e54ce1fff7d2ecc5d87cf11cdef3098709400159df54b4bcbe28a1c6e14143db` |
| `inv_2330` | 0 | 83 passed in 41.88s | `uv run --no-sync python -m pytest tests/unit/agents/test_vendor_import_guard_b24.py tests/unit/integrations/test_integration_circuit_breaker.py tests/unit/llm_adapters/test_resilience.py tests/unit/rag/ingest/test_ingest_sync_size_policy.py tests/unit/rag/retrievers/test_retriever_engine_resilience.py tests/unit/agents/authoring/test_shared_context_view.py tests/qualification/ce_01/test_ce_01_model_call_site_inventory.py tests/unit/applications/test_effective_profile_activation.py tests/unit/applications/test_harness_host_prepare_before_publish.py tests/unit/applications/test_production_capability_discovery_architecture_gate.py tests/unit/applications/test_production_capability_discovery_composition.py -q -p no:randomly --junitxml=inv_2330.xml` | `c3930612ce7afdad9cb5f87cc2fff297e7498cd6616da8351f0c69c858ab4e5d` |

## 10. Not claimed

- No statement here that the environment-bound red cases pass in a provisioned environment.
- No statement that any row, gate or the freeze is accepted or closed.
- The 2 skips of the CI gate and the local skips are not evidence of passing.

## 11. Evidence index of the closure flow (phase A, 2026-12-25)

Added by AFS-W7-05-P236 (specification at `origin/development` `1933c8794e`, section 1.8a rule 1). Sections 1 to 10 are unchanged and stay bound to M3 `026479a835588a281517cf302e390e6770b725bc`. States: implemented, verification pending, verified, decision pending, accepted. An entry is not a PASS. The closure worklist is in the [G2 readiness record](../../AFS_G2_01_CANDIDATE_GATES_RECORD.md), "Phase A record"; the runs still owed are in the [phase B run manifest](./AFS_W7_05_PHASE_B_RUN_MANIFEST.md). Paths below are relative to `docs/project/maintainers/qualification/` unless they are branches.

| # | Criterion | Content | State | Branch, commit or evidence |
| --- | --- | --- | --- | --- |
| E1 | AFS-W7-05; FRZ-DEBT-03, FRZ-CTR-06 | repair package 2 and F2 | implemented, verification pending | `afs-final-repair-package-2` `0acf45a0dd2b5463cde888f00a8f318235df892c` (PR 2317, open) |
| E2 | AFS-W7-05 (DF-222) | human decision store for three hosts and two templates | implemented, verification pending | `afs-w7-05-p235-hosts-imports` `8d58ed04c7b7b08a38a58a1ccbe5cd6600ae452d` |
| E3 | AFS-W7-05; FRZ-REG-09 (review finding 6) | absolute imports restored in three files | implemented, verification pending | same commit as E2 |
| E4 | FRZ-REG-05 | regeneration of derived inventories | not implemented (none of the five states) | closure worklist row 3 |
| E5 | N1, AFS-G2-01 | provisional G2 pin at `1ff543331f34402cf596a6374491bc7dd8adb8fc` | verification pending | OD-AF-71; commit `0acf45a0dd` |
| E6 | N9, AFS-W4-02 | OD-AF-12 for G2 `4b391807e539938e657ce26c9d7db6d03ec3a296` | accepted for that SHA only | OD-AF-67; `arch_freeze_program/operator_decisions/OD-AF-12-RB2-ACTIVATION-G8-2026-12-25.md` |
| E7 | FRZ-DEBT-03 | durability of the retained surfaces (decision; the row verdict is open) | accepted | OD-AF-60, OD-AF-63, OD-AF-67 |
| E8 | FRZ-HRN-08, CTR-04, REG-04, REG-09, DEBT-02, DOC-06, PLG-08 | scope rulings (points 2 and 4 to 10) | accepted | OD-AF-64, OD-AF-67 |
| E9 | AFS-W7-05 | lint residue of `f8085e40f4..4b391807e5` | accepted (decision); independent reading verification pending | OD-AF-68, OD-AF-69; hunk classification appendix beside the residue list |
| E10 | FRZ-FRZ-03 | `ci full` at `4b391807e5` | verified for that SHA only | run 51765087959, success |
| E11 | AFS-G2-01 | pull request checks at `0acf45a0dd` | verified for that SHA only | runs listed in manifest scope B3; `governance-fast` in 51801148320 |
| E12 | AFS-G2-01 | checkpoint at the earlier candidate `ac333eac83` (`ci full`, phase check, strict certification) | verified for that SHA only | readiness record; run 51457388850 |
| E13 | AFS-W6-01 to W6-13, N3, N5, N6 | M3 runs | verified for `026479a835` only; reuse by input equivalence not established | sections 1 to 9 above |
| E14 | AFS-W4-01 | PT-Q02 audit | verified for G2 `f8085e40` only; owed at the final G2 | `arch_freeze_program/audits/PT_Q02_W4_01_AUDIT_a73d15ab3_f8085e40f.md` |
| E15 | AFS-W7-05 (DF-223 to DF-230) | rule 4 classification proposals | decision pending | `arch_freeze_program/ARCH_FREEZE_DEFERRED_FINDINGS.md` |
| E16 | N2, N4, N7, N8, N10, N11, N12, N13 | final conditions | verification pending or decision pending | no new evidence recorded here |
