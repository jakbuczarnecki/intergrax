# AFS-W7-05 D1: HARNESS-FINAL records (scorecard, node table, external audit list)

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (AFS-W7-05).
Item: AFS-W7-05 (package D1). Subject: M3'''' = `62568be1ca2cd33e0d5365ce842372a41a72ce04`.

Status: these are carried-forward records, not certifications. **Re-certification at M3^5 pending** for every section below.
Nothing here marks a FRZ-HRN row PASS or changes a status. Source record:
`docs/project/maintainers/qualification/HARNESS_FINAL_CURRENT_HEAD_CERTIFICATION.md` (bound to START_HEAD `7bf97076`, code
baseline `3f799c13e27bf06c27eda661219c23fbd0db8e9e`, qualification evidence `6c084678fdd63617b2c5c051a3355315a938538c`).

## 1. A-Z scorecard (carried forward from section 4 of the source record)

Re-certification at M3^5 pending. Classification as read at the baseline above; 24 rows read `ENTERPRISE QUALIFIED`, 2 rows
read `OUTSIDE FROZEN PLATFORM SCOPE - WITH EVIDENCE`.

| Cap | Capability | Source classification | Residual named by the source |
|---|---|---|---|
| A | Canonical execution | ENTERPRISE QUALIFIED | 0 production bypass (harness_01) |
| B | ToolRuntime | ENTERPRISE QUALIFIED | invoker allowlist closed |
| C | Plugin runtime | ENTERPRISE QUALIFIED | no vendor branch in core |
| D | Plugin trust | ENTERPRISE QUALIFIED | fail-closed admission |
| E | Session persistence | ENTERPRISE QUALIFIED | split agent/task documented |
| F | Context engineering | ENTERPRISE QUALIFIED | legacy fallback non-prod only |
| G | Sandbox | ENTERPRISE QUALIFIED | dev profiles isolated |
| H | Background execution | ENTERPRISE QUALIFIED | harness-only runner documented |
| I | Scheduling | ENTERPRISE QUALIFIED | enterprise one-shot semantics |
| J | Observability | ENTERPRISE QUALIFIED | does not mint execution truth |
| K | Evidence | ENTERPRISE QUALIFIED | INV-12 satisfied |
| L | Governance | ENTERPRISE QUALIFIED | separation gates |
| M | Memory | ENTERPRISE QUALIFIED | mem qual suites |
| N | Agent / multi-agent | ENTERPRISE QUALIFIED | topology governance to GOV-X2 scope |
| O | HITL | ENTERPRISE QUALIFIED | INV-27 |
| P | Artifacts | OUTSIDE FROZEN PLATFORM SCOPE - WITH EVIDENCE | global retention/versioning to STATE-X |
| Q | Secrets | ENTERPRISE QUALIFIED | tenant refs |
| R | RAG / search | ENTERPRISE QUALIFIED | tenant filters |
| S | Model runtime | ENTERPRISE QUALIFIED | CONFIG-X vendor matrix later |
| T | Runtime inspection | ENTERPRISE QUALIFIED (`inspect_01`) | not all domains expose reads |
| U | Runtime control | ENTERPRISE QUALIFIED | transport parity partial to CTRL-X; see R21g in `AFS_W7_D1_R21_RULING_RECORDS.md` |
| V | Host/API/SDK/MCP | ENTERPRISE QUALIFIED | Tier-3 Nexus imports = 0 |
| W | Developer experience | OUTSIDE FROZEN PLATFORM SCOPE - WITH EVIDENCE | plugin scale testing |
| X | Capability catalog | ENTERPRISE QUALIFIED | STRONG baseline |
| Y | Resilience | ENTERPRISE QUALIFIED | unified CB ops to CTRL-X |
| Z | Enterprise security | ENTERPRISE QUALIFIED | dev auth bypass non-prod only |

OPEN - E: no row above was re-run as a scorecard at M3'''' or M3^5. The cells that point at a later owner (P to STATE-X, S to
CONFIG-X, U and Y to CTRL-X) are carried, not closed.

## 2. Per-mechanism node table (FRZ-HRN-03..07)

Source: `enterprise_campaign/ECS-S3-09/FRZ_HRN_03_07_NODE_MAP.jsonl`, collected at `e1214d12ed70fa8330d3bbb82dfb12d964986ebf`.
The source record states that the HRN-04 assignment is the producer's own (the source record section 7 names no test) and that
HRN-07 has no test (SUPERSEDED). Re-certification at M3^5 pending. 2026-12-24: See the run index at 9d91c8120c.

| Mechanism (test directory under `tests/qualification/`) | HRN-03 | HRN-04 | HRN-05 | HRN-06 | HRN-07 | Run at M3'''' (local evidence) |
|---|---|---|---|---|---|---|
| `harness_01` | 127 | 70 | - | - | - | P9a: 127 passed |
| `harness_02` | - | 18 | - | - | - | P9b: 18 passed |
| `plug_03` | 18 | - | - | - | - | 18 passed |
| `plug_04` | 4 | - | - | - | - | 4 passed |
| `host_01` | - | 14 | - | - | - | OPEN - E (not run) |
| `ce_01` | - | - | 15 | - | - | OPEN - E (not run) |
| `sched_01` | - | - | 20 | 20 | - | OPEN - E (not run) |
| `bg_01` | - | - | 22 | 22 | - | OPEN - E (not run) |
| `session_01` | - | - | 26 | 26 | - | OPEN - E (not run) |
| Row total | 149 | 102 | 83 | 68 | 0 | |

- The map is a collection at `e1214d12`, not a result. A node present there may have been renamed or removed by M3''''.
  OPEN - E: a collection at the final pin closes that. Superseded 2026-12-21: the five `OPEN - E (not run)` mechanisms ran at M3, see section 5.2.
- The M3'''' runs that did execute (harness_01, harness_02, plug_03, plug_04) cover HRN-03 fully by node count (149 of 149) and
  HRN-04 partly (88 of 102; host_01 missing). HRN-05 and HRN-06 have no executed node at M3''''.
- HRN-07: 0 nodes; the checklist row text (no open external-audit debt) rests on the list in section 3.

## 3. External audit (DeepSeek) findings list

Re-certification at M3^5 pending. 2026-12-24: See the run index at 9d91c8120c.

- The original external audit text is not in the repository. A search of the qualification tree finds only: the roadmap statement
  that such findings only motivate work (`docs/project/maintainers/plans/PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md` line 28), the row text FRZ-HRN-07 ("No open DeepSeek harness audit
  debt; vendor name in LLM config only - SUPERSEDED"), and `enterprise_campaign/ECS-S5-27/followup_dw3/DW3_INDEPENDENT_VERIFICATION.md:71` (FRZ-HRN-07 "STILL BLOCKED").
  Superseded 2026-12-21 (OD-AF-41 ruling 6): the Operator withdrew the audit text as a source and accepted the disposition list below as the list for FRZ-HRN-07; the earlier "OPEN - D" no longer applies. Per-item SHAs are in section 5.4.
- The only classification in the repository is section 15 of the source record. It is a gap reconciliation, not a per-finding
  list, and carries no SHA per item:

| Item (source record section 15) | Classification in the source | Owner |
|---|---|---|
| HARNESS_TOP_TIER_GAP_AUDIT baseline PARTIAL rows | CLOSED - current-head evidence (W4-W8, SCHED-01, CE-01, EBH-3/4, TR-01, SESSION-01) | HARNESS |
| CE-02 compaction initiative | TRACKED FREEZE DEBT | CE-02; assigned to PDC-X by ADR-PDC-02 and DP-38; closure record `AFS_W7_05_CE02_CLOSURE_RECORD.md`; the earlier "FRZ-DEBT-04 (R14)" pointer is not borne out, the R14 list holds no CE-02 entry |
| Runtime Invariant Service roadmap GAP | CLOSED - current-head evidence (`intergrax/runtime/invariants/`) | HARNESS |
| Global backup/restore | TRACKED FREEZE DEBT | STATE-X |
| Cross-platform tenant | TRACKED FREEZE DEBT (as the source classified it) | TENANT-X; since closed: `TENANT_X_CROSS_PLATFORM_TENANT_ISOLATION_CERTIFICATION.md` records TENANT-X-FINAL CLOSED / independently accepted at `5ccb72fccd4e3820ebdc9c18008afe6f7d59f558`. The source row is a historical classification and is not re-rated here. |

- Section 16 of the source: IN-SCOPE BLOCKER 0, ENVIRONMENT/TEST ISSUE 0, unclassified 0 (as of the baseline).
- The matrix delta for FRZ-HRN-07 ("a per-finding list with disposition and SHA ... no per-finding list exists and the row has
  no SHA") is therefore not met by this record: this list has dispositions per item and no SHA per item. Superseded 2026-12-21: section 5.4 gives a SHA per item.

## 4. OD-AF-42 restatements (rulings 3 to 9; narrowing, not evidence)

Source: [OD-AF-42](../operator_decisions/OD-AF-42-W7-HARNESS-SCOPE-AND-SECRET-RULINGS-2026-12-21.md) (Operator, 2026-12-21). Full text with file, line and test evidence:
`docs/project/maintainers/qualification/HARNESS_FINAL_CURRENT_HEAD_CERTIFICATION.md`, section "OD-AF-42 restatements (AFS-W7-05)". No row of section 1 changes
classification and no FRZ-HRN row changes status; re-certification at M3^5 stays pending.

- Row N (topology governance) and row Y (unified circuit breakers): outside freeze scope. What works: bounded topology execution with a mandatory slot
  MSE check; three separate circuit breakers (integrations, RAG retriever, LLM adapters). What does not: governed topology proposal and acceptance; one shared breaker.
- Rows T (inspection) and X (capability catalog): library capabilities; no production host wires `RuntimeInspectionService` or the capability discovery composition.
- INV-4: limited to hash verification of the model input; no declared reconstruction level per request (gap outside the freeze).
- INV-17: the agent-turn surfaces of CE-01 section 5; other model calls are in the gate inventory (`tests/qualification/ce_01/test_ce_01_model_call_site_inventory.py`).
- INV-23: vendor names allowed in contracts; vendor SDK types prohibited.
- INV-30: residual risk accepted by the Operator for the freeze: no sandboxed parse or content scanner for RAG (size limit only) and no visibility check in
  shared context (a reader sees all keys).

## 5. Re-audit at M3 (2026-12-21, append-only)

Subject: M3 = `026479a835588a281517cf302e390e6770b725bc`. Sections 1 to 4 above stay as history. This section adds M3 run references; it marks no FRZ-HRN row PASS and changes no status or requirement. Runs are local JUnit runs at M3 with explicit paths (digests in 5.3). A row without a cited run was not re-run as a row by this record.

### 5.1 A-Z scorecard at M3

| Cap | Classification (unchanged, as in section 1) | Run references at M3 |
|---|---|---|
| A | ENTERPRISE QUALIFIED | `harness_01_0` 134 passed (production bypass gates) |
| B | ENTERPRISE QUALIFIED | `harness_01_0` invoker gates; `toolprov_0` 276 (4 skipped) and `toolprov_1` 223 passed |
| C | ENTERPRISE QUALIFIED | `plug_03_0` 18, `plug_04_0` 4, `harness_01_0` vendor SDK import gates |
| D | ENTERPRISE QUALIFIED | `g_apps` (61 passed): `test_rw_plg05_strict_host_wiring_refuses_altered_installed_plugin_file` in `tests/unit/applications/test_rw_plg05_strict_composition_installed_digest.py`; `pdcx_4`: `test_d6_r016_strict_discovery_without_a_trust_policy_fails_closed` in `tests/qualification/pdc_x/d6/test_d6_plugin_provenance.py`. These nodes exercise fail-closed plugin trust paths; they are not a proof of the whole row |
| E | ENTERPRISE QUALIFIED | `session_01_0` 26 passed |
| F | ENTERPRISE QUALIFIED | `ce_01_0` 20, `ce_02_0` 21 passed |
| G | ENTERPRISE QUALIFIED | `x_integration_runtime`: `test_uaep_sandbox_tool_gateway` passed; `hv_posture` (clean checkout at M3): 4 passed, JUnit sha256 `73e5fa85e46a248501fa001ab8ad69aa72014afebe01ff4d79caed05a7349c23` (the `test_uaep_executor_sandbox_manager_posture` file) |
| H | ENTERPRISE QUALIFIED | `bg_01_0` 22 passed |
| I | ENTERPRISE QUALIFIED | `sched_01_0` 20 passed |
| J | ENTERPRISE QUALIFIED | `pdcx_1` (264 passed): `tests/qualification/pdc_x/xd/test_xd_11_observability.py` (14 nodes: mandatory operations emit canonical trace or evidence). It exercises emission; it has no node for the row limit "does not mint execution truth" |
| K | ENTERPRISE QUALIFIED | `invrt` `test_background_causal_evidence_admission_paths` (11) |
| L | ENTERPRISE QUALIFIED | `gr12_0` 86 and `gr12_1` 53 passed |
| M | ENTERPRISE QUALIFIED | `x_qualification_memory_behavior` 5 passed |
| N | ENTERPRISE QUALIFIED | `gr12_0`, `gr12_1`; `hv_r9r3` (clean checkout at M3): 11 passed (the `r9_r3` and `r9_r2` MSE files), JUnit sha256 `e5551657ce1b43c14892e65219bc9674930c0c75e59a34b69229f85b52a7c93d` |
| O | ENTERPRISE QUALIFIED | INV-27 is mapped path by path in the certification (section "AFS-W7-05 re-audit at M3") and in section 5.6; it is not called covered as a whole, and three absence paths have no node (an unanswered request with no timeout, an abandoned or cancelled request, and any path other than the UAEP tool path and the scheduler) ; 2026-12-22: OD-AF-47 ruling 7 accepts these three paths as residual risk on the M3 probes (`AFS_W7_10_INV27_PROBES_M3_evidence/`; observed at 026479a8, to be repeated at the new M3) ; 2026-12-24: Repeated at `9d91c8120c83b6de36e1d7f164f78e351ee97002`: 35 passed (non-run evidence record, section A). |
| P | OUTSIDE FROZEN PLATFORM SCOPE - WITH EVIDENCE | `state_x_0..3`: 135, 440 (5 skipped), 88, 90 passed |
| Q | ENTERPRISE QUALIFIED | `pdcx_1`: `tests/qualification/pdc_x/d6/test_d6_secrets.py` (23 nodes: late secret resolution, static raw-secret gate, log and trace leak scan). It has no node of its own for "tenant refs" |
| R | ENTERPRISE QUALIFIED | `x_unit_rag`: the two cited nodes passed (`pgvector` case skipped) |
| S | ENTERPRISE QUALIFIED | `config_x_0` 24, `config_x_1` 43, `config_x_2` 132 passed |
| T | ENTERPRISE QUALIFIED | `inspect_01_0` 97 passed |
| U | ENTERPRISE QUALIFIED | `invapp`: the three cancel-parity nodes passed; `ctrl_x_0` 79 passed |
| V | ENTERPRISE QUALIFIED | `host_01_0` 20; `mcp_server_x_0` 109 and `mcp_server_x_1` 74 passed |
| W | OUTSIDE FROZEN PLATFORM SCOPE - WITH EVIDENCE | classified outside the frozen platform scope in section 1; no node is cited at M3 and none is claimed |
| X | ENTERPRISE QUALIFIED | `inv_2330` (83 passed, section 5.6): `tests/unit/applications/test_production_capability_discovery_composition.py` (14 nodes) and `tests/unit/applications/test_production_capability_discovery_architecture_gate.py` (3 nodes), 0 failed. The limit text of section 4 (no production host wires the discovery composition) is not re-assessed by this entry |
| Y | ENTERPRISE QUALIFIED | `inv_2330`: `tests/unit/integrations/test_integration_circuit_breaker.py` (2 nodes), `tests/unit/rag/retrievers/test_retriever_engine_resilience.py` (4) and `tests/unit/llm_adapters/test_resilience.py` (3), 0 failed; these are the files for the three separate breakers named in section 4 (whether every node concerns a breaker was not checked). One shared breaker is not claimed |
| Z | ENTERPRISE QUALIFIED | `sec` 21 passed |

The later-owner pointers of section 1 (P to STATE-X, S to CONFIG-X, U and Y to CTRL-X) are carried, not closed. The text "OPEN - E: no row above was re-run" in section 1 is superseded for the rows with a run above.

### 5.2 Per-mechanism node table at M3

The HRN assignment columns of section 2 are the collection at `e1214d12ed70fa8330d3bbb82dfb12d964986ebf` and are not recomputed here. The M3 run counts replace the column "Run at M3''''":

| Mechanism | Run at M3 | Result |
|---|---|---|
| `harness_01` | `harness_01_0` | 134 passed (the collection at `e1214d12` had 127 nodes in HRN-03) |
| `harness_02` | `harness_02_0` | 18 passed |
| `plug_03` | `plug_03_0` | 18 passed |
| `plug_04` | `plug_04_0` | 4 passed |
| `host_01` | `host_01_0` | 20 passed (the map had 14 in HRN-04) |
| `ce_01` | `ce_01_0` | 20 passed (the map had 15 in HRN-05) |
| `sched_01` | `sched_01_0` | 20 passed |
| `bg_01` | `bg_01_0` | 22 passed |
| `session_01` | `session_01_0` | 26 passed |

GOV-X2 run (HRN-04 reference): `gr12_0` 86 and `gr12_1` 53 passed. STATE-X run (HRN-05 and HRN-06 reference): `state_x_0` 135, `state_x_1` 440 (435 passed, 5 skipped), `state_x_2` 88, `state_x_3` 90. HRN-07 has no node by design.

### 5.3 JUnit digests (sha256 of the XML file; tests / failures / errors / skipped)

| Run | Tests | Fail | Err | Skip | sha256 |
|---|---|---|---|---|---|
| `invapp` | 109 | 0 | 0 | 0 | `78d75703286c3a308c98987072c08aa911a914358606819df514d685822fa041` |
| `invarch` | 39 | 0 | 0 | 0 | `512ecd50f9274890362580fed3c655633886a1fa394ada84b2f76f379d5b503c` |
| `invuarch` | 25 | 0 | 0 | 0 | `1a29c2dd326dfc2c759c6487838677df1be86659153e37da0d9d4091d1b6913c` |
| `invdist` | 26 | 0 | 0 | 0 | `715a330b840d7eed3ada720000fe409d0e073390c4e8d4135fe32aa9adda5cfa` |
| `invcat` | 12 | 0 | 0 | 0 | `7c23c8d2c5c2e48cc6bfa90d261d0d53fee6d8670eb7d1421eb6ebd9a2e53091` |
| `invint` | 3 | 0 | 0 | 0 | `38a6856e5c7f61f07cb32adef299f27e3d09916344e317f81fb172dc445f814a` |
| `invrt` | 480 | 0 | 0 | 0 | `d868af363e3816bbd2daa520077f9b3172c6d80ef558d39cf57382b47d2f2ec0` |
| `harness_01_0` | 134 | 0 | 0 | 0 | `2cbe98bcb59a6fd7d6aea80ae14dc248827bb94d9a1c7d3876679715cc28cf74` |
| `harness_02_0` | 18 | 0 | 0 | 0 | `45131f5f067d31d26e6557aec9e939f53e494d06c876eb9f63490c06e33d05d5` |
| `ce_01_0` | 20 | 0 | 0 | 0 | `6b1bc9adde7262f67766d99ff80682421502b037754de1dfbce85afed8fe8b32` |
| `ce_02_0` | 21 | 0 | 0 | 0 | `28821bf5543a39acb02e7294ab099198533443b1bc3d53728efde5d09d0d73ac` |
| `plug_03_0` | 18 | 0 | 0 | 0 | `88688b9ff75d61836ec07f43fba8618d87a5ffaa39d7783b76a2e302f6695dc0` |
| `plug_04_0` | 4 | 0 | 0 | 0 | `1613ae76180ac853b3871c05a13f223febd47ed3d1380d5f76aac15e7348328d` |
| `host_01_0` | 20 | 0 | 0 | 0 | `529c9030906b8fab692cf9966b18d60bad093f51f85b31d34140321f7a0560f5` |
| `sched_01_0` | 20 | 0 | 0 | 0 | `92d728d0a1b6d697f929f21b0d6851c5452016ed7a3f067c3acd96ab20c3cfa3` |
| `bg_01_0` | 22 | 0 | 0 | 0 | `dd4b42d11aaf245e43099546750ee8a3d640118efde63ea509f04de316983c90` |
| `session_01_0` | 26 | 0 | 0 | 0 | `f519eeee81ec52faef806a94e1c85f610ea416e34fe58678d0e7a467d56d3de9` |
| `state_x_0` | 135 | 0 | 0 | 0 | `f89c516247d6f3f09c95a88e06ff05c7062e0ba208c401d8b9f293e18370b465` |
| `state_x_1` | 440 | 0 | 0 | 5 | `be8da1fe96758200cfb9868d3eb7784b0c6c503267a5732e26aed9ab4234899b` |
| `state_x_2` | 88 | 0 | 0 | 0 | `d830130827141849b6498558e03ed8454ce6b57bda38a5fe4c9b73ad6132e7ba` |
| `state_x_3` | 90 | 0 | 0 | 0 | `71574c9eac28b261039b856070d49fc85047a681a635abf1167c2a428ef8c2d3` |
| `gr12_0` | 86 | 0 | 0 | 0 | `7d9f368770df683213c373d514342683c79629b9c2ac13eef097694858b538ac` |
| `gr12_1` | 53 | 0 | 0 | 0 | `c324d936b496f487061cda09e845323c4833a4e3a465d1112e49f6069f5a1813` |
| `strategy_0` | 74 | 0 | 0 | 0 | `89891347e5334a37113e8aee552861920bbe1c115bf70dcba2fd625cf8f2d91e` |
| `strategy_1` | 121 | 0 | 0 | 0 | `43b7c82d2e94f641d7e3fa78982e60d0c905f67dc090faf982253003c269423c` |
| `ctrl_x_0` | 79 | 0 | 0 | 0 | `2263d50cad6d799002b65170c479ed153d6f69dd9986bd99493a0d823b8afd27` |
| `config_x_0` | 24 | 0 | 0 | 0 | `90cc8e3a7a5e742c04a2d4d76f471ee955a1bd24d84286dee10123d40aa645ae` |
| `config_x_1` | 43 | 0 | 0 | 0 | `77fff8e4040a807adc4071f3095f2c7f0ec5adc4c6968ed1bb8965041a70eedb` |
| `config_x_2` | 132 | 0 | 0 | 0 | `7492e504725744bb481ebd1e7607160fbc30a312934563831e6e74560384f4f8` |
| `inspect_01_0` | 97 | 0 | 0 | 0 | `da95d528741498088bd742da7eeee6531c5a5b4c5a94d27e157491ec829e47b7` |
| `sec` | 21 | 0 | 0 | 0 | `c63645332c47b733d06f0d50b92450f24cd00b8d5eae7a337bfd6859ed5f322a` |
| `rt` | 53 | 0 | 0 | 0 | `7879ae3bd65eb2d92d1edfb6d8c94c0de37ef5d754bbe668f91a217246bec585` |
| `toolprov_0` | 276 | 0 | 0 | 4 | `da2954f56064b6d4a67a87d6d2d3eb8ff426f7e2d52ef92069bb8f5e1e7eb76d` |
| `toolprov_1` | 223 | 0 | 0 | 0 | `fce272356b9fc2417ca51c1b030e827fe542041fab3252699309260217b7bf84` |
| `mcp_server_x_0` | 109 | 0 | 0 | 0 | `d6b93ca9f930c72c44d303aeee702a3b458cc4f8bdfdc53bde39f93a8afcc1de` |
| `mcp_server_x_1` | 74 | 0 | 0 | 0 | `4c6b98c1c332f30cc4848f0caf0758651c58f0fa1b75c55ce615d04c4b80f7f2` |
| `tenant_x_0` | 222 | 0 | 0 | 0 | `ce2ce0785c7e795e999009f7bb836d8074cd94f521a6623edb989f20c3fa17b5` |
| `pdcx_3` | 333 | 0 | 0 | 0 | `ca9c0918cd9c6bd45e7f42c94658575da70987d8086fb8d4925579309798c5ac` |
| `pdcx_4` | 235 | 0 | 0 | 0 | `703f8963c73d7f5a5582e0b18bacfdef911717d180ba332b0bda1a189bd06cc8` |
| `x_qualification_memory_behavior` | 5 | 0 | 0 | 0 | `1655fe297b665b3c4c37455d6b51660739e62fbdea988bee3e4e62db705834dd` |
| `x_unit_rag` | 595 | 0 | 0 | 3 | `7fff2b37892c100b4f3112f214c6db1b1093c847c25dfec3066ca28a2af2e404` |
| `x_integration_runtime` | 92 | 0 | 0 | 11 | `219f26ca4886ee3f5b52ca4917b97cf805a7c244d28985c38ea1a9305eff984c` |
| `x_conformance_runtime` | 92 | 0 | 0 | 0 | `9a070d79d2a8a6c818ae42cec0d3d4ff965bd065db5d7f03164cdeb8ff871011` |
| `g_agents` | 4 | 0 | 0 | 0 | `a00e25fec04b5493f0d0bad1cb3600fc28af711d6a962223bbc2a84a489027d2` |

Runs outside this table (`x_unit_runtime`, `x_integration_queueing`, `x_e2e_rag`, `x_integration_rag`, `x_integration_distributed`, `x_qualification_enterprise_campaign`, `eder_counters`) had failures in environment-bound areas and are cited by no row here.

### 5.4 External audit list with SHAs (replaces "no SHA per item")

Each item was checked by the M3 runs below (tree state `026479a835588a281517cf302e390e6770b725bc`); the classification text is the source's and is not re-rated. Source record SHAs: code baseline `3f799c13e27bf06c27eda661219c23fbd0db8e9e`, qualification evidence `6c084678fdd63617b2c5c051a3355315a938538c`.

| Item | SHA bound | Evidence at that SHA |
|---|---|---|
| HARNESS_TOP_TIER_GAP_AUDIT baseline PARTIAL rows (CLOSED - current-head evidence) | `026479a835588a281517cf302e390e6770b725bc` | `harness_01_0` 134, `harness_02_0` 18, `sched_01_0` 20, `ce_01_0` 20, `session_01_0` 26 (and the W4-W8, EBH-3/4 and TR-01 areas only as far as the runs in 5.3 reach) |
| CE-02 compaction initiative (TRACKED FREEZE DEBT) | `026479a835588a281517cf302e390e6770b725bc` | `ce_02_0` 21 passed; closure record `AFS_W7_05_CE02_CLOSURE_RECORD.md`; remains tracked debt |
| Runtime Invariant Service roadmap GAP (CLOSED - current-head evidence) | `026479a835588a281517cf302e390e6770b725bc` | `invrt` 480, `invarch` 39, `invapp` 109 passed; package `intergrax/runtime/invariants/` present |
| Global backup/restore (TRACKED FREEZE DEBT) | `026479a835588a281517cf302e390e6770b725bc` | `state_x_0..3` (STATE-X runs, 5.2); remains tracked debt |
| Cross-platform tenant (historical classification) | `5ccb72fccd4e3820ebdc9c18008afe6f7d59f558` (TENANT-X-FINAL, per the TENANT-X certification) and `026479a835588a281517cf302e390e6770b725bc` | `tenant_x_0` 222 passed at M3 |

OD-AF-41 ruling 6 accepts this list for FRZ-HRN-07; the status of the row is not changed by this record.

### 5.5 Later runs at M3 (2026-12-21, clean checkout at `026479a835588a281517cf302e390e6770b725bc`, exit 0)

| Run | Path | Tests | Fail | sha256 |
|---|---|---|---|---|
| `hv_posture` | `tests/unit/agents/test_uaep_executor_sandbox_manager_posture.py` | 4 | 0 | `73e5fa85e46a248501fa001ab8ad69aa72014afebe01ff4d79caed05a7349c23` |
| `hv_q18` | `tests/qualification/trace_x/test_trace_x_p4_r2_qualification_gates.py` | 21 | 0 | `5b6de9fb5c788b6d114466f677470064e25cb62c632cb1342ae1b2110e16a59b` |
| `hv_r9r3` | `tests/unit/runtime/architecture/test_gr10_r9_r3_canonical_topology_slot_mse.py`, `test_gr10_r9_r2_mse_architecture_gates.py` | 11 | 0 | `e5551657ce1b43c14892e65219bc9674930c0c75e59a34b69229f85b52a7c93d` |
| `hv_gca` | the `test_impl01_*` and `test_q2_*` files of `tests/unit/applications/governed_contractor/` | 12 | 0 | `2eaddd50a1a4cb0e3a56ac55e56adaef663dfabd310bc872148c4353d795c932` |
| `hv_ntprd08` | `tests/unit/architecture/test_rw_gates_production_only_bypass.py` | 9 | 0 | `b0af8c0cdbef19601b0eab9be7dcb08ef3992965424bb3083352d6650a751b91` |

The earlier command-line attempt with 0 tests is not evidence and is not cited. In 5.1, rows G and N and the INV-4 note in the certification are updated from these runs. The INV-8, INV-23, INV-27 and INV-30 runs of 5.6 supersede this sentence's earlier wording that those nodes were in no M3 run.

### 5.6 Invariant runs at M3 (2026-12-21, clean checkout at `026479a835588a281517cf302e390e6770b725bc`, exit 0)

| Run | Paths | Tests | Fail | sha256 |
|---|---|---|---|---|
| `inv_08` | `tests/unit/runtime/architecture/test_eec1_execution_engine_cross_plane_certification.py` | 15 | 0 | `cdfce11574e0d1b85e7106510779d6f6c53ce2e9a991449fef51b5333078c07e` |
| `inv_27u` | `test_human_request_v2`, `test_p16_delayed_resume_human_gate`, `test_decision_human_review`, `test_g5c1_hitl_resume_authorization`, `test_declarative_hitl_acceptance`, `test_afs_w3_22_p23_autonomy_human_required`, `test_gr10_r11_r4_exact_proposal_correlation` | 115 | 0 | `1ba8ebd7bc962930880bd3eb7ae9991f8c5a1ba734459fadb01e23598ef4c3b1` |
| `inv_27i` | `test_long_running_scheduler_j4`, `test_nexus_loop_human_request_v2`, `test_declarative_policy_hitl_nexus_e2e` | 6 | 0 | `e54ce1fff7d2ecc5d87cf11cdef3098709400159df54b4bcbe28a1c6e14143db` |
| `inv_2330` | the OD-AF-44 files for INV-23 and INV-30 (vendor import guard, circuit breaker, LLM resilience, ingest size policy, retriever resilience, shared context view, CE-01 call-site inventory, effective profile activation, harness host prepare-before-publish, production capability discovery) | 83 | 0 | `c3930612ce7afdad9cb5f87cc2fff297e7498cd6616da8351f0c69c858ab4e5d` |

The same four runs are indexed in `AFS_W7_05_M3_RUN_INDEX.md` section 9 (command, exit code, JUnit digest). INV-27 is mapped path by path in the certification row; it is not called covered beyond what the test bodies assert, and three absence paths have no node. Update 2026-12-22: probes for the three paths are published in [`AFS_W7_10_INV27_PROBES_M3_evidence/`](AFS_W7_10_INV27_PROBES_M3_evidence/README.md) (35 passed at M3, not tests in the suite), and OD-AF-47 ruling 7 accepts the paths as residual risk on them (`docs/project/maintainers/qualification/arch_freeze_program/operator_decisions/OD-AF-47-W7-CLOSURE-SCOPE-AND-LIMITATION-RULINGS-2026-12-22.md`). The probe result is observed at 026479a8, to be repeated at the new M3 (OD-AF-48).

## 6. A-Z scorecard at 9d91c8120c (2026-12-24, append-only)

Subject: `9d91c8120c83b6de36e1d7f164f78e351ee97002`. This commit is the M3 candidate and is not pinned as M3 at the time of writing; the statement is for this SHA only. It rates no row, marks no FRZ-HRN row PASS and changes no status or requirement. No test was run for this section. Item: AFS-W7-05-P99.

### 6.1 Classifications

The classifications of section 4 of the certification (`HARNESS_FINAL_CURRENT_HEAD_CERTIFICATION.md`) are unchanged: the classification column of rows A-Z is identical at `026479a835588a281517cf302e390e6770b725bc` and at this SHA. The evidence or limit text of rows G, M, R and U differs (run notes dated at the previous M3).

The requalification scope record (`AFS_W7_M3_9D91C812_REQUALIFICATION_SCOPE.md`, `changed_files.tsv`) maps four changed product files to the harness family. None alters what a row A-Z classifies:

- `agents/lab/mock_agents.py`: lab mock agents take a `TaskEnvelope` in `can_handle`.
- `intergrax/agents/authoring/stub_llm.py`: adds the opt-in `OfflineStubHost`.
- `intergrax/runtime/nexus/context/context_builder.py`: adds the read-only property `source_trust_score`.
- `intergrax/runtime/hooks/parity.py`: the declared coverage of `BEFORE_LLM_INFERENCE` goes from WIRED to NOT_WIRED (the hook modules that raise it did not change). No row of section 4 names hook coverage.

Product files mapped only to other families were not examined here.

### 6.2 Run references

The run references of section 5.1 are read against the runs of the same names in `AFS_W7_05_9D91C812_RUN_INDEX.md` (branch `afs-w7-05-p70-run-index`, commit `2767e7304731afb86bbdded982fa1ef046fc3fde`; "index" below), with these corrections:

- `hv_posture`, `hv_r9r3` and `inv_2330` are not run names of the index.
- `ci full` 51553389970 (attempt 2, success) has no uploaded artifact, so no per-node result was read. "ci full" below means: the file carries the `gate` mark (for `tests/unit/llm_adapters`, set by its `conftest.py`), lies in a shard of `.github/workflows/unit-tests.yml` at this SHA, and that shard job succeeded.
- A run of the same name does not always hold the same files as at the previous M3 (`run_scopes.txt` of both indexes): `toolprov_0` lacks 10 files, `toolprov_1` 6, `invrt` 4, `invapp` 2 (among them the cancel-parity file of row U). Each of these files is `gate`-marked under `tests/unit`, so selected by `ci full`.
- Index section 4: the runs `bg_01_0`, `config_x_1`, `host_01_0`, `inspect_01_0`, `invrt`, `mcp_server_x_1`, `sec`, `session_01_0`, `state_x_2`, `state_x_3` and `x_qualification_memory_behavior` ended with a modified tree, so their tree was not exactly this SHA.

| Row | Run name | Result at 9d91c8120c | Source |
|---|---|---|---|
| A | `harness_01_0` | 134 passed | index |
| B | `harness_01_0`; `toolprov_0`; `toolprov_1` | 134 passed; 159 passed, 4 skipped; 192 passed | index |
| C | `plug_03_0`; `plug_04_0`; `harness_01_0` | 18; 4; 134 passed | index |
| D | `g_apps`; `pdcx_4` | 61; 235 passed | index |
| E | `session_01_0` | 26 passed | index |
| F | `ce_01_0`; `ce_02_0` | 20; 21 passed | index |
| G | `x_integration_runtime`; `hv_posture` file | 81 passed, 11 skipped (reference substrate needs Linux/WSL2); file selected, job success | index; ci full, applications shard |
| H | `bg_01_0` | 22 passed | index |
| I | `sched_01_0` | 20 passed | index |
| J | `pdcx_1` | **red**: 5 failed, 259 passed (CK-DEPS 4, CK-BASETEMP 1); none of the failures is in the cited file; the five nodes passed on targeted re-runs | index, sections 5 and 8 |
| K | `invrt` | 443 passed | index |
| L | `gr12_0`; `gr12_1` | 86; 53 passed | index |
| M | `x_qualification_memory_behavior` | 5 passed | index |
| N | `gr12_0`, `gr12_1`; `hv_r9r3` files | 86, 53 passed; files selected, job success | index; ci full, runtime shard |
| O | INV-27 probes (not a suite run) | 35 passed (13 + 17 + 5); see 6.3 | non-run evidence record, section A |
| P | `state_x_0`..`state_x_3` | 135 passed; 434 passed, 6 skipped; **red**: 1 failed, 87 passed (CK-TREE); **red**: 1 failed, 89 passed (CK-TREE); both nodes passed on the restored tree (`proof_state_x`) | index, sections 5 to 8 |
| Q | `pdcx_1` | **red**, as row J; none of the failures is in the cited file | index |
| R | `x_unit_rag` | 592 passed, 3 skipped (the `pgvector` case among them) | index |
| S | `config_x_0`; `config_x_1`; `config_x_2` | 24; 43; 132 passed | index |
| T | `inspect_01_0` | 97 passed | index |
| U | `invapp`; `ctrl_x_0`; cancel-parity file | 86 passed, but the cancel-parity file is **not in this run**; 79 passed; file selected, job success | index; ci full, applications shard |
| V | `host_01_0`; `mcp_server_x_0`; `mcp_server_x_1` | 20; 109; 74 passed | index |
| W | none cited | no run; none claimed (outside frozen scope) | section 5.1 |
| X | `inv_2330` | **no run of this name**; its two discovery composition files are in `x_unit_applications`: 157 passed, 2 skipped (Redis unavailable) | index |
| Y | `inv_2330` | **no run of this name**; the three breaker files are selected, jobs success; `llm_adapters/test_resilience.py` is also in `llmad_1` (red: 4 CK-DEPS, none in that file) | ci full, integrations shard; index |
| Z | `sec` | 21 passed | index |

By row: 22 rows have green evidence for what 5.1 cites, from the run or source named above (for G, N, U and Y partly or wholly from `ci full` job results only); 3 rows cite a run that is red (J, P, Q); 1 row cites no run (W).

### 6.3 Row O

The three INV-27 probes were repeated at this SHA, 35 passed: `AFS_W7_05_9D91C812_NONRUN_EVIDENCE.md`, section A (branch `afs-w7-05-p71-nonrun-evidence`, commit `5eb703010a6962aecfd39922f7a37d9c232d8937`): `nexus_hitl` "13 passed", `external_operation_gate` "17 passed", `recovery_human_decision` "5 passed". The same section records that four `nexus_hitl` nodes now refuse with a different exception type (`UnusableHumanAnswerError`).

Section 5.6 names the runs `inv_27u` and `inv_27i`; the index has no run of either name. Three of their files ran at this SHA in `AFS_W7_05_9D91C812_RUN_INDEX_ADDENDUM_3.md` (branch `afs-w7-05-p88-class-e-runs-2`, commit `8e934240c32155b0d6c51f8788e1157950b4aa57`): `test_p16_delayed_resume_human_gate.py` 2, `test_long_running_scheduler_j4.py` 3, `test_declarative_policy_hitl_nexus_e2e.py` 2, all passed. The other files of the two runs were not traced for this section.

## 7. A-Z scorecard at 277d417a70 (2026-12-26, append-only)

SHA: `277d417a70050850833c078bab1818be92d36145` (T4). The ladder `ARCH_FREEZE_SHA_LADDER.md` records, for this SHA:
FCS **LOCKED** (AFS-W4-04, AFS-W7-05-P309) and M3 **LOCKED** (AFS-W6-11 / AFS-W6-12, AFS-W7-05-P308), M3 = FCS, tree
`9bff9a20d0eee83dd0bb2e7c04e0962cb6eed93b`, for G2 `75879377930b61c29c420ae3ab7aad2db47abc4e`. Both pins were made by the delegate
under OD-AF-51 (section 1.8a rule 3) and are not ratified by the Operator. The ladder rows say that they cover no ENTRY,
CLOSED, PASS or qualification status. "Product tree" here means the product paths (OD-AF-82 point 1); test files are not part
of it.

Writer item: AFS-W7-05-P319. This section states facts for this SHA only. It changes no status, verdict or requirement.

**Run references.** "T3 verdict file" means `arch_freeze_program/w7_records/rows_m3_ef79ae44/WP_E_ROW_VERDICTS.md` (item
AFS-W7-05-P285; section and run name are given with each reference). That file was read from its author's worktree; it was not
in the tree of this branch when this section was written. Every run figure taken from it is a run at
T3 = `ef79ae447d20f71099aea0a045c25c93f777cbe8`, **carried to T4**: `git diff --name-only ef79ae447d 277d417a70 -- intergrax agents
applications scripts .github pyproject.toml uv.lock` lists no file. The same range does change documentation and four files
under `tests/` (`tests/fixtures/compat_x/repin_pdc_x_p7_delta.json`, two files under `tests/qualification/compat_x/` and
`tests/qualification/prod_q/test_prod_q_p0_integrity.py`). No test suite was run for this section. Additional reference at T4:
CI run 52013211953, job `harness-01-authoring`, 7 passed (job-log figure; the artifact was not opened; it covers the public
authoring surfaces only, not rows A-Z). "V03" below means `ci` `pt_v03` run 51832108288, `harness_01` 134 and `ebh_5` 248
passed, tested at `2faaf6edf6` and carried as in section 1 of the T3 verdict file.

### 7.1 Classifications

The classification column of rows A-Z is that of section 4 of `HARNESS_FINAL_CURRENT_HEAD_CERTIFICATION.md`, unchanged:
24 rows ENTERPRISE QUALIFIED; rows P and W "OUTSIDE FROZEN PLATFORM SCOPE - WITH EVIDENCE".
`git diff --stat 9d91c8120c 277d417a70 -- <that file>` prints nothing.

Product delta since the section 6 scorecard: `git diff --name-only 9d91c8120c 277d417a70 -- intergrax agents applications` lists
374 files; with `--diff-filter=D`, 34 removed files. A search at T4 in `intergrax/`, `agents/` and `applications/` found no
import of the removed modules named below.

The readings below are static (`git show` / `git grep` at T4). They are not runs and not a verdict. Where a limit text is not
established, the line says so.

| Row, limit text | Removed or changed | Reading at T4 | Result |
|---|---|---|---|
| F, "legacy fallback non-prod only" | removed `intergrax/applications/_shared/context_engine_resolver.py`, `intergrax/runtime/architecture/context_engineering.py` | The remaining resolver refuses a malformed or not permitted ref, with no fallback (`intergrax/runtime/execution/context_engine_resolver.py:22-63`). A `production_mode` `NexusLoop` refuses a context manager without a context engine or an LLM adapter (`intergrax/runtime/nexus/nexus_loop.py:409-414`). Core assembly without an engine remains for the other case (`intergrax/runtime/nexus/context/context_manager.py:172-188`). A "legacy trim path" remains in the synchronous `build_agent_context` (`context_manager.py:323-333`); a search found no caller of it in `intergrax/`, `applications/` or `agents/`. | Holds for `NexusLoop`. A `ContextManager` built outside `NexusLoop` was not checked. |
| C, "no vendor branch in core" | removed `intergrax/integrations/core/binding.py`, `core/defaults.py`, `registry/catalog_manifests.py`, `registry/runtime_binding.py` | A name search (openai, anthropic, qdrant, chroma, pinecone, ollama, redis, postgres, kafka, rabbitmq, celery) showed no hit in `intergrax/core`. `intergrax/runtime/transport/bootstrap.py:36` and `:52` branch on the backend names `kafka` and `rabbitmq`. The `harness_01` gate checks direct vendor SDK imports only (`tests/qualification/harness_01/test_harness_01_gates.py:317`, `:332`), not branches by name. | No branch found in `intergrax/core` by that search. A reading that includes `intergrax/runtime` in "core" does **not** hold; which reading the row means is not established. |
| G, "dev profiles isolated" | removed `intergrax/runtime/sandbox/network_egress.py` | Strict posture refuses every use without a configured sandbox (`intergrax/runtime/sandbox/unconfigured_manager.py:14-44`; `intergrax/runtime/nexus/nexus_loop.py:378-380`; `uaep_executor.py:217-219`). But `resolve_sandbox_manager` returns a default `SandboxSessionManager()` when the metadata has none, whatever the posture (`intergrax/runtime/workspace/exec_ctx_isolation.py:28-32`, used at `:86`); callers of `attach_isolation_to_exec_ctx` were not checked. The certification row itself says that no node shows a profile-by-profile isolation. | **Not verified** as a profile-by-profile statement. |
| R, "tenant filters" (vector store layer only) | removed `intergrax/rag/vectorstore/providers/` chroma, inmemory, pinecone and qdrant files | The manager requires an explicit scope or a tenant-bound provider and refuses a differing tenant (`intergrax/rag/vectorstore/vectorstore_manager.py:64-113`); the provider boundary refuses another tenant's scope and result (`providers/native_provider_boundary.py:49-54`, `:170-174`). `validate_scope` calls were found under `intergrax/integrations/providers/vector_store/` for chroma, inmemory, qdrant, pgvector, pinecone, weaviate and lancedb. The lancedb and p7/p8 factory adapters use `self._tenant_id or scope.tenant_id`, so a provider with no bound tenant accepts the tenant of the scope. The vespa, milvus and typesense adapters and the retriever tool path were not read. | Holds at the manager and boundary for what was read; the adapters named as not read are **not verified**. |
| O, "INV-27" | changed `intergrax/runtime/human/pause.py`, `escalation.py`, `intergrax/runtime/long_running/coordinator.py` | The diffs from `9d91c8120c` move imports (and drop one unused import). Only a matching APPROVE resumes (`pause.py:146-167`); an unknown answer raises (`pause.py:324-325`); an approver of another tenant is refused (`:327-328`); APPROVE after the deadline, or without a deadline, is refused (`:396-420`); `coordinator.py:72-81` only detects that a human input is present. | The changed lines give no sign that the limit changed. Three INV-27 absence paths still have no test node (7.3, 7.4). |
| hook coverage (no row's limit text names it) | `intergrax/runtime/hooks/parity.py` (unchanged since `9d91c8120c`) | `:50` `BEFORE_LLM_INFERENCE` NOT_WIRED; `:51` `AFTER_LLM_INFERENCE` PARTIAL; `:52` `BEFORE_LLM_OUTPUT` NOT_WIRED. | Read; see 7.5. |

### 7.2 Run references

Runs named by section and run name are in the T3 verdict file (sections 4, 4.1, 4.2, 4.3; JUnit sha256 recorded there), all
carried to T4.

| Cap | Classification | Run |
|---|---|---|
| A Canonical execution | ENTERPRISE QUALIFIED | `harness_01` 134 passed (V03) |
| B ToolRuntime | ENTERPRISE QUALIFIED | `harness_01` invoker gates (V03); section 4.3 `toolprov` (509 passed, 4 skipped, 2 failed, 19 errors, exit 1) and `websearch` (2 passed); see the note below |
| C Plugin runtime | ENTERPRISE QUALIFIED | section 4 `plug_03` 18, `plug_04` 4; `harness_01` vendor SDK import gates (V03) |
| D Plugin trust | ENTERPRISE QUALIFIED | `tests/unit/applications/test_rw_plg05_strict_composition_installed_digest.py` (`az_unit`); `pdc_x/d6/test_d6_plugin_provenance.py` (`pdc_x_az`) |
| E Session persistence | ENTERPRISE QUALIFIED | section 4 `session_01` 26 |
| F Context engineering | ENTERPRISE QUALIFIED | section 4 `ce_01` 20; `ce_02` 21 (run `ce_02`) |
| G Sandbox | ENTERPRISE QUALIFIED | `tests/integration/runtime/test_sandbox_uaep.py`, `tests/unit/agents/test_uaep_executor_sandbox_manager_posture.py` (`az_unit`) |
| H Background execution | ENTERPRISE QUALIFIED | section 4 `bg_01` 22 |
| I Scheduling | ENTERPRISE QUALIFIED | section 4 `sched_01` 20 |
| J Observability | ENTERPRISE QUALIFIED | `pdc_x/xd/test_xd_11_observability.py` (`pdc_x_az`); no node for "does not mint execution truth" |
| K Evidence | ENTERPRISE QUALIFIED | `tests/unit/runtime/background_execution/test_background_causal_evidence_admission_paths.py` (`inv_unit`) |
| L Governance | ENTERPRISE QUALIFIED | `governance/gr12` (section 4 run `governance` 141) |
| M Memory | ENTERPRISE QUALIFIED | section 4 `memory_behavior/test_mem_final_audit_6_security_behavior.py` 5 |
| N Agent / multi-agent | ENTERPRISE QUALIFIED | `governance/gr12` (section 4); the three `gr10_r9_r2` and `r9_r3` MSE files (`az_unit`); OD-AF-42 ruling 6 as restated in the certification |
| O HITL | ENTERPRISE QUALIFIED | section 4.1 probes 13 + 17 + 5; the INV-27 files (`inv_unit`); OD-AF-47 ruling 7 |
| P Artifacts | OUTSIDE FROZEN PLATFORM SCOPE - WITH EVIDENCE | section 4 `state_x` 747 passed, 6 skipped (note 3.4: five Redis q25-q29 nodes of `test_state_x_r3_auxiliary_durable_state.py`, one baseline reproduction node of `test_state_x_final_r1_r1_soundness.py`) |
| Q Secrets | ENTERPRISE QUALIFIED | `pdc_x/d6/test_d6_secrets.py` (`pdc_x_az`); no node of its own for "tenant refs" |
| R RAG / search | ENTERPRISE QUALIFIED | `tests/unit/rag/vectorstore/test_vectorstore_cross_tenant_isolation.py` (`az_unit`, PgVector case skipped) |
| S Model runtime | ENTERPRISE QUALIFIED | section 4 `config_x` 199 |
| T Runtime inspection | ENTERPRISE QUALIFIED | `inspect_01` 97 (run `inspect_01`); OD-AF-42 ruling 7 as restated in the certification |
| U Runtime control | ENTERPRISE QUALIFIED | section 4 `control_planes/ctrl_x` 79; `tests/unit/applications/test_runtime_control_cancel_transport_parity.py` (`az_unit`); cancel parity only (OD-AF-29 R21g) |
| V Host/API/SDK/MCP | ENTERPRISE QUALIFIED | section 4 `host_01` 20; `mcp_server_x` 183 (run `mcp_server_x`) |
| W Developer experience | OUTSIDE FROZEN PLATFORM SCOPE - WITH EVIDENCE | no node cited, none claimed |
| X Capability catalog | ENTERPRISE QUALIFIED | `tests/unit/applications/test_production_capability_discovery_composition.py` and `..._architecture_gate.py` (`az_unit`); no production host wires it (OD-AF-42 ruling 7) |
| Y Resilience | ENTERPRISE QUALIFIED | `tests/unit/integrations/test_integration_circuit_breaker.py`, `tests/unit/rag/retrievers/test_retriever_engine_resilience.py`, `tests/unit/llm_adapters/test_resilience.py` (`az_unit`); three separate breakers, not one (OD-AF-42 ruling 6) |
| Z Enterprise security | ENTERPRISE QUALIFIED | `tests/unit/runtime/security` and the cross-tenant file (`az_unit`); `test_sec_ent.py` (`inv_unit`); dev auth bypass non-prod only |

Note to row B: the `toolprov` run was not green. Its 2 failures are `ModuleNotFoundError` `bs4`; the two files pass with the
`parsing-web` extra (run `websearch`). Its 19 errors are `test_tool_life_x_l3_physical_postgresql_qualification.py`,
`ModuleNotFoundError` `psycopg`, which needs a live PostgreSQL: those 19 nodes are **not shown**. 4 tests were skipped.
`az_unit` is 263 passed, 1 skipped (PgVector needs the Docker-backed runtime).

### 7.3 Row O

Probes from section 4.1 of the T3 verdict file (at T3, carried). The three scripts of
`w7_records/AFS_W7_05_9D91C812_NONRUN_evidence/` were copied to `.tmp/p285/` and run unchanged, one per call, with
`uv run --no-sync python -m pytest .tmp/p285/<script> -q -s -p no:randomly -c pyproject.toml --rootdir=. --basetemp=.tmp/pt/<name>
-o cache_dir=.tmp/p285/pc --junitxml=.tmp/p285/junit_<name>.xml`.

| Script, sha256 | Run | Result | sha256 of the JUnit XML |
|---|---|---|---|
| nexus_hitl `ea2664b36ebf3ed7c562a50171581439fe00751fb708d17d291260dd6df99de3` | `junit_nexus_hitl` | exit 0, 13 passed | `f3281c01fc5179090c06acc53d978d2b23beb1c91d193529bd3ec430c7a1cd3e` |
| external_operation_gate `ccad7bdab8145238b66302d39961bc2982b339cf6607da72a110f6059e2226a5` | `junit_external_operation_gate` | exit 0, 17 passed | `5d12806f978893e1f846032d904a3970d01626a4c0d8b257d85875498f607146` |
| recovery_human_decision `25cd225148c41cf2aa91865e1a40eb6e364f3d16961d850bbe24dae746f05ce4` | `junit_recovery_human_decision` | exit 0, 5 passed | `9a79c4428adab1e28ca09191127f25a79cca51e5b0fa84d966510439630f6c53` |

- Observed: a paused task answered without a usable verdict raises `UnusableHumanAnswerError`; the cancelled paths raise
  `CheckpointResumeValidationError`; the external operation gate and the recovery episode dispatch nothing.
- Difference from the earlier probe: two `path3_*` nodes print "approver evidence missing during HITL checkpoint restore" (same
  exception type, the refusal is kept).
- Observation node unchanged: a supplied APPROVE with approver evidence completes with one effect (a supplied answer, not an
  absence).
- Not probed: adaptive promotion, the stage-approval promotion bridge, wake-up eligibility, debug HITL resume, declarative
  HITL grants, exposure or release approval.
- OD-AF-47 ruling 7 accepts these paths as residual risk. The probes are not tests in the suite.

### 7.4 Invariants INV-1..INV-34

Runs (at T3, carried): section 4.2 of the T3 verdict file (`inv_unit` 455 passed, `ce_02` 21, `strategy` 195, `pdc_x` 41,
`trace_x` 21, `conformance` 5); `harness_01` (V03); `config_x`, `ce_01`, `plug_03`, `gr12`, `harness_02`, `sched_01` (section 4).

The statement of the T3 verdict file (section 2, FRZ-HRN-01, the auditor's): every node and file named in the certification
table "AFS-W7-05 re-audit at M3" (that table's own pin is `026479a835`) resolves to a file at T3 and ran green.

Recorded limits that stand: INV-4 hash only; INV-15 no proof for every `register_*`; INV-17 single-round exception
(OD-AF-44); INV-23 import statements and five prefixes; INV-27 three absence paths without a node; INV-30 two accepted
controls. No verdict of section 5 of the certification is changed.

### 7.5 PARTIAL, GAP and TARGET reading (FRZ-HRN-08 limitation)

No row A-Z has PARTIAL, GAP, TARGET, DEFERRED or TBD as its classification (certification section 4 and the sentence under its
table; 7.1 above).

Partial coverage named outside the classification column:

| Limit | Authority |
|---|---|
| Row U: cancel parity only | OD-AF-29 R21g |
| `AFTER_LLM_INFERENCE` PARTIAL, `intergrax/runtime/hooks/parity.py:51`, outside the row scope (the auditor's reading) | OD-AF-64 point 4, ratified by the Operator through OD-AF-67 |
| `BEFORE_LLM_INFERENCE` NOT_WIRED, `parity.py:50`; not a row classification | OD-AF-82 point 3 (outside the frozen scope, RESIDUAL with a limitation); also recorded by OD-AF-54 and DF-076 |
| `BEFORE_LLM_OUTPUT` NOT_WIRED, `parity.py:52`; not a row classification | OD-AF-82 point 3; also DF-076 |
| Sandbox limit of row G; developer-experience classification of row W | certification section 4 text; no separate Operator decision is cited here (not established) |

**Composition entries.** The item brief and the auditor speak of 11 NOT_COMPOSED entries. That does **not** hold against
`arch_freeze_program/manifests/composition_manifest.json` at T4: it marks **8** entries NOT_COMPOSED (`not_composed`), 2
"NONE (non-composition not proven)" (EX-L-04, EX-L-14; gate PENDING) and 1 "NONE (reopen trigger occurred)" (EX-L-10). All 11
ids are listed below with their marks. OD-AF-82 point 3 speaks of "10 NOT_COMPOSED entries not covered by the earlier
decision"; it names neither the ten nor that decision, and the count does not reconcile with the manifest. Which entries it
covers is not established.

"DS-EXC" below is the row of `ARCH_FREEZE_OPERATOR_DECISION_REGISTER.md` marked DECIDED ("Recommended disposition per item as
listed in plan section E"). The row does not name ids itself; `arch_freeze_program/MEP-AF2_v2.1.md` section E does. It is a
disposition (scoped acceptance through non-composition gates and a NOT_COMPOSED mark), not an HRN-08 ruling.

| Entry | Manifest mark at T4 | Recorded decision naming the entry |
|---|---|---|
| EX-D1-03 | NOT_COMPOSED | OD-AF-47 ruling 4; DS-EXC (by reference to plan section E) |
| EX-D1-05 | NOT_COMPOSED | DS-EXC (by reference); no decision text naming the id found |
| EX-D1-06 | NOT_COMPOSED | OD-AF-47 ruling 1; DS-EXC (by reference) |
| EX-D2-03 | NOT_COMPOSED | OD-AF-47 ruling 1 (it does not cover PDC-D2-R015, which the entry also names); OD-AF-29 R21f (a ruling on STA-05/07); DS-EXC (by reference) |
| EX-D3-02 | NOT_COMPOSED | DS-EXC (by reference); no decision text naming the id found |
| EX-D5-02 | NOT_COMPOSED | DS-EXC (by reference); no decision text naming the id found |
| EX-D7-02 | NOT_COMPOSED | DS-EXC (by reference); no decision text naming the id found |
| EX-D8-02 | NOT_COMPOSED | OD-AF-29 R21f (a ruling on STA-05/07); DS-EXC (by reference) |
| EX-L-04 | NONE (non-composition not proven) | OD-AF-82 point 5 (documented exception, gate after CLOSED, DF-237) |
| EX-L-10 | NONE (reopen trigger occurred) | DS-EXC (by reference); no decision text naming the id found. OD-AF-38 ruling 6 names requirement rows (D7-R006..R008), not this entry |
| EX-L-14 | NONE (non-composition not proven) | OD-AF-82 point 5 (documented exception, gate after CLOSED, DF-237); DS-EXC (by reference) |

For an HRN-08 ruling on each of these entries taken one by one: authority not found, except as the table states; none is
inferred. OD-AF-82 covers no other row or SHA and records decisions only.

**Certification section 15** records the baseline PARTIAL rows of the gap audit and the Runtime Invariant Service GAP as CLOSED.
It records as tracked debt: CE-02 (assignment: ADR-PDC-02; the record `w7_records/AFS_W7_05_CE02_CLOSURE_RECORD.md` states facts
and writes no verdict; whether CE-02 is closed is not rated); global backup/restore (owner STATE-X; its status at T4 was not
verified); cross-platform tenant (TENANT-X, closed since, per the note at the end of the certification).

**Certification section 16** records IN-SCOPE BLOCKER 0, ENVIRONMENT/TEST ISSUE 0, unclassified 0. Basis: the certification's
own baseline record; not re-measured at T4.

Text supplied by the independent row auditor (AFS-W7-05-P324); appended unchanged.

### 7.6 Auditor readings at T4 (correct 7.1)
Row G: the sentence "Strict posture refuses every use without a configured sandbox" holds for `NexusLoop`, the graph path and `UaepExecutor`'s own manager. It is not shown for the direct ACP session path: `acp_uaep_shim.py:186` calls `attach_isolation_to_exec_ctx`, only `graph_executor.py:1061-1068` supplies the sandbox manager in metadata, and `exec_ctx_isolation.py:28-32` otherwise returns a default `SandboxSessionManager()` whatever the posture. Static reading, not reproduced.
Row F: holds. `ContextManager` is built at `application_environment_context_composition.py:107` (with an engine), `nexus_loop.py:402` (guarded) and as the default at `graph_executor.py:283`; the only `GraphExecutor` construction found (`nexus_loop.py:463`) passes the loop's manager.
Row R: at the vector store layer, vespa validates scope (`vespa/adapter.py:99`, `:135`, `:156`), native milvus CRUD refuses (`milvus/rag_store.py`), and the typesense and milvus integrations delegate to a required inner store. The tool path is outside this layer.
Row C: "core" is read as the row's owner, core/plugins. No vendor-name comparison was found in `intergrax/core`; `runtime/transport/bootstrap.py:36`, `:52` select a transport backend and are not plugin runtime.

Text supplied by the independent row auditor (AFS-W7-05-P327); appended unchanged.

### 7.7 Confirmed finding after this scorecard (AFS-W7-05-P326)
Row R, tool path: `rag.retrieve` takes the tenant from its tool argument and does not consult the run's tenant (`tools/providers/rag/service.py:66-80`); with `integration_profile` wired, a vector store manager is built for the requested tenant (`scope.py:65-97`). Confirmed by probe in `rows_m3_277d417a/WP_G_TRIAGE_T4_TEN_SANDBOX.md`, severity High; reachability on a shipped host is a static reading. The ENTERPRISE QUALIFIED classification in 7.1 is that of the certification and is not re-affirmed for the row R tool path or for row Z tenant isolation. The statement "IN-SCOPE BLOCKER 0" in certification section 16 does not hold at this SHA. FRZ-TEN-04 and FRZ-TEN-11 carry the defect.

Row G: the same record confirms the sandbox fallback of 7.6 by reading (severity Low); it found no shipped path to it.

## 8. A-Z scorecard at M3 af686cd4 (2026-12-30, append-only)

**Prepared by the recorder (item AFS-W7-05-P437), awaiting independent confirmation.** It changes no status, verdict or
requirement, edits no checklist cell and ratifies no pin. SHA: `af686cd497310f2133eae49caac86428a2a77546` (M3). Previous
scorecard: section 7 at `277d417a70050850833c078bab1818be92d36145` (T4). No test was run for this section.

### 8.1 Changed inputs since T4

- `git diff --name-only 277d417a70 af686cd497 -- intergrax agents applications` lists 55 files: host factories and tenant
  gates (`applications/*`, `intergrax/applications/_shared/`), the queue layer (`intergrax/queueing/task_index.py`, celery and
  cloud queues), `intergrax/runtime/task/` (tenant gate, worker bootstrap, worker execution), `runtime/nexus/tools/invoker.py`,
  `tools/registry/runtime.py`, `tools/core/run_tenant_handler.py` and the handlers of the tool providers, including 13 files
  under `tools/providers/rag/`.
- `git diff --name-only` over the paths each row cites (suites, test files and the code named in 7.1 and 7.6) is empty for rows
  A, C, D, E, F, G, H, I, J, K, L, M, N, O, P, Q, S, T, U, V, X and Y. Row W cites no path. It is **not** empty for B (three
  test files under `tests/unit/tools/providers`), R and Z (the 13 `tools/providers/rag/` files).
- An empty diff of cited paths does not show that the product code a test exercises is unchanged. By subject (the recorder's
  reading, not a dependency analysis) the 55 files also touch B (invoker, registry runtime, handlers), H (queue and worker),
  V (MCP server engine, host factories) and Z (tenant gates).
- `HARNESS_FINAL_CURRENT_HEAD_CERTIFICATION.md` is unchanged since T4, so its classification column is carried as text: 24 rows
  ENTERPRISE QUALIFIED; P and W "OUTSIDE FROZEN PLATFORM SCOPE - WITH EVIDENCE". The column is not re-affirmed here.

### 8.2 Run sources at M3

| Id | Source |
|---|---|
| F | final certification run 52758776104 at M3 ([results](AFS_W7_05_FINAL_CERT_RUN_RESULTS_M3.md), digest beside it) |
| V03 | `ci pt_v03` 52268007694 at `6c0f71a001`; non-docs diff to M3 empty ([W7-04 record](AFS_W7_04_PT_VBN_M3_AF686CD4_EQUIVALENCE_RECORD.md)) |
| CI | `ci full` 52233897973 at `924360fe61`; non-docs diff to M3 empty. No JUnit: a file counts only when it is `gate` marked, not `no_ci` and in a `tests/unit` shard; the figure is the job conclusion, not a node count |
| Seg | [G9 suite runs](../w6_audits/AFS_W6_13_M3_SUITE_RUNS_G9.md), Seg B, D2, E, F, on trees with an empty non-docs diff to M3 |
| T2 | `AFS_W7_05_SECOND_RULING_evidence/t2_state_x_r1r1.xml` |

Runs recorded at `026479a835` (run index) and the T3 runs used in 7.2 are **not** carried here: the product tree differs.

### 8.3 Rows

"Shown" means the cited node or file has a passing result in a source of 8.2. It is not a row PASS; no row is marked PASS here.

| Cap | Classification carried | Cited paths changed | Shown at M3 | Not established at M3 |
|---|---|---|---|---|
| A Canonical execution | ENTERPRISE QUALIFIED | no | `harness_01` 134 (V03) | - |
| B ToolRuntime | ENTERPRISE QUALIFIED | yes (3 test files, and product) | `harness_01` invoker gates (V03); Seg B 958 passed, 5 skipped (`unit/runtime/tools`, `external_operations`, `nexus/tools`); `gate` files under `tests/unit/tools` (CI) | the whole-directory `toolprov` run and `websearch`; the 19 PostgreSQL nodes (as at T4) |
| C Plugin runtime | ENTERPRISE QUALIFIED | no | `plug_03` 18, `plug_04` 4 (F); `harness_01` vendor import gates (V03) | - |
| D Plugin trust | ENTERPRISE QUALIFIED | no | `pdc_x/d6/test_d6_plugin_provenance.py` (Seg F) | `test_rw_plg05_strict_composition_installed_digest.py` (no `gate` mark, not in F) |
| E Session persistence | ENTERPRISE QUALIFIED | no | `session_01` 26 (F) | - |
| F Context engineering | ENTERPRISE QUALIFIED | no | `ce_01` 20, `ce_02` 21 (F) | - |
| G Sandbox | ENTERPRISE QUALIFIED | no | `test_sandbox_uaep.py` 2 (F); `test_uaep_executor_sandbox_manager_posture.py` (CI) | profile-by-profile isolation (7.1, 7.6 stand; files unchanged) |
| H Background execution | ENTERPRISE QUALIFIED | no (queue and worker product changed) | `bg_01` 22 (F) | - |
| I Scheduling | ENTERPRISE QUALIFIED | no | `sched_01` 2 (F, batch file) | the 20 nodes cited at T4 (`test_sched_01_gates.py` has no result of its own) |
| J Observability | ENTERPRISE QUALIFIED | no | `pdc_x/xd/test_xd_11_observability.py` (Seg F) | a node for "does not mint execution truth" (as at T4) |
| K Evidence | ENTERPRISE QUALIFIED | no | `test_background_causal_evidence_admission_paths.py` 11 (F) | - |
| L Governance | ENTERPRISE QUALIFIED | no | `tests/qualification/governance` e2e, `gr11` and strategy files, 47 (F) | `governance/gr12`, the run cited at T4: no result found |
| M Memory | ENTERPRISE QUALIFIED | no | `test_mem_final_audit_6_security_behavior.py` 5 (F) | - |
| N Agent / multi-agent | ENTERPRISE QUALIFIED | no | the three `gr10_r9` MSE files (CI) | `governance/gr12`: no result found |
| O HITL | ENTERPRISE QUALIFIED | no | `gate` INV-27 files under `tests/unit` (CI) | the probes 13 + 17 + 5 (last recorded runs are at T3 and `026479a835`); three INV-27 absence paths without a node (7.3, 7.4) |
| P Artifacts | OUTSIDE FROZEN SCOPE | no | `state_x` 747 passed, 6 skipped (F); T2 39 passed, 0 skipped, including the q29 baseline node | the five Redis q25-q29 nodes (class ENV) |
| Q Secrets | ENTERPRISE QUALIFIED | no | `pdc_x/d6/test_d6_secrets.py` (Seg F) | a node for "tenant refs" (as at T4) |
| R RAG / search | ENTERPRISE QUALIFIED (restated in 8.4) | yes | see 8.4 | see 8.4 |
| S Model runtime | ENTERPRISE QUALIFIED | no | `config_x` 181 (F) | T4 cited 199 nodes; the difference was not analysed |
| T Runtime inspection | ENTERPRISE QUALIFIED | no | `inspect_01` 97 (F) | - |
| U Runtime control | ENTERPRISE QUALIFIED | no | `control_planes` 79 (F); `test_runtime_control_cancel_transport_parity.py` (CI) | more than cancel parity (OD-AF-29 R21g) |
| V Host/API/SDK/MCP | ENTERPRISE QUALIFIED | no (MCP engine and host factories changed) | `host_01` 20 (F); `mcp_server_x` 183 (Seg E) | - |
| W Developer experience | OUTSIDE FROZEN SCOPE | cites nothing | none claimed | - |
| X Capability catalog | ENTERPRISE QUALIFIED | no | `test_production_capability_discovery_composition.py` 14 (F) | `test_production_capability_discovery_architecture_gate.py` (no `gate` mark, not in F) |
| Y Resilience | ENTERPRISE QUALIFIED | no | the three resilience files (CI; `llm_adapters` files are marked `gate` by their `conftest.py`) | - |
| Z Enterprise security | ENTERPRISE QUALIFIED (restated in 8.4) | yes | `tests/unit/runtime/security` files listed by F; `gate` files there (CI) | `test_sec_ent.py` and the vector store cross-tenant file (both `no_ci`, not in F) |

### 8.4 Rows R and Z re-read at M3 (section 7.7)

Static reading of the M3 code; the T4 probe was **not** re-run.

- 7.7 described `rag.retrieve` taking the tenant from its tool argument. At M3 `RagRetrieveHandler` and
  `RagPreviewRetrievalHandler` are `RagRunTenantToolHandler` (`tools/providers/rag/handler.py:11`, `preview_handler.py:11`): a
  call without a run tenant is refused, an argument, `metadata` or `filters` tenant that differs is refused, and the service
  receives the run tenant (`tools/core/run_tenant_handler.py`, `RunTenantBoundToolHandler.execute`; refusal codes in
  `tools/providers/rag/run_tenant.py:15-17`). Tools without a tenant argument require the wired store's tenant to be the run
  tenant (`run_tenant.py:47-72`).
- `perform_rag_retrieve` itself (`service.py:62`) still takes `params.tenant_id`; the binding is in the handler. A search of
  product Python files found its callers in `handler.py` and `preview_service.py` only.
- Negative tests `tests/unit/tools/providers/rag/test_rag_run_tenant_binding.py` are `gate` marked (CI; also recorded by the
  [G9 row carry record](AFS_W7_05_M3_G9_ROW_CARRY_RECORD.md), which states the T4 cross-tenant read closed).
- Vector store layer: `intergrax/rag` is unchanged since T4, so the 7.1 and 7.6 readings stand with their limits (adapters not
  read remain not verified).
- Row R: the tool path limit of 7.7 is, by this reading, no longer present at M3. The row's cited file
  `test_vectorstore_cross_tenant_isolation.py` has **no** M3 result, so the row's run evidence is **not established**.
- Row Z: the same reading applies to the RAG tenant binding. The statement of 7.7 about "IN-SCOPE BLOCKER 0" was not
  re-measured at M3 beyond that defect. `test_sec_ent.py` and the cross-tenant file have no M3 result.
- Row G: the sandbox fallback of 7.6 and 7.7 is in unchanged files.

### 8.5 Limits

7.4 (invariant limits) and 7.5 (PARTIAL, GAP and TARGET reading, composition entries) are not re-derived; they are text about
T4. The files they cite in `intergrax/runtime/hooks` are unchanged since T4. CI-source results have no per-node evidence.

### 8.6 Run evidence added (2026-12-30, item AFS-W7-05-P439)

**Section 8 is still awaiting independent confirmation.** This subsection adds results; it replaces nothing above and changes no
status, verdict or classification.

Runs: Windows 11 local, tree `c9eeb21e3a` (non-docs tree equal to M3 `af686cd4`), `uv run --extra dev-ci --extra dev-unit-cert
pytest -q -p no:randomly`, one area per call, no xdist. These are local results only. Targets are the ones of the T3 verdict
file that T4 carries ([`rows_m3_ef79ae44/WP_E_ROW_VERDICTS.md`](rows_m3_ef79ae44/WP_E_ROW_VERDICTS.md), section 4 and note on
`toolprov`, `websearch`). JUnit files: [`AFS_W7_05_HRN02_evidence/`](AFS_W7_05_HRN02_evidence/); sha256 is of the LF line ending
form. Nothing was fixed or rerun.

| Row | Target | Free RAM GB | Result (passed / failed / errors / skipped) | Time s | JUnit file and sha256 |
|---|---|---|---|---|---|
| B | `tests/unit/tools/providers` | 20.62 | 566 / 3 / 19 / 4 (exit 1) | 389.8 | `B_toolprov.xml` `7688993c78f1b1e44d51caabbe6c076bdb177b643089f952a3ce97fa56cd8ba1` |
| B | `websearch/test_fetch_batch.py`, `test_read_url.py`, with `--extra parsing-web` | 17.6 | 2 / 0 / 0 / 0 | 9.4 | `B_websearch.xml` `9337cb7db43bedae2ce090c669888f6fadfff59663a74aa72fd23aecbd15fdce` |
| D | `tests/unit/applications/test_rw_plg05_strict_composition_installed_digest.py` | 15.67 | 5 / 0 / 0 / 0 | 44.9 | `D.xml` `5873feb5478f02658266e4e8d7693edc82f4475c6e1726fad6c814a6a26f6688` |
| I | `tests/qualification/sched_01/test_sched_01_gates.py` | 5.32 | 18 / 0 / 0 / 0 | 251.6 | `I.xml` `ef89b87b5f3f420c73d8e0b2de3a041ed53bdd8bed539c25436e235421843b13` |
| L, N | `tests/qualification/governance/gr12` | 19.85 | 139 / 0 / 0 / 0 | 496.6 | `L_N.xml` `82a96baed11ba1df875a31ee676e13e0cc82d777d044fea9ce80812c6a4a914f` |
| O | `probe_inv27_nexus_hitl.py` | 16.82 | 13 / 0 / 0 / 0 | 14.3 | `O_nexus_hitl.xml` `c82bd979eb8e3b5cae83c3bcab4a4bb418076b2f30ad029e3dbae6f21eb29b92` |
| O | `probe_inv27_external_operation_gate.py` | 15.61 | 17 / 0 / 0 / 0 | 1.6 | `O_external_operation_gate.xml` `c28b8fb4f6fdd639d9367dd59ddafad34ae10262b0162b598ad92cadaa287fc0` |
| O | `probe_inv27_recovery_human_decision.py` | 15.47 | 5 / 0 / 0 / 0 | 2.1 | `O_recovery_human_decision.xml` `b74e25f6a303c46641d82d4f62d13a811d6d0700ac4ce7ee80fad2d945ae82c7` |
| R | `tests/unit/rag/vectorstore/test_vectorstore_cross_tenant_isolation.py` | 15.79 | 8 / 0 / 0 / 1 | 16.5 | `R.xml` `ebe6798afd4dd08ac45dd9ce6df0fc5a1217d73354da1f581e119715fd33aad5` |
| X | `tests/unit/applications/test_production_capability_discovery_architecture_gate.py` | 19.09 | 3 / 0 / 0 / 0 | 0.9 | `X.xml` `2e9fd238747ee12bd05133eaf2cf0f6a1fdcfa91a7a29628f842a342313447ad` |
| Z | `tests/unit/runtime/security/test_sec_ent.py` (the cross-tenant file is the R run) | 16.25 | 14 / 0 / 0 / 0 | 21.2 | `Z.xml` `c67e6c7da438d7704fd5d7f26bd8588e6eba020572678592fb2ae651212ef242` |

Failures, errors and skips, as recorded:

- B, 2 failures: `websearch/test_fetch_batch.py::test_websearch_fetch_batch_returns_multiple_pages` and
  `test_read_url.py::test_websearch_read_url_extracts_text`, `ModuleNotFoundError: bs4` (run without `parsing-web`, as at T3);
  both pass in the `B_websearch` run.
- B, **1 failure not present in the T3 run**:
  `test_tool_life_x_l3_r1_consolidated_qualification.py::test_l3_http_4xx_response_differs_from_lost_ack_uncertainty`, `:333`,
  `result.success` false with error code `abandoned`. Cause not diagnosed; not rerun.
- B, 19 errors: `test_tool_life_x_l3_physical_postgresql_qualification.py`, which needs a live PostgreSQL (the 19 nodes of 8.1).
- B, 4 skips: three `opencv-python-headless runtime unavailable`, one Windows symlink privilege.
- R, 1 skip: the PgVector case (`test_vectorstore_cross_tenant_isolation.py:311`, needs the Docker-backed runtime).

Notes per row:

- I: the 18 nodes here plus the 2 batch-file nodes of 8.1 are 20, the count T3 recorded for `sched_01`.
- L, N: the T4 `governance` 141 was one call of `test_governance_e2e_pluginability.py` and `gr12`; the e2e file has its F result
  (8.1), and `gr12` alone gives 139 here.
- O: the probe scripts are the three of `AFS_W7_05_9D91C812_NONRUN_evidence/`, sha256 equal to the T3 published values
  (`ea2664b3...`, `ccad7bda...`, `25cd2251...`). They are probes, not suite tests (OD-AF-47 ruling 7). The three INV-27 absence
  paths without a node (7.3, 7.4) are unchanged by this run.
- **S (no run; explanation from records and collection):** `pytest --collect-only -q tests/qualification/config_x` collects 199
  nodes in 8 files, the T3 count. The final run's per-file digest
  ([52758776104](AFS_W7_05_FINAL_CERT_RUN_52758776104_digest.json)) has 7 of them, 181 passed with the same per-file counts. The
  missing file is `test_config_x_final_reconciliation_gates.py` (18 nodes): `tests/qualification/_lists/w7_final_m3_files.txt` at
  the workflow ref `b0021e2d58` lists only the other seven (lines 40-46). 199 - 18 = 181. Why the list omits the file is **not
  established**; these 18 nodes have no M3 result, and none was run here.

Run conditions to know: other projects' pytest processes ran on the machine (7 to 10 processes at the measurements). The
row S `--collect-only` call had no own RAM measurement and overlapped the last minute of the L, N run.

**Correction to section 8.6, row B errors (2026-12-30, item AFS-W7-05-P443).** The entry above says the 19 errored nodes need a
live PostgreSQL. The committed `AFS_W7_05_HRN02_evidence/B_toolprov.xml` records
`IntegrationConfigurationError: PostgreSQL integration requires psycopg. Install with: uv sync --extra integrations-postgresql`:
the client library was not installed in that environment. Whether a server was available was not reached. The intermittent 4xx
node of the same list has a cause key at [DF-128](../ARCH_FREEZE_DEFERRED_FINDINGS.md); see the
[fifth row rulings](AFS_W7_05_FIFTH_ROW_RULINGS_M3.md). No status changes.

**Dated note to section 8.6, row S (2026-12-31, item AFS-W7-22-P459).** The statement above that the 18 nodes of `test_config_x_final_reconciliation_gates.py` have no M3 result is superseded by a later record: the [fifth row rulings](AFS_W7_05_FIFTH_ROW_RULINGS_M3.md) record 18 passed, 0 failed, 0 errors, 0 skipped on a tree whose non-documentation content equals M3. The text above is kept. The statements that section 8 awaits independent confirmation are unchanged: no record confirming section 8 was found.
