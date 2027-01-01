# AFS-W7-05 fifth row rulings at M3

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (AFS-W7-05).

Transcribed by the AFS-W7-05-P443 recorder on 2026-12-30. The ruling is that of an independent reviewer sub-session, item P442,
given on 2026-12-30 as an **advisory review by reading only**. The recorder rules on nothing, changes no status cell and
promotes no row. M3 is `af686cd497310f2133eae49caac86428a2a77546`.

## Rulings

### HRN-02: REFUSED (narrower)

The section 8.6 table ([harness records](AFS_W7_D1_HARNESS_FINAL_RECORDS.md)) matches the JUnit headers. Blockers:

1. A red on record: `test_l3_http_4xx_response_differs_from_lost_ack_uncertainty` (HTTP 400 returned ABANDONED / UNCERTAIN).
   [DF-128](../ARCH_FREEZE_DEFERRED_FINDINGS.md) logged this node as intermittent on 2026-12-23 and asked for a cause key;
   `ABANDONED` sites `intergrax/runtime/nexus/tools/invoker.py:1683` and `:1745`. Diagnosis pending at the time of the ruling,
   with three outcomes: flake, then a cause key plus a recorded green run of the node on the M3 tree; product regression, then
   FAIL and repair under rule 4; stale test, then the Operator.
2. 19 errored nodes of `test_tool_life_x_l3_physical_postgresql_qualification.py` with no covering decision, and the recorded
   cause is wrong: the JUnit shows `IntegrationConfigurationError: PostgreSQL integration requires psycopg`, not only a missing
   server. Operator question: "At af686cd4, are the 19 nodes of test_tool_life_x_l3_physical_postgresql_qualification.py class
   ENV with reopen condition 'PostgreSQL service available', and is HRN-02 row B RESIDUAL on that basis?"
3. Row S: 18 nodes without an M3 result.

OD-AF-47 ruling 7 covers the three INV-27 absence paths on the probes.

### SEC-05: REFUSED (narrow)

Run 52013211953 does not carry on what is recorded: the first limb of rule 2 fails (14 changed files load in process), and the
second limb is not demonstrated (Windows, stubbed, patched platform, edited script after a crash, 148 files not searched,
import-time effect categorised but not shown).

Settlers: (O) "Do you authorise one Linux root run of test_reference_physical_egress_qualification.py (12 nodes) on a ref whose
head is af686cd4?" or (R) a hunk-by-hunk note plus independent confirmation.

### DOC-01: FAIL (LOW), stands at M3

The content repair is complete at HEAD. The binding "M3 code plus docs at the repair commit" is not a form the specification
defines. Settler (O): "At af686cd4, is the interaction_surface documentation defect in five documents (DF-240, DF-293), repaired
docs-only after the pin, accepted as RESIDUAL for FRZ-DOC-01?"

### DEBT-04: REFUSED (narrower); AFS-W7-10 acceptance not met

Settlers: targeted runs of the unrun members, the AFS-W7-10 test family, the OD-AF-82 points 8 and 9 question, and a reviewer for
EDER-D-0569. Matrix promotion stays reserved (OD-AF-15).

### Invariant I-2

A docs-only change outside the allowlist **is** a violation: the identity check filters on path only and has no docs exemption,
and the allowlist exempts exact paths, each under an Operator decision. The N2 and W7-23 acceptance is false at HEAD until this
is settled. Settler (O): "Do you approve adding these exact docs paths to the EBH-7 allowlist as a held-path exception for
scripts/qualification/verify_ebh7_p03_immutable_evidence.py, on the precedent of OD-AF-17 A and OD-AF-28 R4?", then evaluate at
the ENTRY head.

### Invariant I-8

The class of the ec04 red cannot be set by record. Settler (O): "At af686cd4, is the ec04 red
(tests/qualification/compat_x/test_ec04_compat_exact_delta_negative_controls.py::test_ec04_fixture_matches_ec03_exact_accepted_membership,
run 52758776104, DF-292), already tolerated by OD-AF-111 point 2, classified known-red class OUT under invariant I-8?"

## Counters as stated by the reviewer

Closed 180, declared residual 31, refused 3 (HRN-02, SEC-05, DEBT-04), FAIL 1 (DOC-01), Operator-answered 5, W8 5; total 225.
The move of DEBT-04 between buckets is by the reviewer's inference.

## Not verified by the reviewer

Git identity and diffs; sha256 values; raw CI JUnit; most of the digest; the 14-file patch and trace logic; scorecard 8.1 to 8.5;
several OD texts; the body of the 4xx test; the Operator chat.

## Evidence added after the ruling (awaiting independent confirmation)

Recorder facts of item P443, no ruling.

### Run conditions

- HEAD of every run: `4b9e578ac5a0ef436e2af50f19a6510f8d627fdc` (origin/development at branch creation). At that HEAD
  `git diff --stat af686cd497310f2133eae49caac86428a2a77546 HEAD -- . ':(exclude)docs'` is empty.
- Windows, one pytest invocation per file, sequential, no xdist:
  `uv run --no-sync pytest <target> --junitxml=AFS_W7_05_FIFTH_evidence/<name>.xml`, 900 s limit. No fix and no rerun.
- Environment: `uv sync --extra dev-ci --extra dev-ci-rag`; for the `b_4xx_attempt_*` runs the extra `mcp` (fastmcp 3.3.1) was
  added. `psycopg` was not installed.
- A first launch failed before pytest started (the shell resolved to WSL bash; every entry exit 127, no JUnit). The fourteen
  files were then launched with Git Bash; those are the only test executions.
- Host name and local worktree path in the JUnit files are replaced by `REDACTED` and `REDACTED-LOCAL-PATH`; the sha256 values
  are of the redacted files as committed.
- No `igx_goal test-claim` / `test-record`: no goal item id was handed to this sub-session.

### Results

Files are in `AFS_W7_05_FIFTH_evidence/`. Free RAM was measured immediately before each invocation; time is UTC start.

| Name (target) | Free RAM GB | Start | passed / failed / errors / skipped | JUnit s | sha256 |
| --- | --- | --- | --- | --- | --- |
| `a_config_x_final_reconciliation` (`tests/qualification/config_x/test_config_x_final_reconciliation_gates.py`) | 9.66 | 20:27:45 | 18 / 0 / 0 / 0 | 195.8 | `66c76df6bf96d810ec1eb28efefd3e64d27c84e984056a49c167cf0965193d8f` |
| `b_fc2_sandbox_composition` (`tests/unit/applications/test_fc2_sandbox_composition_fail_closed.py`) | 11.63 | 20:31:21 | 7 / 0 / 0 / 0 | 0.8 | `181055770a86bcc07c1cb3a562be600ddb039d5a554dd5f4231ba7c45c1aaa88` |
| `b_xd_05_host_background` (`tests/qualification/pdc_x/xd/test_xd_05_host_background.py`) | 12.22 | 20:31:46 | 4 / 0 / 0 / 0 | 14.3 | `dd1c7d2f2bdd3c665ac66f8c28169445fc0a353551e19554b9082ecf7f2bd34e` |
| `b_rw_supply_refuses_weak` (`tests/unit/applications/test_rw_supply_strict_validator_refuses_weak.py`) | 12.65 | 20:32:10 | 5 / 0 / 0 / 0 | 1.0 | `67e5f2a7ffdc5c8a49b035b1f8be0c05d314a092e897e1a9300db8949c1d8095` |
| `c_w3_23_p9_queue_crash_recovery` (`tests/unit/queueing/test_afs_w3_23_p9_queue_crash_recovery.py`) | 12.26 | 20:32:36 | 14 / 0 / 0 / 0 | 15.4 | `2fae9fd52c339206838cf1dd440d6640c595e4ff963fd30c3060e93adc5e002f` |
| `c_q3_conditional_claims` (`tests/qualification/pdc_x/d7_repair/test_q3_conditional_claims.py`) | 11.49 | 20:32:59 | 5 / 0 / 0 / 0 | 11.1 | `99701274e9fb4bc115ee35e18873407bde7c432a821c656ed2f5e3f1b3387dc7` |
| `c_w7_10_idempotency_claim` (`tests/unit/queueing/test_afs_w7_10_idempotency_claim.py`) | 10.82 | 20:33:19 | 3 / 0 / 0 / 0 | 10.9 | `b832ca378716fcdc8a98896212137fa1e8adcb6a590666eec277881b7a723138` |
| `c_w7_10_orchestration_sandbox_tenant` (`tests/unit/runtime/nexus/orchestration/`) | 9.70 | 20:33:38 | 5 / 0 / 0 / 0 | 2.0 | `a3830786bdac257d6bfc0dc465c76c2e2559f41615af3df49cb66f1ef205bbb4` |
| `c_w7_10_orchestration_shadow_tenant` (`tests/unit/runtime/nexus/orchestration/`) | 9.10 | 20:33:48 | 4 / 0 / 0 / 0 | 2.1 | `8f2938a2371bc9c30f6a88297ddba305b6124cfced2da8e4e8470fa99f58c246` |
| `c_w7_10_session_manager_key` (`tests/unit/runtime/sandbox/`) | 8.30 | 20:33:58 | 3 / 0 / 0 / 0 | 2.4 | `8baae33a728f16b6e8b07c2c1d2fc362328a22683b4a4b8cf3b7e678fffb007d` |
| `c_w7_10_shadow_manager_key` (`tests/unit/runtime/workspace/`) | 7.53 | 20:34:09 | 3 / 0 / 0 / 0 | 1.9 | `3e082545c550775ec1f3c0732fe05b3b2f7d6efe310ad34581602643e3d44dc2` |
| `c_w7_10_sandbox_run_tenant` (`tests/unit/tools/providers/sandbox/`) | 8.74 | 20:34:18 | 11 / 0 / 0 / 0 | 19.3 | `29a483af1df795ccb9778b1ae777473f2b8e19fc1626954c873e7e96e0a2fcb0` |
| `c_w7_10_lab_run_tenant` (`tests/unit/applications/`) | 14.78 | 20:34:46 | 10 / 0 / 0 / 3 | 24.1 | `28df686d86eb609215889ed6191a2d86db631de7c6e5506dc7dd856f9000e3d3` |
| `c_w7_10_lab_sandbox_tenant` (`tests/unit/applications/`) | 16.82 | 20:35:38 | 10 / 0 / 0 / 0 | 12.7 | `46995054c60b77d24c70398248a90fde80aa5f181217595c4fae01aafb88597e` |
| `b_4xx_attempt_1` (node below) | 20.87 | 20:38:12 | 1 / 0 / 0 / 0 | 13.4 | `1c3a2dcbd7590f597d784f2fd1309890da97c4fe1294dedda015ecb9c220575c` |
| `b_4xx_attempt_2` | 20.26 | 20:38:34 | 1 / 0 / 0 / 0 | 12.6 | `7de789a197c2ebd5bf747d897b15d95458506bae2c8b36bf6a882bfd6207e5d8` |
| `b_4xx_attempt_3` | 18.46 | 20:38:56 | 1 / 0 / 0 / 0 | 14.3 | `086c9a4fede499cdd4d60a8d1401b06dd959bac9abc19efe03ac3028241d330a` |
| `b_4xx_attempt_4` | 15.76 | 20:39:19 | 1 / 0 / 0 / 0 | 15.4 | `3fddf08c7de6b89b1aadb685b7adf1bb6f2e8f4ce1f02b3a00d0e22b29ea01e2` |
| `b_4xx_attempt_5` | 13.94 | 20:39:45 | 1 / 0 / 0 / 0 | 14.6 | `301919fffa5906397ee60965aac74de97ccc24cead73565fd1f4ab1261c3f0c0` |

The three skips of `c_w7_10_lab_run_tenant` are
`test_lab_host_with_mcp_answers_403_for_a_task_of_another_tenant` (three routes): `could not import 'fastmcp'`. That file ran
before the `mcp` extra was added and was not rerun. `test_afs_w7_10_idempotency_claim.py` was found by the `test_afs_w7_10_*`
glob and is included although the item text names only the sandbox, shadow and lab tenant groups.

### Row S (HRN-02)

The 18 nodes of `test_config_x_final_reconciliation_gates.py` pass on a tree whose non-documentation content equals M3.

### Row B red: diagnosis and reruns

Facts of a read-only diagnosis sub-session (2026-12-30), as handed to the recorder; cited lines were re-read by the recorder.

- Node `tests/unit/tools/providers/test_tool_life_x_l3_r1_consolidated_qualification.py::test_l3_http_4xx_response_differs_from_lost_ack_uncertainty`;
  failing assertion `:333 assert result.success is True` (got `success=False`, ABANDONED, UNCERTAIN).
- Cause class: a test-side race on Windows. The test POSTs the body `{}` (`:325-326`); its `reject` fault handler (`:310-313`)
  replies 400 without reading the request body, unlike the file's other POST handlers (`:167`, `:200`, `:233`, `:274`). Closing
  a socket with unread data can reset the connection, so the client sometimes gets a transport error instead of the 400;
  `intergrax/tools/providers/http/service.py:41-43` raises `http_transport_error` for side-effecting methods and
  `intergrax/runtime/nexus/tools/invoker.py:1735-1751` (rule `intergrax/runtime/tools/tool_operation_recovery.py:82-93`) then
  returns ABANDONED / UNCERTAIN for a lost reply. Not a product defect by this reading.
- Probe outside pytest (inline script, real `httpx`, same handler shape, 300 requests per variant; script not committed; it did
  not pass through `AllowlistHttpClient` or the invoker): handler not reading the body, 238 got the 400 and 62 got
  `ReadError [WinError 10053]` (about 21%); handler reading the body, 300 of 300.
- Limits: the failure was not reproduced through pytest by the diagnosis (its environment lacked `fastmcp`); the steps through
  service and invoker are by reading; the shared module global `_FAULT_BEHAVIOR`
  (`test_tool_life_x_batch_e_real_infrastructure_adversarial.py:36`, imported server helper) is not strictly excluded; between
  `ef79ae44` and `af686cd4` the HTTP tool and client did not change and `invoker.py` gained only a tenant check. Run 52758776104
  did not include this file, so it is no evidence either way.
- Repairing the test (make `reject` read the body) is a post-M3 change on a held test path and was not made
  ([DF-299](../ARCH_FREEZE_DEFERRED_FINDINGS.md)).
- Recorder reruns of the node, five separate invocations with `fastmcp` importable (this worktree's environment plus the `mcp`
  extra): **5 passed, 0 failed** (`b_4xx_attempt_1` to `_5` above). Five passes do not exclude an intermittent failure.

### Row B errors: cause

The committed `AFS_W7_05_HRN02_evidence/B_toolprov.xml` records 19 errors with
`IntegrationConfigurationError: PostgreSQL integration requires psycopg. Install with: uv sync --extra integrations-postgresql`.
A dated correction is added to section 8.6 of the harness records. No run against PostgreSQL was made.

### DEBT-04: the "pdc_x 1, tests/unit 4" set

**Not established.** [Carry record](AFS_W7_05_M3_G9_ROW_CARRY_RECORD.md) :320 gives counts only; the FRZ-DEBT-04 matrix row names
no test file; the T4 verdict it rests on names none. The T3 row verdict (`rows_m3_ef79ae44/WP_I_ROW_VERDICTS.md`, line 12) lists
one `pdc_x` file (`test_xd_05_host_background.py`) and five candidate `tests/unit` files for a count of four; no record says
which one is outside.

Every candidate file now has a local JUnit on the M3 non-documentation tree:

| File | Result | JUnit |
| --- | --- | --- |
| `test_fc2_sandbox_composition_fail_closed.py` | 7 passed | this record |
| `test_xd_05_host_background.py` | 4 passed | this record |
| `test_rw_supply_strict_validator_refuses_weak.py` | 5 passed | this record |
| `test_rw_supply_host_strict_security_composition.py` | 10 passed | `AFS_W7_10_M3_evidence/debt04_host_strict_security_composition.xml` |
| `test_rw_runtime_timeout_enforced.py` | 59 passed, 6 skipped | `AFS_W7_10_M3_evidence/debt04_runtime_timeout_enforced.xml` |
| `test_tool_life_x_batch_a_deadline_hierarchy.py` | 9 passed | `AFS_W7_10_M3_evidence/debt04_tool_life_deadline_hierarchy.xml` |

The 6 skipped nodes need the optional extra `llm-anthropic`. The text of the FRZ-DEBT-04 matrix row names no test and no
provider, and the DEBT-04 verdict line cites only the two `rw_supply` files, so the row's text does not place those nodes inside
the row. No extra was installed for them.

### AFS-W7-10 test family

`test_afs_w3_23_p9_queue_crash_recovery.py`, `test_q3_conditional_claims.py` and the `test_afs_w7_10_*` files are in the table
above: no failure, no error, three skips.

### I-2: identity result at HEAD

Command (the script is a temporary, uncommitted file): `uv run --no-sync python .tmp/session/p443/identity.py`. It calls
`executable_identity_violations` (`tests/qualification/ebh_7/_ebh7_f10_canonical_inputs.py:1685-1692`, allowlist
`scripts/qualification/verify_ebh7_p03_immutable_evidence.py:20-41`) for M3 and HEAD, then
`git log --format=%h %s M3..HEAD -- <path>` per violation. At HEAD `4b9e578ac5` it returns **7 paths** (not empty):

| Path | Changed by | Programme |
| --- | --- | --- |
| `docs/project/architecture/satellites/INTEGRATIONS_provider_catalog.md` | `4b9e578ac5` (#2420), `c9eeb21e3a` (#2418) | ARCH-FREEZE DOC-01 repair |
| `docs/project/architecture/satellites/LLM_ADAPTERS_providers_catalog.md` | `c9eeb21e3a` (#2418) | ARCH-FREEZE DOC-01 repair |
| `docs/project/architecture/satellites/PLATFORM_FOUNDATION_extended_depth.md` | `c9eeb21e3a` (#2418) | ARCH-FREEZE DOC-01 repair |
| `docs/project/capabilities/plan/SCENARIO_FACTORY.md` | `00e5a1ad05` (#2413), `fe8286f5b1` (#2402) | Scenario Factory |
| `docs/project/maintainers/delivery-specifications/SCENARIO_FACTORY_DELIVERY_SPECIFICATION.md` | `00e5a1ad05` (#2413), `fe8286f5b1` (#2402) | Scenario Factory |
| `docs/project/technical/guides/AGENT_CREATION_GUIDE.md` | `c9eeb21e3a` (#2418) | ARCH-FREEZE DOC-01 repair |
| `docs/project/technical/guides/HARNESS_ENVIRONMENT.md` | `c9eeb21e3a` (#2418) | ARCH-FREEZE DOC-01 repair |

Five paths belong to the DOC-01 repair ([repair note](AFS_W7_05_DOC_01_REPAIR_M3.md)), two to the Scenario Factory programme.
The gate test itself was not run.

### SEC-05 (R)

The hunk-by-hunk note is appended to [SEC-05 equivalence facts](AFS_W7_05_SEC_05_EQUIVALENCE_FACTS_M3.md). By reading, no
import-time hunk was found to register, decorate or mutate a sandbox, catalog or egress shared object; transitive module bodies
and Linux root behaviour are not established. No independent confirmation yet.
