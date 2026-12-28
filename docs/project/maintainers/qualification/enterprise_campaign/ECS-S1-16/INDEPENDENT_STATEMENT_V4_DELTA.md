# ECS-S1-16 independent delta statement (V4D)

**Verifier:** AI session, not an external audit (OPD-116).
**Item:** ECS-S1-16-V4D. **Date:** 2026-12-28.
**Candidate:** `6a7888927e7b29e7e33d122019b6bfc8416358ad` (branch `ecs-s1-16-v4d`).
**Basis:** `INDEPENDENT_STATEMENT_V4.md`, made at `a506e17367c579f60a3123702c3efc3cd94a66e7`.

Independence: the verifier wrote none of the work judged here. It is a sub-agent of the campaign session and shares its GitHub login, so the separation is one of agent context, not of a third party. No product code, test, gate, fixture or existing record was changed.

## Verdict

**NOT ACCEPTED.**

| Acceptance clause | Verdict | Change since V4 |
|---|---|---|
| 1. Each of five areas names exactly one accountable owner | MET | none |
| 2. OTLP, P2C and strict GCA lifecycle results hold on the product-final revision | MET on the candidate; waits for publication | rerun |
| 3. Every binding R19 element has evidence, including an independent statement | NOT MET | elements 2 and 9, as before |

| R19 element | Verdict | Basis |
|---|---|---|
| 1. Write set accounted | MET on the candidate; waits for publication | runs G and R |
| 2. Required quality and security gates pass | NOT MET | runs Q and C red (V4D-1, V4D-4, V4-1); required CI checks not run on the candidate |
| 3. Identifiable revision | MET | full SHA above |
| 4. Results traceable to the revision | MET | runs below |
| 5. Code and evidence on the integration branch | waits for publication | candidate is not on `development` |
| 6. Evidence bound to the published revision | waits for publication | as above |
| 7. Evidence revisions are ancestors | MET on the candidate; waits for publication | `git merge-base --is-ancestor`, exit 0 for each |
| 8. History stays resolvable | MET | reachable from `origin/ec-integration` |
| 9. No required gate bypassed | NOT MET as written | open Operator decision, see below |
| 10. Independent qualification evidence | MET on the candidate by this statement; waits for publication | this file |

## Impact of the changes

`a506e17367..6a7888927e`: 154 commits. Product diff outside `docs/`, `applications/` and `tests/`: 80 files (1465 insertions, 389 deletions). No change to `.github/`, `governance/`, `scripts/hooks`, `pyproject.toml` or `uv.lock`.

| Subject | Affected | Treatment |
|---|---|---|
| Clause 1 | No. `OPERATOR_DECISIONS_2026-12-14.md` and `EC19_EVIDENCE_RECEIPT.md` have no diff; `EVIDENCE_V4.md` was added | Reused; `EVIDENCE_V4.md` read |
| Clause 2 | Yes. Tool tenant binding, invoker, host tenant gate, identity and scheduler changed | Runs A, B, D |
| Elements 1, 2 | Yes | Runs G, R, Q, C, static checks |
| Elements 3, 4, 7, 8, 9 | Yes, new revision and new merges | Judged again |
| Elements 5, 6 | No change of state: nothing is published | Reused |
| Element 10 | Yes | This statement |

Changed product paths were read for defects: `intergrax/runtime/task/host_tenant_gate.py` (the tenant-bound wrapper copies all 25 `HostTaskExecution` fields; an empty host tenant means no restriction by design), `harness_host_runtime.py` and the auxiliary wiring, `intergrax/tools/core/run_tenant_handler.py`, `rag/run_tenant.py`, `intergrax/tools/registry/tenant_binding.py`, the invoker, the long_running scheduler, reconciler and wiring tenant filters, the Nexus worker and task queue ownership checks, the hitl and cost handlers, debug progress service and application security wiring. No new defect that breaks an R19 element was found. Two availability limits are intentional fail-closed behaviour and are not findings: a trimmed queue index is refused, and a cloud queue without a `kv_store` keeps ownership in instance memory only.

## Runs at the candidate

Command form, each through `python scripts/hooks/igx_bounded.py run`, one pytest process at a time, no xdist:
`uv run --no-sync pytest -p no:randomly -q -rs <files>`. JUnit files are under `.tmp/session/s1-16-v4d/` (local, not versioned); their SHA-256 values are given.

| Run | Scope | Exit | Result | JUnit SHA-256 |
|---|---|---|---|---|
| A | OTLP, P2C, strict GCA lifecycle, fail-closed (same 11 paths as V4) | 0 | 98 passed, 1 warning | `34461cad7784cf745efbfeaf5a1361c6fb9157b02ed8a7248faa5bca48e5dcd3` |
| B | Authenticated strict GCA (16 files) | 0 | 149 passed, 1 warning | `2303a48cdb3acfa7c1eba7ab8a7755519b06d3a7cac10874ccbdeaf53fe423a1` |
| D | D6-11 test files (8) | 0 | 86 passed | `41668b5f2c47c10e9b8e6aec93bf238740afe9d33a1aa11dd1ea322cd8819a01` |
| G | replay-x gates and ENT-AUDIT impact map (5 files) | 0 | 402 passed | `ee0f7cf04b5aa7cf13c7003b5d32164665be4b967e0ec2a90227543a0b6965a2` |
| R | `test_roadmap_replay_x_row_head_freshness.py` | 0 | 16 passed (2915 s) | `63c8aa442d3c1d422da3d4965c2c4c0e908dfdd9f644381be38741730579a84d` |
| Q | Campaign C dossier gate and 3 PDC impact-map tests (4 files) | **1** | **4 failed, 79 passed** | `6d635ad8010aed8a98fd4b60537d45fed2eda816d1dc7a63faf3cf61bf773030` |
| C | Changed tests under `tests/` and `applications/*/tests` not in A, B or D, the `trace_x` files, the NPSC-5E recovery-plane freeze guard and the 10 PT-G01 `boundary-gates` test files (122 paths) | **1** | **3 failed, 2042 passed, 1 warning** (V4D-4) | `068fbfbea765f2f6d86d3e051318379a2f72ac4eddb23dfb103a2746d0a72e73` |

Run C was refused twice by the pytest memory admission (1.5 and 1.8 GiB free, no test executed) and ran on the third attempt with a longer admission wait. The check was not disabled.

Static checks:

| Check | Exit | Result |
|---|---|---|
| `check_intergrax_no_applications_imports`, `check_agents_no_tier3_imports`, `check_agents_vendor_imports`, `check_agent_registry_bypass`, `check_integration_vendor_imports` (`scripts/maintenance`) | 0 each | pass |
| `ruff format --check` on 180 changed Python files | 0 | formatted |
| `ruff check` on the same files | 1 | 16 errors, all in `intergrax/runtime/long_running/partial_results.py` (V4D-3) |

## Clause 1

Owners as in V4: Observability `DOMAIN:OBSERVABILITY`; Compatibility and replay `COMPAT-X`; W4 `ARCH-FREEZE` (OPD-04); Evidence debt `QUAL-X`; Strict GCA `PROD-Q`. `EVIDENCE_V4.md` states the current owner table and explains why the digest-bound receipt was not edited. MET.

## Clause 2

Runs A and B pass at the candidate. The result holds for the candidate only; "product-final revision" requires publication (OPD-133), which has not happened.

## Element 9

Facts, refreshed:

- OPD-127 records 14 merges as exceptions, not as clean: a red required `ci-smoke` on #2058, #2059, #2060, #2285, #2286, #2287 (Dependabot, all reverted); only `held-path-freeze` red on #2225, #2227, #2228, #2231, #2233, #2293, #2301, #2330. The note under it adds the informational reds on #2231 and #2330.
- Reverts verified: `6bee06cedb`, `03ff1406a8`, `89ac2c937c`, `7712296013` are ancestors of the candidate, and `pyproject.toml` blobs match for the two checked pairs. A revert does not make the merges clean.
- OPD-137: the Operator personally skipped the local lint gates once for commit `9b0301131ea2100701a66a23053a22f5b57c2f96`, one file (`partial_results.py`). It is stated here as that decision requires.
- Since `a506e17367`, commit messages show no other skip or bypass, and hooks, CI and governance configuration are unchanged.
- Development pull requests #2352 to #2364: all checks passed except on **#2357** (V4D-2).
- The campaign branch has no pull request and no CI run, so there is no per-commit gate evidence on it.

Element 9 therefore does not hold as written. Whether it counts as satisfied depends on an Operator decision that states: (a) whether the recorded exceptions (the 14 merges of OPD-127, including six with a red required check, and the skip of OPD-137) satisfy R19 element 9; (b) which history range element 9 covers; and (c) how #2357 is treated, since no record accepts it. This statement does not decide it.

## V4 findings

| Id | State at the candidate |
|---|---|
| V4-1 (HIGH, element 2) | **Open.** The Campaign C dossier gate is red again (V4D-1). The three `pdc_x` nodes still fail with 46 unmapped modules. OD-AF-79 does name exactly these three nodes (KR-31) and classes them OUT, but as an ARCH-FREEZE classification for stage T4 `277d417a70`; it states it decides no other SHA and no PASS claim. No Enterprise Campaign record applies it to R19 element 2 or to this candidate. The required CI checks and the OPD-131 run were not made. |
| V4-2 (LOW, W4 owner) | Closed by `EVIDENCE_V4.md`. |
| V4-3 (HIGH, element 9) | **Open.** Operator decision, see above. |
| V4-4 (LOW, omitted informational reds) | Closed by the note under OPD-127. |
| V4-5 (LOW, five COMPAT-X files without a recorded run) | **Dependency.** Another verifier covers them. `ECS-S2-01/INDEPENDENT_VERDICT_DELTA.md` on `ec-integration` commit `00055f23cc` reports a run at this candidate; that commit is not in the candidate and its content was not verified here. |
| V4-6 (LOW, waits for publication) | **Open.** |

Observations of V4 on D6-11: D-2 (denial reason named both tenant ids) is fixed in the application security wiring; D-1 and D-3 were not assessed again.

## New findings

- **V4D-1, HIGH, element 2.** `docs/project/maintainers/qualification/enterprise_campaign/ECS-S5-32/CAMPAIGN_C_DOSSIER.md:17` (and the `.json`) is stale. It states ladder G2 `75879377930b61c29c420ae3ab7aad2db47abc4e` and FCS and M3 `ef79ae447d...`; `ARCH_FREEZE_SHA_LADDER.md` at the candidate has G2 `4d605cc0ce7ed1a469ee4b9a42441a91e411d999` and FCS and M3 `277d417a70050850833c078bab1818be92d36145`. `tests/qualification/enterprise_campaign/s5_32/test_ecs_s5_32_campaign_c_dossier.py:32` (`test_committed_output_equals_builder_output`) fails. The dossier follows the ladder, so each later pin on `development` makes it stale again until it is rebuilt at the final revision.
- **V4D-2, MEDIUM, element 9.** Pull request #2357 (merge `120b41a11f`, 2026-12-27T07:34:55Z) was merged with `held-path-freeze` FAILURE, which `governance/merge_policy/protected_paths.yaml` treats as blocking (it is not in `informational_checks`), and with `arch-freeze-manifest-drift` FAILURE (informational). It is in the candidate's history, lies outside the V4 audit range and is not in OPD-127. All accounts share one login, so who merged it cannot be told apart.
- **V4D-3, INFO.** `ruff check` reports 16 errors (UP035, UP045, UP006) in `intergrax/runtime/long_running/partial_results.py`. The file has the same bytes on `development` and is the file of OPD-137. Any lint gate that selects it will report them.

- **V4D-4, HIGH, element 2.** The TRACE-X production composition registry is stale. `tests/qualification/trace_x/_trace_x_p4_production_composition_registry.py:222` registers the composition site of `intergrax/runtime/nexus/tools/nexus_execution_bound_catalog_tool_invoker.py` at line 147; commit `6b3aeb7102` (ECS-S5-42-MIN) added an import and moved it to line 148. Three tests fail: `test_txp4r5_q04_production_composition_registry_parity` and `test_txp4r5_q05_production_composition_negative_sensitivity` (`test_trace_x_p4_r5_closed_world.py:125`, `:135`) and `test_txp4r6_q02_production_composition_parity_unchanged` (`test_trace_x_p4_r6_closed_world.py:82`). The change of the invoker is not on `development`. No other composition change is reported by the failure; whether a required CI check selects these tests was not verified.

## What waits for the joint CI run

The one CI run needs the Operator's consent. It has to give: `Regression gate / ci-smoke` and `boundary-gates / boundary-gates` on the candidate, and the OPD-131 and OPD-132 runs (ENT-AUDIT, prod_q, broad LKW and DUP-X).

## Not checked

Full regression and any broad or gate-profile run; the COMPAT-X files (other verifier); PostgreSQL and Redis paths; commits on `ec-integration` after the candidate; GitHub rulesets; per-commit gate evidence on the integration branch.