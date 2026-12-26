# ECS-S5-42-FV - independent verdict on delivered fixes

Verifier: AI session, not an external audit

- Candidate: `a506e17367c579f60a3123702c3efc3cd94a66e7` (`ec-integration`).
- Scope: fixes already merged and waiting for a non-author verdict. The verifier wrote none of them.
- No product code, test, gate or existing record was changed. Each red control mutated the working tree and was
  restored with `git restore`; `git status --short` was empty after the run.
- Ancestry: `7a44d20ad` (PR 2029) and `8f7b2df6b` (PR 1994) are ancestors of the candidate (`git merge-base
  --is-ancestor`, exit 0).

## Verdicts

| Item | Verdict | Guard or fix | Red control (red, then restored) |
|---|---|---|---|
| B:EQOA-A4-015 (PR 2029, rows 8 and 46) | VERIFIED | `observability_wiring.py`, `task_memory_wiring.py` refuse STRICT without explicit persistence paths | row 8: 1 failed, 7 passed, then 8 passed; row 46: 3 failed, 11 passed, then 14 passed |
| B:EQOA-A4-027 (PR 2029, five sites, OPD-08) | VERIFIED (F1, F2) | three routers require `tenant_id`; lab MCP passes no default; lab tool wiring refuses without a tenant | lab / assistant / poc routers and tool wiring: 2 failed, 11 passed each; lab MCP: 1 failed, 12 passed; all restored to 13 passed |
| B:EQOA-A4-007 (PR 1994) | VERIFIED (F3) | `context_engine_resolver.py::load_context_engine` refuses an unpermitted `engine_ref` before `importlib.import_module` | 3 failed, 11 passed, then 14 passed |
| B:CAND:ECS-S5-19-C01 (PR 1994) | VERIFIED (F3) | same guard | same control |
| OPD-16 (PR 2018) | VERIFIED | `indexing_governance.py`: the allowed set is exactly the per-tool `rag.ingest_document` operation id | allowed set widened by `workspace.delete_file`: 3 failed, 13 passed, then 16 passed |
| OPD-16a (PR 2018) | VERIFIED on the invoker path (F4) | `invoker.py` refuses a side-effecting tool when both an applicable rule and an authorization port are missing | 3 failed, 3 passed, then 6 passed |
| V4-R3 / B:EQOA-A4-031 (AF-PKG2-D01), run-time guard | VERIFIED | `uaep_executor.py:392` raises `UAEPBlockedError` in production mode without context engine or LLM adapter | 3 failed, 1 passed, then 4 passed |
| V4-R3, build-time refusal asked by the row | NOT VERIFIED (not delivered, F5) | none: `UAEPExecutor(production_mode=True)` constructs without an engine; refusal happens at run | none possible |
| B:EQOA-A4-040 (AF-PKG2-D02) | VERIFIED (guard holds) | `development_serving_guard.py` refuses STRICT; serving classification gate | 3 failed, 17 passed, then 20 passed |
| B:EQOA-A2-049 (AF-PKG2-D07) | VERIFIED (guard holds; accepted residual stays) | directory-prefix path of `classify_restart_resume_path` | 2 failed, 1 passed, then 3 passed |
| R-REG5-HYBRID-PROOF-RESIDUALS | VERIFIED (F6) | fixed by `ea7018d1f7` | environment restore: 1 failed, then 1 passed; retriever tenant scope: 1 failed, then 1 passed |
| R-REG5-DG001-INMEMORY-VECTOR | VERIFIED (static and unit level) | fixed by `ea7018d1f7`: both DG001 support modules select `qdrant` | DG001B: 1 failed, 9 passed, then 10 passed; DG001D: 1 failed, 9 passed, then 10 passed |

Red pytest runs exited 1 and restored runs exited 0 in all 17 controls.

## Notes per item

- A4-015: `harness_host_runtime.py` calls `wire_application_observability` before the in-memory trace branch, so
  the refusal applies there too. `scenario_runtime_baseline.py` in-memory branch enables runtime events only when
  an explicit path is given, so nothing is selected from the environment. The lower-level `wire_task_memory`
  still reads the environment and is reached through the profile wrapper.
- A4-007 / C01: the only source of permission is `ContextEngineRegistry.permit_engine_ref`
  (`intergrax/context/registry.py:102`), exact match. A text search of `intergrax`, `applications`, `agents`,
  `scripts` and `proof_infrastructure` found no production caller; callers are tests. The intended caller is a
  trusted context plugin in its `register(registry)`. Profile data carries `engine_ref` but only reaches
  `load_context_engine`, so untrusted input cannot grant permission.
- OPD-16: the split is `LKW_INDEXING_OPERATION_ID = <canonical MSE operation id>:<rag.ingest_document>`; only
  `rag.ingest_document` is in the LKW allow bundle. OPD-16a is platform-wide in the invoker, not LKW-only.
- Residual R1: `run_flagship_proof` snapshots `os.environ` and restores it in `finally`. R2:
  `test_indexed_workspace_user_scope_contract` passes and fails under the reverted scope. R3: the DG001 tests
  `test_qualification_environment_uses_a_vector_store_the_strict_host_admits` cover both modules.

## Decision register: Operator confirmation for AF-PKG2-D01, D02, D07

Quoted from `docs/project/maintainers/qualification/ARCH_FREEZE_OPERATOR_DECISION_REGISTER.md`; the verifier
decides nothing here.

- Section preamble (about line 416): "Rows AF-PKG2-* record the decisions of 2026-12-13. They are a
  transcription relayed by the orchestrator; they are not Operator-written and carry no agent signature. On
  2026-12-13 the Operator ordered in the chat (English rendering): \"For all decisions choose the recommended
  answers autonomously without my participation and continue the roadmap to the very end.\""
- AF-PKG2-D01 (line 420): "Option (a). In a strict or production posture the executor raises `UAEPBlockedError`;
  the laboratory posture keeps the skip. This matches `NexusLoop`. The engineering change is owned work of item
  AFS-W3-23-P2; it is not landed by this row." Status: "**DECIDED** (as transcribed; in force when this register
  change is merged)".
- AF-PKG2-D02 (line 421): "Option (b): a rule per entrypoint class plus a count gate (eight direct sites in the
  tree). Strict-production paths adopt the hosted serving pattern. Development and example serving is a
  documented limitation, and the invariants it forgoes are written next to it." Same status.
- AF-PKG2-D07 (line 427): "Option (b). The residual is accepted." The known miss is written down: the detector
  scope of NT-04b and NT-07 (A2-049) is not widened; "No fixer ticket is opened." Same status.
- Authority column: "Transcription (not Operator-written) of the Operator chat order 2026-12-13, relayed by the
  orchestrator".
- Later rows: OD-AF-61 (line 137, RATIFIED) delegates to the orchestrator of goal arch-freeze "every decision
  that arises until the roadmap is complete" and "Ratifies by itself no SHA, pin, verdict or RESIDUAL".
  OD-AF-62 to OD-AF-78 (lines 138-153) name no AF-PKG2 row. No OD-AF decision that confirms AF-PKG2-D01, D02 or
  D07 was found.
- `OPERATOR_DECISIONS_2026-12-14.md`, line 55: "V4-R2, V4-R3, V4-R8: accepted limitation or requirement change;
  no recommendation was presented. V4-R3 and B:EQOA-A4-031 are the same decision (AF-PKG2-D01)."
- `OPERATOR_DECISIONS_2026-12-26.md` (OPD-101 to OPD-133): no statement found that confirms AF-PKG2-D01, D02 or
  D07. V4-R2 (OPD-104) and V4-R8 (OPD-102) are addressed there; V4-R3 is not listed.

## Findings

| Id | Severity | Finding | Location |
|---|---|---|---|
| F1 | LOW | Literal default tenants remain on MCP servers. They apply only without a principal in `LOCAL_DEV_EXPLICIT` identity mode; the factories pass no mode and the default is `HARNESS_BOUND`, so they are not reached on the serving path. Already recorded as `R-REG5-MCP-DEFAULT-TENANTS`. Shared helpers default to `"mcp"` under the same condition. | `applications/legal_application/mcp/server.py:35`; `applications/research_application/mcp/server.py:47,60`; `intergrax/applications/_shared/mcp_application_server.py:55`; `mcp_catalog_invocation_bridge.py:93`; `mcp_nexus_server.py:269` |
| F2 | LOW | Sixth-site search: one literal tenant on a serving admin route, `"local-dev"`, used only under the explicit local-dev auth bypass (no API key required or configured, no identity provider). | `intergrax/applications/_shared/agent_platform_admin_routes.py:72,183` |
| F3 | INFO | `permit_engine_ref` has no production caller, so a custom `engine_ref` works only if a plugin registers it. | `intergrax/context/registry.py:102` |
| F4 | LOW | Recorded limit of OPD-16a: a directly built gate still allows a tool that no rule names; `has_applicable_rule` ignores `enforcement_mode`. | `intergrax/runtime/policy/declarative_enforcer.py:89`; `CROSS_CUTTING_REGISTER.json` |
| F5 | MEDIUM | The build-time refusal and its negative test that the V4-R3 row asks for after Operator confirmation or amendment of AF-PKG2-D01 are not delivered. | `intergrax/runtime/nexus/uaep/uaep_executor.py:392` |
| F6 | LOW | Possible sibling of residual R1, outside the row (which names `run_flagship_proof`): the advanced harness also calls `bootstrap_indexed_proof_stack`, which writes `os.environ`, and no restore was found on that path. Not run. | `proof_infrastructure/governed_hybrid_knowledge_proof/harness.py:488`; `indexed_bootstrap.py:175-184` |

No BLOCKER or HIGH finding.

## Commands

Green run at the candidate, in the worktree, one pytest process:

```text
python scripts/hooks/igx_bounded.py run --name s5-42-fv-green --limit 1800 -- uv run --no-sync pytest <15 files> -q -rfEs
exit 0: 138 passed, 3 warnings in 217.67s; no skips
```

Files:

- `tests/unit/applications/test_ecs_s5_42_a4b_strict_persistence_paths.py`
- `tests/unit/runtime/nexus/test_dw1_a4_015_production_mode_posture_probe.py`
- `tests/unit/runtime/nexus/test_ecs_s5_27_n2_posture_rows.py`
- `tests/unit/applications/test_ecs_s5_42_a4b_tenant_required.py`
- `tests/unit/runtime/execution/test_context_engine_ref_guard.py`
- `tests/unit/applications/test_context_engine_wiring.py`
- `tests/unit/runtime/nexus/tools/test_ecs_s5_39_opp_no_rule_no_port.py`
- `applications/local_workspace_application/tests/host/test_lkw_indexing_operation_profile.py`
- `applications/local_workspace_application/tests/host/test_lkw_host_indexing_governance_wiring.py`
- `tests/unit/agents/test_uaep_executor_context_assembly_posture.py`
- `tests/unit/architecture/test_afs_w3_23_serving_classification.py`
- `tests/qualification/trace_x/test_trace_x_p6_restart_resume_directory_prefix.py`
- `tests/unit/proof_infrastructure/test_governed_hybrid_knowledge_proof.py`
- `tests/unit/scripts/proof/test_dg001b_r5_bootstrap_failure_qualification.py`
- `tests/unit/scripts/proof/test_dg001d_r4_supervisor_failure_qualification.py`

Red controls, one pytest process at a time:

```text
python scripts/hooks/igx_bounded.py run --name s5-42-fv-red --limit 5400 -- uv run --no-sync python .tmp/session/s5-42-fv/red.py
exit 0 (the script); per control: <python> -m pytest <tests> -q -rfE, red exit 1, git restore, exit 0
```

## Not checked

- No live strict host startup, no DG001 live runs, no Qdrant server.
- No broad suites and no CI result. Application tests touched by PR 2029 and not listed above were not run.
- The LKW model runtime proof (PR 2047) was not rerun.
- The environment restore of the advanced flagship harness (F6).
- Callers of the static `AgentEngine` helpers that build a `UAEPExecutor` in laboratory posture.
- Ways to reach `permit_engine_ref` through dependency injection or reflection, beyond the text search.
- MCP over live HTTP; FastAPI routes were exercised through `TestClient` only.
- `igx_goal test-claim` and `test-record` were not recorded for these runs.
