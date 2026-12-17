# AFS-W6-06 independent verdict: TENANT-X, PROD-Q architecture scope and MCP-SERVER-X delta

Specification: docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md (Stage W6, AFS-W6-06; evidence V-AUD; contract C-AUD). Legacy refs PT-Q07, T-IGX-052-G.
Package audited: `docs/project/maintainers/qualification/AFS_W6_06_TENANT_PROD_MCP_AUDIT_PACKAGE.md` (#2157).

## Verdict summary

| Family | Verdict | Short reason |
| --- | --- | --- |
| TENANT-X (light targeted, inputs for TEN-REVAL) | **PASS** | 213 passed at S, equal to the executor; every FRZ-TEN-01..12 row is referenced by at least two `tests/qualification/tenant_x` files. TEN-REVAL itself (AFS-W7-06) and Operator promotion are not done by this record. |
| PROD-Q architecture scope (P0, Path B excluded) | **PASS** | 133 passed, 2 skipped at S; both skips are the recorded Windows platform skips. |
| MCP-SERVER-X delta `eadb1c21..G2` | **PASS** | 183 passed at S; the delta up to `b0e19bf61` has an independent MCP-RC re-audit (PASS_SCOPED); every behaviour change after it maps to a recorded correction and passes its targeted tests (27 passed). |

No FIX row and no unexplained red.

## Independence statement

- Auditor: AI agent session (Claude Code), host session `local_11da1461-1388-444e-977b-5f04f703d652`, CLI session `b6dc6e27-99a2-4f12-8f4d-06c8619b7303`, role `independent-quality-auditor`, started for W6 audits only.
- Distinct from: the planner/orchestrator (session `2507f248-c217-445f-bb9b-cff9fc52ab09`, side-session root `local_c5060c4a-b621-4b84-8571-5809de57e900`), the executor that wrote the package, the implementers of the audited code and tests, signers and the earlier MCP-RC / TENANT-X / PROD-Q auditors. This session wrote no audited material and changed nothing except this file.
- Limits: same model family as other campaign sessions; whether this satisfies RM@499 / Q2 is for the Operator.

## Pins and tree identity

| Item | Value | Check |
| --- | --- | --- |
| Audit pin S | `00234f0a3b38091a05d0b5306fb4cdf1e1110f27` (`origin/development` tip at audit start; package merge) | contains the executor base `18f8c0f3993c1473d2ff387123200807d3988619` |
| G2 | `bcb445293091656b47c22d6589b23398c0c23666` | `git diff --stat bcb44529 S -- intergrax agents applications`: empty |
| Held paths | `uv run python -m scripts.governance.verify_held_path_freeze --repo-root . --head HEAD` | 0 held paths changed since G2 |
| MCP prior verdict pin | `eadb1c2116feb0a2090b234a36fd4182bd6ace8d` (2026-11-12) | ancestor of G2 |
| `ARCH_FREEZE_FRZ_ACCEPTANCE_MATRIX.md` | sha256 `77e40863fed5baea5b4ed6ea91e3624ea7830e372235fc6ca8dd8b3d5d59c64e` | |

## Preregistration

Written to `.tmp/session/audit-w6-06/PREREG.md` before any run (sha256 `96ab0e84c708c6a2dd40f3c34c68701d70597e54ed88596e0868b2b970a585df`); a supplement (F) was appended before the supplementary run (sha256 after supplement `c6eb6107fad3bb689591200bb7cc8e13966109812d2098dd7bcca6499d1f996d`).

- (A) tenant_x 16 files: 213 passed, 0 failed/error. (B) mcp_server_x 12 files: 183 passed, 0 failed/error. (C) prod_q P0: 133 passed, 2 skipped (only `test_prod_q_p0_integrity.py:239` and `:305`). (D) every MCP behaviour change `eadb1c21..G2` maps to a recorded correction. (E) FRZ-TEN-01..12 are exercised by the A run. (F) post-re-audit MCP behaviour changes pass their targeted tests.
- Decision: per family PASS iff its run reproduces (equal or higher counts, 0 failed/error) and, for MCP, (D) and (F) hold; PROD-Q also needs platform-only skips; TENANT-X also needs (E). Any FIX row or unexplained red gives FAIL; a command not runnable locally is NOT RUN, not PASS.

## Results at S

All runs: Windows, one run each, no xdist, `--extra mcp`, unique basetemp under `.tmp/pt/audit-w6-06/`, the three package commands in parallel.

| ID | Command | Result | Executor | Verdict |
| --- | --- | --- | --- | --- |
| A | `uv run --extra mcp pytest -q -rs --basetemp .tmp/pt/audit-w6-06/a tests/qualification/tenant_x/test_*.py` | 213 passed, exit 0, 102 s | 213 passed | met |
| B | `uv run --extra mcp pytest -q -rs --basetemp .tmp/pt/audit-w6-06/b tests/qualification/mcp_server_x/test_*.py` | 183 passed, 81 warnings (fastmcp deprecation), exit 0, 225 s | 183 passed | met |
| C | `uv run --extra mcp pytest -q -rs --basetemp .tmp/pt/audit-w6-06/c tests/qualification/prod_q/test_prod_q_p0_*.py` | 133 passed, 2 skipped, exit 0, 125 s | 133 passed, 2 skipped | met |
| F | `uv run --extra mcp pytest -q -rs --basetemp .tmp/pt/audit-w6-06/f tests/unit/runtime/nexus/tools/test_p8_tool_invocation_enforcement_operation_id.py tests/unit/applications/test_mcp_fails_closed_posture_wiring.py tests/unit/applications/test_rw_tenant_mcp_client_asserted_tenant.py tests/unit/applications/test_wb_import_allowlist.py` | 27 passed, exit 0 | n/a | met |

Skips in C (judged individually): `test_prod_q_p0_integrity.py:239` POSIX-only process-group check; `:305` Windows cannot verify owned descendant termination without a job-object mechanism (the skip text says "STOP — ARCHITECTURE DECISION REQUIRED"). Both are platform skips, the same two the executor recorded; they are not passes and the descendant-termination property is not proven on Windows.

### (D) MCP-SERVER-X delta `eadb1c21..G2`

Paths: `intergrax/applications/_shared/mcp_*`, `intergrax/contracts/mcp_server_definition.py`; 17 commits, 16 files, +1494 / -833.

- `a45d0df1ba` .. `b0e19bf61b` (MRC-1..4, T-IGX-038-A..E; corrective loop `420f42a6b1` AF-01..AF-04 and AF-10): covered by the independent MCP-RC audits, first audit `PARTIAL` at `93a089d3c`, delta re-audit `PASS_SCOPED` at `b0e19bf61b` (`mcp_server_x/MCP_SERVER_X_RC_INDEPENDENT_REAUDIT_DOSSIER.md`, sha256 `fb4ba5a70ad20578513fec793ef4e1421b2ed7ba06d599ce3d89ad3e23aa4f34`; listed in `IIAC_OD_ACTIVATION_MCP_RC_2026-11-13.md`).
- After the re-audit (`b0e19bf61..G2`): ignoring whitespace and CR (`ec5c6bdaaa` is a line-ending restore), 11 files, +187 / -68; read in full:

| Commit | Change | Record | Classification |
| --- | --- | --- | --- |
| `e2989979ca` T-IGX-043-H | import prefix allowlist before `load_mcp_server_builder` imports; no allowlist and no `fail_closed` behaves as before | commit, `test_wb_import_allowlist.py` | opt-in hardening |
| `3379fb244a` T-IGX-051-A, `8e131a1eae` T-IGX-076-A | `assert_mcp_identity_composition`: with `fails_closed` refuse `LOCAL_DEV_EXPLICIT` or harness auth that verifies nothing; run-time identity refuses assertion-only identity; `harness_auth` passed through instead of `None`; flag sourced from `wiring_fails_closed` | AFS-W2-09 record (fail-closed posture), `test_mcp_fails_closed_posture_wiring.py`, `test_rw_tenant_mcp_client_asserted_tenant.py` | fail-closed hardening; default posture unchanged |
| `5e2fdb6415` T-IGX-199-A | custom host tool: generated-source `exec` mirror replaced by a `Signature.bind` wrapper with `__signature__` | commit record, T-IGX-199-A (#1036) | removes `exec`; same contract (covered by B) |
| `38a1c5429c` T-IGX-219-A, `f80e42ad36`, `b7b6dce705` | strict MCP partials; `getattr` replaced by typed access / `attribute_access.optional`; imports moved to `intergrax.http_auth` | commit records T-IGX-219-A (#1062), #1308, AFS-W3G-09 (#1543) | refactor, no intended behaviour change (covered by B) |
| `5e5e4f14e5` AFS-W3-22-P8 | catalog side-effect enforcement `operation_id` = the built request's `action` (`<canonical id>:<tool_id>`) instead of the bare canonical id, so the gate's `action == profile.operation_id` can match per tool | prod-delta disposition (`tests/qualification/roadmap_replay_x/_ecs_s2_01_rp6_prod_delta.py`), `test_p8_tool_invocation_enforcement_operation_id.py` (profile for tool A admits A, refuses B, bare id refuses) | recorded correction |

(D) met.

### (E) FRZ-TEN traceability

All twelve FRZ-TEN rows read PASS at their row SHAs with "FREEZE revalidation required: T-B7-TEN-REVAL". `git grep -l FRZ-TEN-<nn> -- tests/qualification/tenant_x` gives 2 to 5 files per row (TEN-12: 2, TEN-09: 3, TEN-07: 5, the others 4), all inside run A. Met for this item's purpose (inputs for TEN-REVAL); the row revalidation and promotion stay with AFS-W7-06 and the Operator.

## Not run

| Item | Exact command | Reason |
| --- | --- | --- |
| PROD-Q P1/P2/P3 live and strict reachability | `uv run --extra mcp pytest tests/qualification/prod_q/test_prod_q_p1_*.py tests/qualification/prod_q/test_prod_q_p2_*.py tests/qualification/prod_q/test_prod_q_p3_*.py` | live qualification deferred (`PROD_Q_OPERATOR_SCOPE_CLOSURE_2026_11_02.md`, Path B); out of this item's scope |
| PROD-Q P0 descendant termination on POSIX | `uv run pytest tests/qualification/prod_q/test_prod_q_p0_integrity.py` on a POSIX host | Windows host only |

## DF candidates (ACCEPTANCE FIRST, not fixed here)

- **DFC-W6-06-1 (LOW, evidence gap):** the PROD-Q P0 descendant-termination check (`test_prod_q_p0_integrity.py:305`) is skipped on Windows with "STOP — ARCHITECTURE DECISION REQUIRED"; no recorded decision was found in the package. The property is not proven on the Operator's Windows host.
- **DFC-W6-06-2 (LOW, traceability):** commit `5e5e4f14e5` changes MCP catalog enforcement behaviour under a subject that does not mention MCP; the change is recorded only in the prod-delta disposition and its tests.

## Not established by this record

No product defect claim; no FRZ row, parent status or IIAC change; no TEN-REVAL, no Operator promotion; one run each, no mutation testing.
