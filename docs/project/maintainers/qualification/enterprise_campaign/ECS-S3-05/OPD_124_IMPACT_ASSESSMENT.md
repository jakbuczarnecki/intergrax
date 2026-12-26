# OPD-124 - impact assessment for EQOA-A7-013 (PDC-D6-R017, MCP exposure security)

| Field | Value |
| --- | --- |
| Order | OPD-124, `OPERATOR_DECISIONS_2026-12-26.md` |
| Date | 2026-12-26 |
| Revision of the fresh run | `8c9cbd383e` (branch `ecs-s3-05-opd`) |
| Status | applied, awaiting independent check. Not an independent audit. No register disposition, PDC row rating or FRZ status is changed here. |

## 1. What the closure conditions ask and what is open

- **EDER-F-0192** (`EXCEPTION_ACCEPTED`, impact `BLOCKS`, `FRZ-SEC-04`, task `AFS-W7-17`): R017 assigned to a named audit step (bounded run of the two MCP security modules with `fastmcp` present) or recorded as accepted scoped limitation under MCP-SERVER-X; FRZ impact stated. The bounded run exists (ECS-S5-18, 42 passed; section 2); this file states the FRZ impact (section 3).
- **EDER-D-0111** (`CLOSED_VERIFIED`, impact `NONE`): the PDC gap register row points to the MCP-SERVER-X scoped closure and its security evidence, and a non-author reviewer confirms. The pointer to the closure report was already present; the pointer to the MCP-ACC security test modules was missing and is added now through `scripts/qualification/pdc_x_requirements.py` (`REGISTER_EVIDENCE`) and the generated `PDC_GAP_REGISTER.md`. The row's status column stays `BLOCKED_EXACT_REASON`: it is the PDC rating, and `EX-D6-04` (`PDC_EXCEPTION_REGISTER.md`) leaves it to "the P8 auditor / Operator". The non-author confirmation is not on record (`reviewed_by`: "No separate reviewer").
- **EX-D6-04**: no record holds an auditor decision that a run is the R017 re-run. Still open.

## 2. Evidence for MCP exposure security at this revision

| Evidence | Revision | Result |
| --- | --- | --- |
| MCP-SERVER-X P7/P8 (`PASS_SCOPED` / `CERTIFIED_PASS_SCOPED`), MCP-ACC-04, -09..-12 | `abbe1525450da77da6801b080619a600c20cd497` | certified, scoped |
| ECS-S5-18, both security modules and P5 batch with `fastmcp`; checked by V-AUD (`CONFIRMED_SCOPED`) | `4148f6b699de83fd2969cce46a72de814e1d4a7c` | 42 passed, 0 skipped, exit 0 |
| ARCH-FREEZE M3 local runs `mcp_server_x_0`, `mcp_server_x_1` (`AFS_W7_05_M3_RUN_INDEX.md`, read only) | `026479a835588a281517cf302e390e6770b725bc` | 109 and 74 passed |
| This order: `test_mcp_server_x_p7_l2_security_trace.py`, `..._p7_l3_invoke_security.py`, `..._p7_l2_composition_exposure.py` (`uv run --no-sync pytest ... -q -rs -p no:randomly`) | `8c9cbd383e` | 65 passed, 0 failed, 0 skipped, exit 0 |

Source changes (`git diff --stat <rev>..HEAD` over `intergrax/applications/_shared/*mcp*`, `application_security_wiring.py`, `intergrax/contracts/mcp_server_definition.py`, the MCP exporter and result bounds, `intergrax/runtime/security`, `applications/*/mcp`):

- Since `abbe15254` (certification): changed substantially (31 files, +2524 / -1229; among them `mcp_server_engine.py`, `mcp_nexus_server.py`, `mcp_application_server.py`, `mcp_harness_principal.py`, new `mcp_identity_mode.py`, and 11 files of `tests/qualification/mcp_server_x`). The certification result alone does not cover the current code.
- Since `4148f6b699` (ECS-S5-18): 17 files, 33 lines changed for 33.
- Since `026479a835` (M3): no change in these paths.

Conclusion: the evidence holds at this revision because of the fresh 65-node run and the unchanged direct paths since M3, not because of the certification. The product tree outside these paths changed since M3; transitive imports were not diffed.

## 3. Impact

- **FRZ-SEC-04** (production auth bypass = 0; `OPEN`): no change. The R017 evidence supports the architecture-scoped part (missing or invalid credentials get HTTP 401, forged tenant or user assertions are rejected before execution, side-effect tools without authorization are denied). The live production part stays `OPEN` until `PROD-Q`.
- **FRZ-TEN-11** (no tenant widening by runtime extensions; `PASS`): no change. The MCP-ACC-11 and -12 nodes passed (other tenant's execution is rejected, forged tenant is a conflict, two servers keep tenants separate). Nothing found contradicts the row. The row's `PASS` rests also on evidence outside this assessment, which was not re-checked.

## 4. Not covered

- Live production profile, real identity provider, non-loopback deployment.
- Scope limits of the MCP-SERVER-X closure report: tools-only streamable HTTP on loopback with a reference server; substituted delegate or mocked host for ACC-09; cooperative host doubles elsewhere.
- The application-specific servers `applications/*/mcp/server.py`: the three modules run reference hosts, not these servers.
- The rest of `tests/qualification/mcp_server_x` was not run here; no CI workflow names that directory (search of `.github` and `scripts/ci`).
- Transitive dependencies of the MCP paths.

## 5. Proposals (not applied)

1. EDER-F-0192: `EXCEPTION_ACCEPTED` to `CLOSED_VERIFIED`, only after a non-author reviewer confirms this assessment and the 65-node run. Evidence: ECS-S5-18 disposition and V-AUD record, section 2 above, the gap register pointer. `frz_arch_freeze_impact` `BLOCKS` is not proposed for change here; it belongs to the ARCH-FREEZE task `AFS-W7-17`.
2. EDER-D-0111: keep `CLOSED_VERIFIED`, and record the non-author confirmation its closure condition names (today absent).
3. PDC-D6-R017 / EX-D6-04: the P8 auditor or the Operator decides whether the run lifts `BLOCKED_EXACT_REASON`.
