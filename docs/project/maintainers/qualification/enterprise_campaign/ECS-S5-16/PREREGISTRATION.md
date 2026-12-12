# ECS-S5-16 (WB02, tenant isolation) preregistration (DES)

Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md`, block ECS-S5-15 .. ECS-S5-26, instance ECS-S5-16 (gap class G-IQ).
Findings: EQOA-A4-006, A4-027, A7-009, A7-028, A7-031, A8-006 (closure criteria WB map, WB02 "Tenant isolation").

This file is committed and pushed before any probe of this instance is run; `PREREGISTRATION.sha256` holds its SHA256. The commands and oracles below are fixed; EXE may not alter them. A deviation is recorded as a deviation, not edited here.
Producer stage only (DES, EXE, EVD, DIS). AUD, COR, DRV, CLS are pending and belong to later tasks. No product code is changed. All commands run from the repository root at one identified revision of `origin/development`, one at a time, no `-n`.

## Probes (exact commands)

P0 (historical WB02 command; its command-text sha256 is `3047a03f34fa136a81c56fdeb938ccfb93ae311037ade2eeaf254d333f7df1d0` in `eqo_closure/runs/wb02/DES_PREREG.json`):

```
uv run pytest tests/unit/runtime/nexus/tools/test_runtime_tool_invoker_cross_tenant.py tests/unit/runtime/security/test_sec_ent.py::test_defense_middleware_blocks_cross_tenant_scope tests/unit/rag/vectorstore/test_vectorstore_cross_tenant_isolation.py tests/qualification/tenant_x/test_tenant_x_p0_fast.py -q --tb=line
```

Pass condition: exit 0 and 0 failed. Skips are recorded with their count.

P1:

```
uv run python scripts/maintenance/check_runtime_event_tenant_propagation.py
```

Pass condition: exit 0 (every `RuntimeEvent(...)` in the emitter files binds `tenant_id`).

P2:

```
uv run pytest tests/qualification/tenant_x/test_tenant_x_r1_fast.py -q --tb=line
```

Pass condition: exit 0 and 0 failed (R1 silent-substitution detector).

P3:

```
grep -rnE "tenant_id[^=]*=[^=]*['\"](default|lab)['\"]" applications/local_workspace_application/serving
```

Informational scan: exit 1 / 0 lines means no default or lab tenant literal is written in the serving package; every line is a candidate residual and is listed.

P4:

```
grep -nE "GAP-TEN-UNK-05" docs/project/maintainers/qualification/EBH_7_GAP_REGISTER.md
```

Pass condition: at least one line; the text is recorded (expected claim: STRUCTURAL, N/A with evidence, not E2E).

P5:

```
uv run pytest tests/qualification/ebh_7/test_ebh_7_w6_tenant_e2e_behavioral_gates.py tests/qualification/ebh_7/test_ebh_7_b6_junit_skip_disposition_gates.py -q -rs --tb=line
```

Pass condition: exit 0 and 0 failed; skipped tests and reasons are recorded (`-rs`).

P6:

```
grep -nE "OD-EBH7-SCOPE-RESIDUAL|W1-PROD-DELTA" docs/project/maintainers/qualification/EBH_7_OPERATOR_DECISION_REGISTER.md
```

Pass condition: at least one line; the status text of each id is recorded.

P7:

```
grep -ciE "tenant" docs/project/architecture/REASONING_AND_COGNITION.md docs/project/architecture/CONTEXT_ENGINEERING.md docs/project/architecture/PLATFORM_FOUNDATION.md docs/project/architecture/ORCHESTRATION.md docs/project/architecture/SKILLS.md
```

Pass condition: per-file counts recorded (grep exit 0 if any file matches, 1 only if all are zero).

## Oracle per finding

| Finding | Hypothesis | Probes | Disposition oracle |
|---|---|---|---|
| EQOA-A4-006 (UAEP event tenant propagation) | The propagation gate is broken or not bound to the current module graph. | P1, P0 | P1 and P0 exit 0: hypothesis not reproduced, `EVIDENCED_NO_DEFECT` on the run revision. P1 non-zero: `CONFIRMED_DEFECT_FOR_COR`. A probe that cannot run: `EXACT_BLOCKER`. |
| EQOA-A4-027 (non-strict serving tenant default) | Non-strict serving surfaces silently substitute a default tenant. | P2, P3 | P2 exit 0 and P3 empty: not reproduced. P3 lines present: each is a candidate defect (recorded for COR) or an Operator-decision residual (`EXACT_BLOCKER` with owner). P2 non-zero: `CONFIRMED_DEFECT_FOR_COR`. |
| EQOA-A7-009 (GAP-TEN-UNK-05 N/A without replayed E2E) | The register states N/A without a replayed E2E. | P4, P5 | P4 line says STRUCTURAL N/A and P5 shows no replayed E2E for it: confirmed evidence deficiency; `EXACT_BLOCKER` (missing input: replayed E2E or Operator disposition), not a product defect. |
| EQOA-A7-028 (EBH-7 SCOPED with open production-delta items) | SCOPED closure leaves tenant guard items open. | P6 | Items open or retained: `EXACT_BLOCKER` (owner EBH-7 / Operator). Items closed: `EVIDENCED_NO_DEFECT` with the quoted line. |
| EQOA-A7-031 (mandatory tenant E2E skips as N/A) | Skipped mandatory tenant E2E rest on equivalents not re-executed. | P5 | P5 lists skips for EBH7-TEN-E2E ids: confirmed; `EXACT_BLOCKER` (routed-proof replay or Operator EBH-7 disposition). No such skips: `EVIDENCED_NO_DEFECT`. |
| EQOA-A8-006 (domain hubs without tenant rules) | Hub docs state no tenant/security rule of their own. | P7 | Any hub file with count 0, or a count of 1 that is only an out-of-scope mention (read at disposition): confirmed documentation deficiency; `EXACT_BLOCKER` with owner "Domain owners; PROD-Q". All five with a substantive rule: `EVIDENCED_NO_DEFECT`. |

Allowed dispositions: `EVIDENCED_NO_DEFECT`, `CONFIRMED_DEFECT_FOR_COR`, `EXACT_BLOCKER` (missing input and owner). No Operator decision is taken here. A finding classified as an accepted limitation is not closed by this task.
