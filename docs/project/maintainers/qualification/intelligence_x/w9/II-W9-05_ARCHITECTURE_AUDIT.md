DRAFT - no result, no acceptance.

# II-W9-05: independent architecture audit

Specification: `docs/project/maintainers/delivery-specifications/INTERGRAX_INTELLIGENCE_DELIVERY_SPECIFICATION.md` (IIS-W9-05; 1.8b phase D). `Q/` = `docs/project/maintainers/qualification/intelligence_x/`.

## 1. Requirement and evidence

| Clause | Evidence that will prove it |
|---|---|
| Output: independent scoped findings, reproducible checks, exact SHA, role provenance | Audit report with per-item verdict, severity, owner, commands and exit codes, limitations, independence statement |
| II-09, II-OPR-05, II-OPR-07; II-AC-01, II-AC-14 (independent component) | Checklist of section 3 |
| Positive: no competing runtime, no unresolved mandatory critical finding, accepted scope explicit | Items A1-A9 each with a verdict; scope statement |
| Negative: reject implementer self-certification, stale SHA, unresolved owner conflict | Auditor identity and history; every check run at the candidate SHA; conflicts of `Q/w1/II-W1-04_OVERLAP_MATRIX.md` disposed |
| Acceptance: exact candidate SHA, no duplicate owners or boundary regression; reviewer other than producer | The report and the named reviewing authority |

## 2. Preconditions and commands

II-W9-01 accepted; candidate SHA fixed; clean checkout; auditor who wrote none of the audited changes.

```
git rev-parse HEAD
uv run python scripts/maintenance/check_intergrax_no_applications_imports.py
uv run python scripts/maintenance/check_agents_no_tier3_imports.py
uv run python scripts/check_no_upward_application_imports.py
uv run python scripts/maintenance/check_closed_world_tier_gate.py
uv run python scripts/maintenance/check_context_tier0_import_boundary.py
uv run python scripts/maintenance/check_llm_routing_tier_boundary.py
uv run python scripts/maintenance/check_dependency_ownership.py
uv run python scripts/maintenance/check_application_ownership.py
uv run python scripts/maintenance/check_agent_registry_bypass.py
uv run python scripts/gates/check_not_composed_reachability.py
uv run python scripts/governance/verify_control_plane_consistency.py
uv run pytest tests/unit/architecture/test_tier_dependency_boundaries.py tests/unit/architecture/test_closed_world_tier_gate.py tests/unit/architecture/test_rw_gates_construction_ownership.py tests/unit/architecture/test_rw_gates_contract_census.py tests/unit/architecture/test_ebh_3_dependency_ownership_gate.py tests/unit/architecture/test_ebh_4_r1_r3_b6_typing_gate.py
```

## 3. Audit checklist

| # | Question | Where to look |
|---|---|---|
| A1 | One Execution Engine, planner, scheduler, memory, control plane, budget system; no parallel Intelligence layer (B-3, FA-12) | construction ownership and census gates; `Q/w0/II-W0-04_SEMANTIC_OWNERSHIP.md`; `Q/w1/II-W1-04_OVERLAP_MATRIX.md` |
| A2 | Tier and import boundaries, including the Nexus import rule | tier checks and the EBH-4 gate |
| A3 | Canonical path reachable end to end: admission, Execution, plan, UAEP, ToolRuntime, verification, outcome | `Q/w1/II-W1-03_CONNECTIVITY.md`; end-to-end run records |
| A4 | Authority only narrows; goal revision and delegation cannot widen it | diff of `intergrax/runtime/execution/authority/` and `intergrax/runtime/governance/` |
| A5 | Tenant, principal, budget and evidence lineage on every hop | notes II-W8-04, II-HW-F, II-HW-G, II-HW-I, II-MERGE-M3 |
| A6 | Every new port has a named owner; an unbound port refuses | per-wave notes |
| A7 | Frozen contracts unchanged; EVOL-X class recorded for each contract change | diff of `intergrax/contracts/`; change classes in the W6 notes |
| A8 | Every entry of the unratified census list has a disposition | `tests/unit/architecture/rw_gates_contract_census_unratified.txt` |
| A9 | Every claim in the notes traces to evidence at the candidate SHA | `Q/II_PHASE_B_PORTFOLIO.csv` and phase B records |

## 4. Known residuals to dispose (from the notes; confirm in code at the candidate)

- LKW: a strict serving host refuses to start with goals enabled; agent identity for post-run governance and a receipt owner are open (`Q/w8/II-HW-A_LKW_GOAL_HOST.md`).
- Consumer contract: no host registers a consumer; the adapter trusts the host's actor identity; `consume_goal` is callable without the adapter; the user is not bound to the accepted goal (`Q/w8/II-W8-07_CONSUMER_CONTRACT.md`).
- Capacity is process-local; the cost of a model call in flight is process state; DEC-07 open (`Q/w8/II-W8-01_CAPACITY.md`, `Q/w8/II-W8-02_DISTRIBUTED_BUDGET.md`).
- Resume gaps: uncertain ledger actions, no PostgreSQL idempotency ledger, missing-checkpoint handling (`Q/w8/II-W8-03_PROCESS_LOSS.md`).
- Autonomous Work: process-local replay guard; no link from `WorkerGoal` to the accepted goal revision; direct service users bypass checks (`Q/w8/II-W8-06_AUTONOMOUS_WORK_GOALS.md`).
- Ingest tools read any local path on hosts without read roots; document listing ignores namespace (`Q/w8/II-HW-I_STORE_TOOL_SCOPE.md`).
- `message_bus.enqueue` idempotency key not scoped by user; open tool decisions (`Q/w8/II-MERGE-M3_TENANT_BINDING.md`).
- `AgentMessage` has no runtime producer (`Q/w8/II-W8-04_TENANT_ISOLATION.md`).

## 5. Results

| Field | Value |
|---|---|
| Candidate SHA; auditor and role provenance | not measured |
| Verdict A1..A9 | not measured |
| Command exit codes | not measured |
| Findings with severity and owner | not measured |
| Accepted scope and limitations | not measured |

## 6. Who judges and stop rules

A separate qualified reviewer, never an implementer of the audited change. An unresolved duplicate owner or critical boundary finding holds II-W9-06 and everything after it. A new candidate SHA needs an independent delta audit of what changed; an audit scope mismatch needs a new delta review before acceptance.
