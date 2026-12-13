# AHS-W2-07: treatment table for scaffold materialization and the MetaAgentSearchStrategy stub

Specification: `docs/project/maintainers/delivery-specifications/ADAPTIVE_HARNESS_DELIVERY_SPECIFICATION.md` (AHS-W2-07; contract C-DOC; evidence V-DOC; H14; RM section 14.2).

## Binding

- Base SHA: `d919674b22f913bf5c115d6f670a44550e2d7563` (`origin/development` when this file was written). Code locations below are at that SHA.
- This file requests no decision and changes no register status, specification text or code. It records the treatment in force only.
- Paths are relative to `docs/project/maintainers/plans/satellites/` unless stated: `TR` = `AHE_REQUIREMENTS_TRACEABILITY.md`, `PS` = `ADAPTIVE_HARNESS_INTELLIGENCE_agent_design_search.md`, `RM` = `ADAPTIVE_HARNESS_EVOLUTION.md`. Code prefix `P` = `intergrax/runtime/adaptive/agent_design_search`.

## Treatment sources

- **D-2** (scaffold deferred, reserved): TR section 6 (Operator decisions), row `D-2`; RM section 9 W2 and section 14.1 (OD-AHE-W2 option A with D-1..D-4); specification id `W2D-2` (decision index, specification section listing W2D-2 -> AHS-W2-07).
- **D-3** (deterministic rule-based proposals only, no model calls): TR section 6, row `D-3`; RM section 9 W2; specification id `W2D-3`.
- **Reservation:** RM section 14.2, row "Un-deferring scaffold materialization (AHI-ADAS-20)": reserved to the Operator and the ADAS owner. TR section 7.4: OQ-15 (scaffold deferral through W8; D-2 defers it for W2 only), OQ-17 (model-driven proposal off through W6).
- **Un-deferral record search:** searched `docs/`, `governance/`, `coordination/` and `agent-env/` (md, yaml, json) for "un-defer" and for W2D-2/W2D-3/D-2/D-3 decisions. The only hits are the reservation texts above (RM 14.2, TR rows, specification). No Operator and ADAS owner un-deferral record exists at the base SHA. Therefore no row is treated as un-deferred.

## Treatment table

| Row | Current register status (PS section ADAS plan; TR section 3 repeats it) | Treatment | Source | Code location at base SHA |
|---|---|---|---|---|
| AHI-ADAS-20.1 `AgentScaffoldBridge` | DEFERRED_WITH_REASON (scaffold; OD-AHE-W2 D-2) | Deferred | D-2: TR section 6 `D-2`; RM section 9 W2; reservation RM 14.2 | No `AgentScaffoldBridge` symbol anywhere in `*.py` |
| AHI-ADAS-20.2 sandbox materialization path | DEFERRED_WITH_REASON (scaffold; OD-AHE-W2 D-2) | Deferred | D-2 (same) | None; contracts only hold `scaffold_output_ref: None` (`P/contracts.py:1081`, `:1211`) |
| AHI-ADAS-20.3 scaffold pattern validation | DEFERRED_WITH_REASON (scaffold; OD-AHE-W2 D-2) | Deferred | D-2 (same) | None; contracts only hold `scaffold_pattern: None` (`P/contracts.py:1074`, `:1209`) |
| AHI-ADAS-20.4 scaffold output manifest | DEFERRED_WITH_REASON (scaffold; OD-AHE-W2 D-2) | Deferred | D-2 (same) | None |
| AHI-ADAS-20.6 AgentContract validation | NOT_STARTED (contract drafts are rejected, not validated) | Deferred | D-2: TR section 3 row 20.6 ("Deferred by D-2"); RM 14.2 | No validator; `P/static_gate.py:204` rejects non-empty `contract_draft`, `prompt_assets`, `tool_policy` and `capabilities` |
| AHI-ADAS-20.8 forbidden import/path checks (file/path part) | NOT_STARTED (configuration part only; file/path part deferred D-2) | Deferred (file/path part only) | D-2: TR section 3 row 20.8 ("file/path part deferred (D-2)"); the configuration part belongs to AHE-W2-01 and is outside this table | No forbidden import or path check in `P/static_gate.py` |
| AHI-ADAS-20.10 smoke test presence check | NOT_STARTED | Deferred | D-2: TR section 3 row 20.10; RM 14.2 | None; no smoke-test check in `P/*.py` |
| AHI-ADAS-40.9 `MetaAgentSearchStrategy` stub | NOT_STARTED (not implemented; W2 is rule-based only (D-3); no later delivering wave is decided) | Deferred | D-3: TR section 6 `D-3`; TR section 3 row 40.9; RM section 9 W2; OQ-17 (TR 7.4) | No `MetaAgentSearchStrategy` symbol anywhere in `*.py` |

## Result

- 8 of 8 listed rows: treatment = deferred, each with a cited source. 0 rows un-deferred (outcome B of AHS-W2-07). Consequence: AHS-W2-08 builds nothing and the rows keep their current status (specification AHS-W2-08, outcome B).
- Un-deferral stays reserved to the Operator and the ADAS owner (RM 14.2). If they choose it, the record must be cited here and the table revised; this task does not request it.
