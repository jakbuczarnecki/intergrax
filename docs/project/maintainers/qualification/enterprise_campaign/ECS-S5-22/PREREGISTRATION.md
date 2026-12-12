# ECS-S5-22 (WB08, model, context, memory): DES preregistration

Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md`, block ECS-S5-15 .. ECS-S5-26, row ECS-S5-22 (gap class G-IQ). The block states: "WB08 has no findings and closes on its reachability verdict (memory/context)". Closure criteria WB map (`ENTERPRISE_CAMPAIGN_CLOSURE_CRITERIA.md`): "no exclusive ID; reachability verdict on current memory and context code".
Stage: DES (producer). Findings routed to this area: none. The deliverable is one reachability verdict.
This file, `probes.py` and `../_s5_probe_lib.py` are fixed by `PREREGISTRATION.sha256`, committed and pushed before any probe of this instance runs. A change after that needs a dated amendment with a new hash; the first hash stays in history.

## Probes

Revision rule: probes run once at `origin/development` (fetched immediately before EXE), tree identical to it except documents under `docs/`.

- Pytest probe `PT22` (one invocation, no xdist; the cross-layer context and memory obligations of T-IGX-043-A/B, carried over from the earlier WB08 preregistration):
  `uv run pytest tests/integration/context/test_mem_xint6_cross_layer_e2e_certification.py tests/qualification/pdc_x/d2/test_d2_context_fidelity.py tests/qualification/pdc_x/d2/test_d2_compaction_roundtrip.py tests/qualification/pdc_x/xd/test_xd_02_agent_context.py -q --tb=line --junitxml=.tmp/proof/ECS-S5-22/run1/junit.xml`
- Static probe `ST22`: `uv run python docs/project/maintainers/qualification/enterprise_campaign/ECS-S5-22/probes.py .tmp/proof/ECS-S5-22/run1/static_results.json`. It builds the static import graph (all `import` / `from ... import` statements, including function-local ones, relative imports resolved, parent packages included) of every non-test Python file under `intergrax/`, `agents/`, `applications/`. Production roots: every module under `applications/`, `agents/`, `intergrax/cli/`, `intergrax/hosting/`, `intergrax/harness/`. Scope: modules of `intergrax.memory`, `intergrax.context`, `intergrax.runtime.context`, `intergrax.runtime.context_lifecycle`. A scope module is reachable when it is in the transitive closure of the roots.

## Oracle (reachability verdict)

| Observation | Verdict |
|---|---|
| `PT22` exit != 0 | `GATE_REGRESSED_AT_REV` (a confirmed defect; recorded for COR, not fixed here). |
| `PT22` exit 0 and `ST22` unreachable scope modules = 0 | `REACHABLE_AND_GATES_PASS`. |
| `PT22` exit 0 and `ST22` unreachable scope modules > 0 | `PARTIAL_REACHABILITY`: the unreachable modules are enumerated; each is a candidate dormant or dynamically loaded module. A static import graph cannot see dynamic loading (plugin registry, entry points, string imports), so the list is a candidate set; judging each module is an AUD/owner step, and the DIS records the list as an exact blocker (owner: memory and context module owners; input: independent per-module reachability judgement). |

Disposition vocabulary for DIS: `REACHABLE_AND_GATES_PASS`, `PARTIAL_REACHABILITY` with list, `GATE_REGRESSED_AT_REV`. AUD, COR, DRV and CLS are pending stubs.
