# T-IGX-185-A | Enterprise Campaign baseline and revalidation (EC-24, EC-01, EC-20, EC-08)

Mandate: governance/mandates/M-003.yaml
Implementer session: local_1ac2a085-5ad7-4c62-b11b-024c2818fd0c

## Scope

Establish real results (command, exit code, revision) on the current `development` revision for EC-24, EC-01,
the EC-owned EC-20 regressions and the EC-08 compatibility and replay gates, fix the defects EC owns, and record
the evidence. ARCH-FREEZE items are recorded, not reimplemented. Post-run governance, replay stores,
`nexus_loop.py`, `uaep_executor.py` and the GCA host are changed by another package and are not edited here.

An earlier uncommitted draft of this ticket named the agent session id `4497df20-c685-4dfd-a217-f833b8de25e6`.

## Test contract

- Commands and exit codes are listed in the evidence record below.

## Write set

- `governance/tickets/T-IGX-185-A.md`
- `intergrax/applications/_shared/memory_builtin_qualification.py`
- `tests/qualification/compat_x/_compat_x_event_evolution_r3_r1.py`
- `tests/qualification/compat_x/_compat_x_plugin_provider_r4_inventory.py`

## Evidence record

Windows, `uv sync --all-extras`. All runs at `33f9ec2fb` (branch merged with `development` `784eaef8d`).

- EC-01: **unmet**. `uv run pytest tests/unit/architecture/test_ebh_4_r1_nexus_encapsulation_gate.py
  tests/unit/architecture/test_ebh_4_r1_r3_b6_r3_plugin_abi_gate.py
  tests/unit/applications/governed_contractor/test_prod_q_r1_r7_d4_strict_production_gca_launcher.py -q`: exit 1,
  1 failed, 39 passed. `intergrax/runtime/task/worker_bootstrap.py` imports `runtime.nexus.artifacts.retention`
  (arrived from `development`; outside this write set, not edited). The import this package owned
  (`memory_builtin_qualification.py`) stays fixed.
- EC-20: **unmet**. The three EC-01 files above plus `uv run pytest`
  `tests/unit/runtime/governance/test_runtime_context_governance.py`,
  `tests/unit/runtime/governance/test_gov_x2_r3_post_run_tenant_contract.py`,
  `tests/unit/agents/test_reference_harness_strict.py`, `tests/unit/applications/test_a4007_caller_import_refusal.py`,
  `tests/unit/scripts/test_a4007_migration_gate_allowlist.py -q`: 34 passed (exit 0). The only failure in the set is
  the Nexus gate recorded under EC-01.
- EC-08: **unmet**. `uv run pytest tests/qualification/compat_x tests/qualification/roadmap_replay_x -q`: 23 failed,
  392 passed (18 compat, 5 replay). Observed causes (not every failure was diagnosed): inventory drift (raw
  candidates 7500 against accepted 7417, with dependent counters and fingerprints), replay `ecap_counter`
  reconciliation, production delta since DUP-X. Accepted pins and source registers were not changed.
- EC-24: **unmet** (partial). A4-007 negative tests pass (EC-20 run). PR #1007, which owned the earlier
  governance-fast failures, is merged and PR #1021 checks pass at `33f9ec2fb`. Findings and register
  reconciliation was not performed.

## Lifecycle state

in_progress

## Review
