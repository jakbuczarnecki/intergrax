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

Windows, `uv sync --all-extras`. Base `373d175fe` (`development`); fix commit `3998c3c9c`.

- EC-01: **proven** at `3998c3c9c`. `uv run pytest tests/unit/architecture/test_ebh_4_r1_nexus_encapsulation_gate.py
  tests/unit/architecture/test_ebh_4_r1_r3_b6_r3_plugin_abi_gate.py
  tests/unit/applications/governed_contractor/test_prod_q_r1_r7_d4_strict_production_gca_launcher.py -q`: exit 0,
  40 passed. The four rejected mechanisms have no `git grep` match in `intergrax/`, `agents/`, `applications/`;
  `build_registry_projection` is defined once. The Nexus gate failed at the base
  (`memory_builtin_qualification.py` imported `runtime.nexus`); fixed by using the execution engine facade.
- EC-20: **unmet**. Run A at `373d175fe` (the import fix was edited into the tree during the run):
  `uv run pytest` over the three EC-01 files, `tests/unit/runtime/governance/test_runtime_context_governance.py`,
  `tests/unit/runtime/governance/test_gov_x2_r3_post_run_tenant_contract.py`,
  `tests/unit/agents/test_reference_harness_strict.py`, `tests/unit/applications/test_a4007_caller_import_refusal.py`,
  `tests/unit/scripts/test_a4007_migration_gate_allowlist.py -q`: 3 failed, 66 passed (one is the Nexus gate above).
  Both EC-owned governance files pass. Both ARCH-FREEZE-owned cases in `test_reference_harness_strict.py` fail
  (`strict production requires reliability_profile.dependency_concurrency_admission`); recorded, not reimplemented.
- EC-08: **unmet** at `3998c3c9c`. `uv run pytest tests/qualification/compat_x
  tests/qualification/roadmap_replay_x -q`: exit 1, 29 failed, 386 passed (24 compat, 5 replay). Observed causes
  (not every failure was diagnosed): inventory drift (raw candidates 7501 against accepted 7417), unclassified
  `RuntimeEvent` constructor and reader at `intergrax/runtime/events/queue_lifecycle.py:59`, unexpected shim paths
  `runtime/events/tool_event_summary.py` and `transport_read.py`, production delta since DUP-X. Pins, classifiers
  and source registers were not changed.
- EC-24: **unmet** (partial). A4-007 is shown closed by the negative tests in run A (all passed). CI
  governance-fast on `294cd8f7c` has 9 failures, owned by open PR #1007, which edits their test files:
  `test_review_run` (Windows path on Linux, 2), `test_cursor_stop_guard` (exit 3, 3), `rw_plan_phase_check3` (4).
  Findings and register reconciliation was not performed.

## Lifecycle state

in_progress

## Review
