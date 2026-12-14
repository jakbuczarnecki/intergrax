# ECS-S2-01 REPIN 9 - the ADAS stage lifecycle event site

Not independently verified. This is the implementer's record. The existing GATE_V2 verdict (PR 1998) is another record and is not edited here.

## Trace of `stage_lifecycle.py:119` (`RuntimeBusStageEventSink.emit`, added by accbaae90, PR 1961)

- The site builds a fresh `RuntimeEvent` from a live `AgentDesignEvent` (`event.event_id`, `event.tenant_id`, `event.model_dump(mode="json")` and so on). It decodes no stored or wire data, and `schema_version` is not passed, so it stays at the canonical default (`intergrax/contracts/runtime_event.py:66`).
- The event goes to `RuntimeEventBus.record` (`stage_lifecycle.py:134`). `record` persists at `event_bus.py:397` through `as_evidence_persistence_port` (`event_bus.py:158-160`). The persistence call-site inventory already classifies that call site as `CANONICAL_VALIDATING_PATH` (`_compat_x_event_evolution_inventory.py:567`).
- Discovery reports the qualname as `emit`.
- The only construction of `RuntimeBusStageEventSink` in the tree is in `tests/unit/runtime/adaptive/test_ahs_w4_01_events_hooks.py`. I found no production caller.
- Conclusion: a fresh, non-persisted construction. No product code was changed.

## Change

In `tests/qualification/compat_x/_compat_x_event_evolution_r3_r1.py`:

- One evidence member, `ADAS_STAGE_LIFECYCLE_BUS_SINK_EVENT_EMISSION`, added to `_NON_PERSISTED_CONSTRUCTION_EVIDENCE`.
- One rule, `("runtime/adaptive/agent_design_search/stage_lifecycle.py", "emit", ...)`, bound to path and exact function.
- Discovery, the frozen sources and the other rules are unchanged.

A new file, `test_compat_x_event_evolution_stage_lifecycle_site.py`, holds 6 tests: the positive classification, rule integrity, and negatives for another function, another module, wire-shaped arguments (`**payload`, `**json.loads(...)`, a wire-derived `schema_version`, `force_persisted_reconstruction`) and an injected unclassified site.

## Mutation (not committed)

With the rule removed, the new file failed 3 tests and the f35 integrity test failed (4 failed, 9 passed, exit 1). The cause was `production RuntimeEvent constructors without positive evidence: ...stage_lifecycle.py:emit:119`. The rule was restored with `git checkout`.

## Runs

- New file plus f35 file, before the mutation: 13 passed. Exit code not captured; I piped it through `tail`.
- Mutation run: exit 1, 4 failed.
- Bounded run `rp9-a`: exit 1, 7 failed, 92 passed. The files were the new file, the f35 file, `r3_r1_gates` and `r3_p0_gates`. Log: `.tmp/session/tasks/rp9-a.log`.

## What stays red, and why

The 7 red tests are all in `test_compat_x_event_evolution_r3_r1_gates.py`:

- `combined_gate_passes_on_current_head`
- `probe_m_sanctioned_constructor_passes_classification`
- `compat_current_head_inventory_reconciled`
- `r3_candidate_semantic_identity_and_version_literal`
- `probe_q`
- `probe_r`
- `probe_s`

`collect_event_evolution_r3_r1_violations()` now returns only the pinned-counter findings:

- `raw_candidates 7639 != accepted current-head 7612`
- `exclusions 5519 != accepted current-head 5510`
- `semantic_surfaces 2120 != accepted current-head 2102`
- `current-minus-R3 raw count 7638 != replay accepted remainder 7611`
- `current-minus-R3 stable inventory fingerprint e9bc93d4... != replay accepted 899fde03...`

`combined_gate` and `probe_m` fail only because the combined verdict carries these counter findings. `probe_m` asserts `event_evolution_r3_r1_gate_passes` for the synthetic site, which returns the same inventory findings. Both `combined_gate` and `probe_m` were red before RP9 for the unclassified site as well. The counters are re-pinned once, later, by ARCH-FREEZE, so they are not touched here.

## Pinned counters

The change does not move them. At `origin/development` (before) and at this branch (after), the raw counts are identical: raw 7639, exclusions 5519, semantic surfaces 2120. The only findings that disappeared are the five that named the site, which are the unclassified reader and constructor findings, the canonical-version bypass count of 1, and the constructor without evidence.

## Not run

No broad test runs. Nothing outside the four files.
