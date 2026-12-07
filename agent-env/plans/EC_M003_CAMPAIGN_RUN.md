# Enterprise Campaign run under M-003 (working plan and checkpoint)

Mandate: governance/mandates/M-003.yaml
Requirements: docs/project/maintainers/qualification/ENTERPRISE_CAMPAIGN_ROADMAP.md (+ closure criteria, requirement trace) at 9969e1375.
Coordinator: successor of local_88233d76-2ca5-4397-b858-8d0d4b61daeb (its children local_7a10782d and local_db2fcf20 were interrupted by the Operator with no commits and a clean tree; do not resume them).
Local checkpoint only: agent-env/ is excluded from M-003, never commit this file.

## Steps

- [x] Read M-003, roadmap, closure criteria (base 294cd8f7c)
- [ ] P1 EC-06 + EC-05 + EC-07: T-IGX-184-A (implementer subagent, review, merge)
- [ ] P3 EC-24, EC-01, EC-20, EC-08: T-IGX-185-A (implementer subagent, review, merge)
- [ ] P5 EC-10..13 residue, EC-09 W4 settlement, EC-21 SCHED, EC-22 TRACE-X (T-IGX-186-A)
- [ ] P6 EC-14, EC-15, EC-17, EC-16, EC-25, EC-18
- [ ] P7 EC-19, EC-23; EC-26 blockers recorded

EC-02, EC-03, EC-04: proven, reuse while code is unchanged (verify unchanged in P7).

## Merge constraint (found 2026-12-07)

Implementer subagents commit under the coordinator's host session (local_1ac2a085-5ad7-4c62-b11b-024c2818fd0c), so this session can neither record the review PASS nor merge (C4/C5). A separate top-level session must review and merge: PR #1016 (T-IGX-184-A), PR #1021 (T-IGX-185-A). Offer it once the PRs are ready.

## EC-06 facts (static, 294cd8f7c)

- Contracts: intergrax/runtime/replay/contracts/{run_record_store,run_record_dto,artifact_store,artifact_dto}.py (read-only protocols; no save, no durable impl).
- Pattern: intergrax/runtime/governance/sqlite_execution_metrics_store.py.
- Composition: runtime/governance/production_governance_composition.py (ProductionGovernanceInputs, no consumer).
- Bridge: runtime/governance/post_run_governance_bridge.invoke_post_run_governance (returns None on blank ids). Consumers: nexus_loop.py ~1030, uaep_executor.py ~769.
- ARCH-FREEZE session active (PRs #1000-#1014): check open PR file overlap before editing shared files.
