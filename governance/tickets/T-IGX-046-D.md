# T-IGX-046-D — EQO-A remediation node PT-D08 (batch DB-H): documentation under product-path prefixes (agents roster, Neo4j graph-store usage)

## Scope

Product-path documentation ticket of the integrated wave (master-plan node `PT-D08`; RW-PLAN v13 appendix A1 block `PT-D08 (T-IGX-046-D)`), from the Campaign A dossier findings EQOA-A4-041 and EQOA-A2-012 (baseline `258bbf6abb6fdbb92ef0185d058527fbb1e47f04`, PR #589), re-read at `origin/development` and `origin/arch-freeze/rw-train` (both files unchanged since the baseline). Four hunks in two files: in `agents/README.md` five roster rows, three corrected lifecycle values of existing rows and one label line under the roster table (the lifecycle column is a contract state, not a certification statement); in `intergrax/integrations/providers/graph_store/neo4j/USAGE.md` the replacement of a stale graph-store enablement sentence. Both files are product paths under `PRODUCT_PATH_PREFIXES`; no code, test or script changes. No PASS, closure, FRZ promotion, stage certification or independent-verification claim.

ACT-N11: any change to these paths breaks the IIAC activation until the single RB-2 re-pin. This ticket does not perform the re-pin; it rides in the wave train (pull request into `arch-freeze/rw-train`, lane 2 after PT-WA and PT-WB) and must not merge into `development` outside the train. Its approval line goes through a wave packet (OD-AF-22), because it touches product-path documents; the signing delegate alone does not approve it.

## Plan digest

Plan digest: f0dc7bdcda2a1d6df3342eb1881b89e799edd44bb626231f4ebd730e593e1dc2

Canonical plan: `governance/tickets/plans/PLAN_T-IGX-046-D.md`. The digest was computed with `scripts/governance/plan_digest.py`; it must be recomputed after any edit of the plan.

## Write set

```text
agents/README.md
intergrax/integrations/providers/graph_store/neo4j/USAGE.md
```

## Approved

Approved: operator-delegate @ 2026-11-18T09:48:29+01:00
Delegation: docs/project/maintainers/qualification/arch_freeze_program/RW_TRAIN_STANDING_DELEGATION_RECORD.md@881428fb231f34215a67364aa5788a4f2f986e83
Delegate session: local_64ab068c-841e-4021-9874-5d5ba65f95ff

## Implementer

Implementer session: local_99c37654-4b83-40fb-a4fe-c0d8547a792f

The independent review of this ticket must be done by a session that is not the implementer.

## Test contract

One process at a time, under the shared pytest lock (`D:/Projekty/_wt/_locks/pytest.lock`, at most 15 minutes):

- `uv run python scripts/docs/check_docs_domain_pairs.py`
- Reviewer check: the pull request lists exactly the two documents of the write set plus this ticket and its plan.

## Out of scope

`intergrax/tools/providers/rag/USAGE.md` and `docs/project/technical/guides/RAG_OPERATOR_GUIDE.md` (other stale selector mentions), every code, test, script, workflow, roadmap, FRZ checklist, PDC-X and IIAC record change, the IIAC re-pin (RB-2), GitHub settings, Docker, vendor work.

## Lifecycle state

quality_gate

## RW traceability (GA.2R)

Traceability only (RW-PLAN-AUDIT finding M7, ticket T-IGX-078-B). This section grants no write authority and changes no scope, plan, plan digest, approval or lifecycle state.

This ticket owns no row of the RW CODE_FIX inventory.

Binding: `docs/project/maintainers/qualification/arch_freeze_program/rw_plan_bindings.v1.json`. Lane, hard predecessors, merge position and mandatory tests of this ticket are in the live plan `docs/project/maintainers/qualification/arch_freeze_program/RW_PLAN.md`.

## AF-W3-BATCH-15-19 — PT-D08 qualification (2026-11-28)

**ALREADY_IMPLEMENTED_VERIFIED**: all four approved hunks exist. No document was edited again; write set is this ticket only. Actual executor: Codex under the Operator's batch-only commit/push exception; delivery target is development-as-train under the current mandate/live RW plan.

| Approved hunk | Current source verification |
|---|---|
| DB-H-H01 | Five rows present: BoundaryDemoAgent, ExternalContractorAdapterAgent, ModelRoutingQualifierAgent, ToolSelectionQualifierAgent, WebSearchQualifierAgent; their hosts/capabilities match the named manifests/contracts |
| DB-H-H03 | SignoffProbeAgent development; OrganizationWorkerAgent staging; Lab mock agents development. The roster's lifecycle values were compared with current contract declarations, including the two research contracts and the organization worker's get_contract |
| DB-H-H04 | Exact contract-state label is present under the roster; it makes no certification/readiness claim |
| DB-H-H02 | Neo4j usage names IntegrationProfile / IntegrationBinding.from_slug("neo4j"), create_default_rag_stack, resolve_from_profile / GRAPH_STORE and RagProfile.graph_rag_enabled; the removed graph_store_backend/env-selector authority is not restored |

`uv run python scripts/docs/check_docs_domain_pairs.py`: **exit 0**, 23 domain pairs / 8 feature pairs, execution SHA `b1768eaddb01627f84f09592449e39cec386b717`. Log `.tmp/session/codex/af-w3-15-19/gates/docs.log`, SHA256 `1c690cec493a899963152da2476d5ace4d6d1921062e9e52995cc5900c62085c`. No broad Python regression was added for this documentation-only qualification.

ACT-N11 consequence: both documents remain product-prefix paths, so a future post-audit change would stale activation until RB2. This batch changes neither document and contributes **zero new ACT-N11 paths**. In the measured canonical gate failure, roster-path lines=0, Neo4j-path lines=0; existing activation failures elsewhere are retained. No RB2 was performed.

Plan digest `f0dc7bdcda2a1d6df3342eb1881b89e799edd44bb626231f4ebd730e593e1dc2` and approval are unchanged. Lifecycle **quality_gate** means the scoped documentation qualification is ready for review; it is not independent PASS, ticket closure or FRZ promotion.

## Closure review (ARCH-FREEZE W3)

Review: PASS @ 1e59b5f0692eb9609df55ae6b62187426f97e5f2
Reviewer session: local_2ef8efa0-5c17-470f-9748-ba78904f8b97
Scope and residuals: graph store ownership. Residual: check INTERGRAX_RAG_GRAPH_STORE mentions in RAG usage and operator docs.
