# T-IGX-216-A | EC-17: repair three stale qualification probes (WB02, WB07, WB11)

Mandate: governance/mandates/M-003.yaml
Implementer session: local_2f9a9667-c71f-4b3a-8e66-5259632a21cc

## Scope

Three EC-15 probe commands failed on drift between tests, maps and the product.

- WB02: the cross-tenant isolation contract built the Weaviate store without a client, which now refuses vector
  operations. The test supplies a fake native client with one partition per tenant.
- WB07: two modules that name `RuntimeToolInvoker` in a type annotation or an error message are added to the
  harness reference allowlist.
- WB11: `runtime/adaptive/governance_pipeline.py` entered the PDC wave diff without a domain check. It is added
  to the impact map as an exact file and the map data is regenerated.

## Test contract

- `uv run pytest tests/unit/rag/vectorstore/test_vectorstore_cross_tenant_isolation.py tests/qualification/harness_01 tests/qualification/pdc_x/xd/test_xd_12_evol_ent_audit.py tests/qualification/pdc_x/p6_impact tests/qualification/ent_audit_x/unit/test_wd_evol_x_tree_mapping.py`

## Write set

- `governance/tickets/T-IGX-216-A.md`
- `intergrax/platform/enterprise_audit/data/changed_since_impact_map.v1.json`
- `intergrax/platform/enterprise_audit/impact_map.py`
- `tests/qualification/harness_01/catalog.py`
- `tests/unit/rag/vectorstore/test_vectorstore_cross_tenant_isolation.py`

## Out of scope

- The second WB07 failure (Nexus import in `memory_builtin_qualification.py`): fixed in pull request #1021.
- Merge.

## EC-16, EC-17, EC-18, EC-25 status

None of the four is accepted.

- EC-17: probes WB01, WB03, WB04, WB06, WB08, WB12 passed at `c9ebf113f` (pull request #1052); WB05 passed but its
  command differs from the preregistered hash. WB02 and WB11 pass with this change. WB07 keeps one failure fixed in
  #1021. WB09 is blocked on A4-040 (held by ARCH-FREEZE). WB10 is blocked on the EC-08 exit gates (#1021). The 13 W2
  items are not replayed and the 51 findings have no per-finding disposition: both wait for the probe runner (#1052)
  and EC-24 (partial, #1021).
- EC-16: blocked on EC-17 and EC-24.
- EC-25: blocked on EC-16, EC-17 and EC-24. The A4-003 and A4-004 gates exit 0 on this base. A2-001 and A2-002 need an
  independent audit and edits to roadmap files that M-003 excludes. A2-025 is still unverified: the finding matrix
  records it MERGED with empty ticket, pull request and merge SHA. A0-007 is not re-run.
- EC-18: blocked on EC-15, EC-16, EC-17 and EC-25.
- Reserved for the Operator: owner confirmation of the evidence-debt rows, severity ratings, changes of BLOCKS
  impact, exceptions, A4-040.

## Lifecycle state

quality_gate

## Review
