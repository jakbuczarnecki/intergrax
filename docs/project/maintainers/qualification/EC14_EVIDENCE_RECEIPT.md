# EC-14 / R14 evidence receipt: evidence debt (M-003)

Requirement: EC-14 of the [roadmap](ENTERPRISE_CAMPAIGN_ROADMAP.md) section 6, under the [evidence-debt rules](ENTERPRISE_CAMPAIGN_CLOSURE_CRITERIA.md#evidence-debt-rows-c05). Register: [`enterprise_debt_register/`](enterprise_debt_register/README.md). Date: 2026-12-08. Tested revision: `4a114c6689c724f844c7b686605227748c187eef` (base `development` `20d3a9139` plus the A3-011 fix).

Verdict: **EC-14 NOT MET.** 878 of 1073 rows are still `INGESTED` and no row is `CLOSED`. This receipt is author evidence, not an independent verdict, and closes no row.

## Register delta

`register.jsonl` is not changed by this package: before and after are both 1073 rows (1073 unique IDs), 195 `TRIAGED`, 878 `INGESTED`. `ec_register_triage.py --check` and `check_enterprise_debt_register.py` pass.

## Product fix

A3-011 (`EDER-F-0091`, LOW, impact `UNKNOWN`): the four `hasattr` probes under `intergrax/rag/vectorstore/` are removed. `LexicalHybridSupport` declares `_payloads` and `_documents` with empty read-only defaults, the beta soak checks a typed write capability, and the former four-site ratchet now forbids every `hasattr` in the package.

## Open rows whose product condition holds on the tested revision

Verified here so that a non-author reviewer can move them. The implementer does not close rows (register README section 6).

| Finding (`EQOA-`) | Row | Observed on the tested revision | Still needed to close |
|---|---|---|---|
| A3-011 | `EDER-F-0091` | fixed by this package; gate in `test_frz_typ04_vectorstore_reflection_gate.py` | impact class; non-author review |
| A2-012 | `EDER-F-0042` | Neo4j `USAGE.md` states that `RagProfile` has no `graph_store_backend` field | audit-need decision; non-author review |
| A4-002 | `EDER-F-0111` | pin stores derive `is_durable` from the backing store; negative tests pass | impact class; independent audit |
| A4-009 | `EDER-F-0118` | first-routable fallback is default-deny, LAB opt-in only; tests pass | independent audit |
| A4-030 | `EDER-F-0139` | organization store and session storage are admission-gated in PRODUCT/STRICT; tests pass | impact class; independent audit |
| A6-003 | `EDER-F-0174` | all 65 Python files under `tests/qualification/evol_x/` are mapped to a manifest check (the 12 historical stage SHAs were not replayed) | independent audit |
| A6-007 | `EDER-F-0178` | an unmapped product path escalates CHANGED-SINCE to FULL; tests pass | independent audit |

`EDER-N-0004` (DP-54): T-IGX-052-E merged (PR #993) with `scripts/qualification/ecap_section_2c_gate.py`. Not re-run here; the row needs a rating, an impact class and an audit-need decision.

## Command and result

```text
uv run pytest tests/unit/skills/test_skill_execution_pinning_durability_guard.py
  tests/unit/distributed/contracts/test_kv_durability_attestation.py
  tests/unit/runtime/nexus/test_fc1_agent_router_posture_and_fallback.py
  tests/unit/applications/test_fc2_memory_org_session_admission.py
  tests/unit/applications/test_af_c_mem_package_c_session_durability_admission.py
  tests/qualification/ent_audit_x/unit/test_wd_changed_since_default_deny.py
  tests/qualification/ent_audit_x/unit/test_wd_evol_x_tree_mapping.py
  tests/unit/rag/vectorstore tests/unit/qualification/test_ec_register_triage.py
  tests/unit/governance/test_check_enterprise_debt_register.py -q
exit 0: 223 passed, 5 skipped
```

The five skips need `qdrant-client` or `fastembed` (the `rag-guard` CI profile); they are not counted as passed.

## Open work and owners

| Missing | Rows | Owner |
|---|---|---|
| severity (`UNRATED`: 534 debt entries, 148 exceptions) | 682 | delegated rating session under [the rubric](enterprise_debt_register/SEVERITY_RATING_RUBRIC.md), non-author sample review; Operator confirms every `BLOCKER`/`HIGH` |
| impact class `UNKNOWN` | 489 | row owners; any change to or from `BLOCKS`: ARCH-FREEZE owner and Operator |
| non-template closure condition | 825 | row owners |
| independent-audit need `tbd` | 482 | row owners, after the impact class |
| next track `UNCLASSIFIED` | 423 | row owners |
| independent audit of triaged rows | 133 | independent auditor |
| exception acceptance and accepted limitations (23 candidates are currently `INFO`/`LOW` with impact `NONE`) | per list | Operator |
| `accountable_person` (empty on every row) and any evidence-debt owner confirmation or change | 1073 | Operator |
| A4-040 | 1 | ARCH-FREEZE (held) |

Findings with impact `BLOCKS` or severity `BLOCKER`/`HIGH`, and known-red rows, belong to EC-25 and are not assessed here.

## Observation outside the register

`run_beta_adapter_soak` (`intergrax/rag/vectorstore/soak/prod_slo.py`) soaks the in-memory harness store when the adapter factory raises or returns no writable store, and reports `passed`. A beta promotion readiness can therefore be positive without the adapter having run. Behaviour is unchanged here (existing tests require the fallback). Owner: `EBH-2G` / RAG vector store.

Follow-up fix: the fallback is removed. A factory that raises, returns the injected harness store, or returns no writable store now yields `passed=False` with a `not_run:*` reason. All three beta factories had raised on the `vector_store=` injection (so their earlier passes never ran the adapter); the soak now injects the harness as the adapter inner store (`store=`).
