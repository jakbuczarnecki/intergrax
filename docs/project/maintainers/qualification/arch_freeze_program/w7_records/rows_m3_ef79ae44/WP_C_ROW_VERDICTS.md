# WP-C row verdicts at the pinned M3 (RPL, 4 rows; AFS-W7-18)

Item AFS-W7-05-P282. Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md`.

M3 = `ef79ae447d20f71099aea0a045c25c93f777cbe8`, final G2 = `75879377930b61c29c420ae3ab7aad2db47abc4e`. Records read at `origin/development` `524805e7c0f8df4f66d515de73d9ec1445b6384f`; `git diff --name-only ef79ae447d 524805e7c0 -- . ':!docs'` is empty.

Auditor: independent AI sub-agent, also the PT-VBN auditor. I authored, implemented, reviewed and merged no product, test or gate change that is audited here. Disclosed: in an earlier preparation read I named the smallest closing action for the log search defect of FRZ-RPL-04; implementers built the repair.

This record changes no row status and promotes nothing.

## Evidence at M3

| Ref | Evidence | Tested SHA | Result | Binding to M3 |
| --- | --- | --- | --- | --- |
| E1 | ENT-AUDIT-X FULL, run 51926915465 (`enterprise_audit_report.json` sha256 `6af97eb2…`) | M3 | PASS, certifying; 91 executed, 0 skipped, 0 non-zero; all 12 VBN checks exit 0 | exact |
| E2 | EBH-7 L3, run 51930252239 (`junit.xml` sha256 `e7502944…`) | TEST_EXECUTION_SHA = M3 | 769 cases, 0 failed, 9 skipped; 144 `ebh_5` cases and 19 `test_ebh_2a_public_contract_boundary_gate` cases passed | exact |
| E3 | `ci pt_v03`, run 51832108288 (`ebh_5.xml` sha256 `3d5658f3…`, `qualification_sha.txt` = `2faaf6edf6`) | `2faaf6edf6e52eabdb9a2ca8eaf69eb72cec75b4` | `ebh_5` 248/0/0/0, `harness_01` 134/0/0/0 | carried, C1 |
| E4 | Own local run of six files, Windows, `uv run pytest` (`wpc_rpl_nodes.xml` sha256 `ea24d7c1…`) | tree of `524805e7c0` | 49 passed, exit 0 | executable tree equals M3 |

E4 files: `tests/unit/tools/providers/observability/test_log_search_providers.py`, `tests/unit/architecture/test_rw_bnd05_provider_switch_gate.py`, `tests/unit/architecture/test_ebh_3_dependency_ownership_gate.py`, `tests/unit/architecture/test_nt_rpl_red_first_probes.py`, `tests/unit/applications/test_wf_colocated_drain_protocol.py`, `tests/unit/multimedia/test_rw_ctr_media_provider_contract.py`.

C1 (spec 1.8a rule 2): `git diff --stat 2faaf6edf6 ef79ae447d -- intergrax agents applications scripts pyproject.toml uv.lock tests/qualification/ebh_5 tests/qualification/harness_01` is empty. The other files that differ (`testing_support/npsc5f_*`, `tests/qualification/ebh_7`, `roadmap_replay_x`, some `tests/unit`) are not referenced from `ebh_5` or `harness_01` (`git grep`, no hit).

## Row verdicts

| Row | Verdict | Class | Evidence | Carry-forward | Closing action |
| --- | --- | --- | --- | --- | --- |
| FRZ-RPL-01 representative default provider replaceable | PASS | - | E1 (`VBN-REPLACEABILITY-MATRIX`, `VBN-REACHABILITY`), E2, E3 | E3 by C1 | none |
| FRZ-RPL-02 custom implementation proof exists | PASS | - | E1, E2, E3 (`ebh_5` behavioral proofs, 48 qualified rows with entries) | E3 by C1 | none |
| FRZ-RPL-03 replaceability not monkeypatch-only | PASS | - | E2, E3, E4 (log search node uses an injected HTTP transport over two providers) | E3 by C1 | none |
| FRZ-RPL-04 vendor or backend switch does not modify consumers | PASS | - | E1, E2, E4; source checks below | E4 on the M3 tree | none |

The four rows count only together with the PT-VBN result below.

### Source checks for FRZ-RPL-04 at M3

- F-RPL04-1 (log search bound to the Elasticsearch client) is closed: `intergrax/tools/providers/observability/service.py:80` accepts only `LogSearchBackend`. Both `elasticsearch` and `opensearch`, resolved through the catalog from an export of the M3 tree, implement it.
- No private attribute of another object is read under `intergrax/tools/providers` (AST search). No `.rest_client` or `._http_client` reach under `intergrax/tools`, `intergrax/runtime`, `intergrax/applications`, `applications`.
- Imports of vendor libraries and integration providers outside `intergrax/integrations` (AST set of module and import pairs, `intergrax`, `applications`, `agents`): 407 at `9d91c8120c`, 387 at M3; 20 removed, none added.
- `git diff 14db7353..ef79ae447d` adds no vendor slug literal outside `intergrax/integrations`.
- Weighed, not counted against the row: `intergrax/applications/_shared/scaling_wiring.py:74` passes `provider="celery"` (read as a place of selection); `errors.capture` looks up `capture_message` by name (a provider change needs no consumer change).

## PT-VBN (AFS-W7-04): holds at M3

The earlier acceptance was given at the candidate `9d91c8120c` (branch `afs-w7-04-p01-pt-vbn`, head `31d84352fb`). Source identity does not hold: 322 files under `intergrax/` differ. The acceptance is carried because the difference is behaviour-neutral for what each section judges, shown as follows, together with the M3 runs.

| Check | Result |
| --- | --- |
| `git diff --stat 9d91c8120c ef79ae447d` on the dossier, `runner.py`, `graph_store_bootstrap.py`, `llm_profile.py`, `llm_routing_wiring.py` | unchanged |
| Same on `rag/embedding/runtime/resolver.py` | one line changed; the fail-closed default is covered by `VBN-CORE-HARDCODING` and E1 |
| `tests/qualification/ebh_5`, `ebh_6`, `uv.lock` | two files, one import path and one path string after a contract move; registers unchanged |
| My register recount script run at M3 | output identical to `9d91c8120c` (69 records, 48/17/4, 56 matrix rows, substrate records, SQLite register 54 = 54) |
| `LLMProfile.lab()` sites | same set (line numbers ignored) |
| SQLite | no new `sqlite3.connect` or SQLite class; changes in SQLite-named files are import paths |
| Vendor imports outside integrations | only removals (above) |
| Cited source paths of the dossier | all exist at M3 |
| `check_manifest_digest` in `vbn_domains.v1.json` | `81c2635e…`, same as at `9d91c8120c` |

| Artefact | Verdict at M3 | Basis |
| --- | --- | --- |
| 2.1 Vendor/backend inventory | PASS | recount; E1 `ENT-A-VBN-01`, `VBN-INVENTORY-DRIFT` |
| 2.2 Core hardcoding register | PASS | E1 `VBN-CORE-HARDCODING`, `ENT-A-VBN-02` |
| 2.3 Replaceability matrix | PASS | recount; E1 `VBN-REPLACEABILITY-MATRIX` |
| 2.4 Fixed substrate registry | PASS (scoped) | recount; OD-AF-26 R1, R2, R5 |
| 2.5 Reachability proofs | PASS | E1 `VBN-REACHABILITY`; E3 by C1 |
| 2.6 Behavioral qualification | PASS | E3 by C1; E2 |
| 2.7 Current-head rollup | PASS | E1 |
| SQLite annex | PASS (scoped, OD-AF-26 R1, R4) | E1 `VBN-SQLITE-EFFECTIVE`; recount |

7/7 PASS at `ef79ae447d`, with the SQLite annex.

Limits kept from the earlier verdict: the hardcoding PASS covers the register and its rulings, not the absence of unregistered silent fallbacks; multi-process and multi-instance SQLite use stays outside the claim; the cause of the L3-R8 cross-process error is not established; CI does not run the local semantic wrapper matrix, and I did not re-run it at M3; no FREEZE-mode ENT-AUDIT run exists at M3 (the FULL run executed all 12 VBN checks).

## Counters

RPL: PASS 4, EXCLUDED 0, RESIDUAL 0, FAIL 0, NOT DETERMINABLE 0.

## Owed by the Operator

Nothing for these verdicts. The row status promotion (checklist and acceptance matrix, T-B7-PROMOTE-RPL) stays with its owner and is not done here.

## Findings for the deferred register

None.
