# Confirmation of the second repair set at the candidate head (not a verdict)

## 1. Header and status

- Item: AFS-W7-05-P180. Package WP-F (AUD, EVOL, FRZ).
- Candidate read: `14db7353cbb8aa74cf25cd76210d3f368e660809` (head of `afs-final-repair-package-2`, PR 2317, not merged, not pinned). Earlier read: S = `f8aae0177bdcdbaa61a29ed19fac6b20faf94548`. The delta holds the second and third repair sets.
- G2 in force: `f8085e40f474460bf00fa8cc0357d539f4cecd53`.
- This read counts for nothing until a verdict at a pinned M3. No row status changes.
- Not counted before the pin: committed generated manifests, their README, the held-path freeze file, the ladder and fingerprint pins.

## 2. The fact that failed a row at S

| Row | Fact | Still true at the candidate | Where |
| --- | --- | --- | --- |
| FRZ-FRZ-08 | `composition-manifest-false-not-composed-mark`, EX-L-10 (`intergrax/runtime/long_running/scheduler.py` marked `NOT_COMPOSED`) | no | manifest generated from the candidate tree: EX-L-10 is listed in `reopen_trigger_occurred` with no mark and quotes the later fact of `PDC_TO_ARCH_FREEZE_RESIDUAL_QUALIFICATION.md:174`; rule in `scripts/maintenance/check_arch_freeze_manifest_drift.py`, functions `later_facts`, `reopen_trigger_occurred`, `residual_marks` |

The row still does not pass: two other entries of the same list state the same kind of false fact (section 4).

## 3. Rows and the delta S..candidate

| Row | At S | At the candidate (preparation) | Places read | Reason | Confirm at M3 |
| --- | --- | --- | --- | --- | --- |
| FRZ-AUD-01 to 10 (each) | untouched | untouched by S..candidate: result at S stands | path diff | No change in the audit product, its tests, `.github` or `governance/` | the CI audit runs these rows cite |
| FRZ-FRZ-11 | untouched | untouched by S..candidate: result at S stands | path diff | as above | - |
| FRZ-EVOL-01 to 10 (each) | WOULD PASS | WOULD PASS | path diff; `testing_support/change_safety` and `evol_x` unchanged | Only the product tree read by the real-inventory arms moved. For EVOL-04, four symbols were added to a contracts module; `compat_x` was not re-run | `evol_x` and `compat_x` at M3; EVOL-04 keeps the open Operator point on `intergrax/integrations/contracts/document_parser.py` |
| FRZ-FRZ-03 | WOULD PASS | WOULD PASS | the changed `ebh_2a` module (Dimension A), run at the candidate | 19 passed; the full getattr gate is OK, so the cause of the red `ci full` run at S is gone | all 57 mandatory nodes and the full gate green at M3; `ci full` 51731362934 was still running when read |
| FRZ-FRZ-04 | NOT DETERMINABLE (P) | untouched by S..candidate: result at S stands | path diff | The SHA ladder is unchanged | the pin step records the SHAs |
| FRZ-FRZ-05 | WOULD PASS | WOULD PASS | contract manifest generated from the candidate tree | Differs from the S output in provenance lines only | regenerate at the pin, drift check green; open Operator points (CTR-04) |
| FRZ-FRZ-06 | WOULD PASS | WOULD PASS | layer manifest, same generation | 91 units, R1 0, R2 0, R4 0 | as above; `boundary-gates` (success on the PR, run 51731121500) |
| FRZ-FRZ-07 | WOULD PASS | WOULD PASS | ownership manifest, same generation | Generates; differs from the S output in a provenance line only | regenerate at the pin, drift check green |
| FRZ-FRZ-08 | WOULD FAIL, MEDIUM | WOULD FAIL, MEDIUM | composition manifest, same generation, and section 4 | EX-L-04 and EX-L-14 | - |
| FRZ-FRZ-12 | NOT DETERMINABLE (E) | NOT DETERMINABLE, class E | PR audit run 51731121336 (`ent-audit-pr-gate` only) | No FULL or FREEZE audit run exists at the candidate | FULL and FREEZE enterprise audit and `boundary-gates` at M3 |
| FRZ-FRZ-01, 02, 09, 10, 13 | W8 set | W8 set | - | no result | - |

## 4. FRZ-FRZ-08: entries that are still false

Cause key for both: `composition-manifest-false-not-composed-mark`. Severity MEDIUM. Both facts were already true at N = `9d91c8120c83b6de36e1d7f164f78e351ee97002` and at S; at S I stated that I had not verified these two entries. Neither entry carries `mark_covers`, so by the manifest's own definition the mark covers everything under `affected_paths`.

| Entry | The manifest states `NOT_COMPOSED` for | The tree composes it | Strength |
| --- | --- | --- | --- |
| EX-L-04 (gate PENDING) | the whole directory `intergrax/integrations/providers/vector_store` | `intergrax/integrations/registry/bootstrap_core.py:26-27` registers the in-memory and Qdrant providers; `intergrax/rag/bootstrap/rag_stack_bootstrap.py` calls `create_vectorstore_manager`, which reaches `intergrax/rag/vectorstore/bootstrap/integration_vectorstore.py:143`; the shared application layer builds that stack (`intergrax/applications/_shared/rag_runtime_bridge.py:101`, `memory_vector_wiring.py:205`); `applications/local_workspace_application/workspaces/indexed_vector_verifier.py:39` calls it directly | composed by the ordinary path |
| EX-L-14 (gate PENDING) | `intergrax/rag/graph/providers/cypher_rag_graph_store.py` | `intergrax/applications/_shared/rag_runtime_bridge.py:61-80` turns GraphRAG on for a `PRODUCT` profile with a `GRAPH_STORE` binding; `intergrax/rag/bootstrap/rag_stack_bootstrap.py:116` calls `create_rag_graph_store`; `intergrax/rag/graph/bootstrap/graph_store_bootstrap.py:27` constructs `CypherRagGraphStore` | composed by configuration; I found no shipped host that binds a graph store. This is the same shape as EX-L-10 ("composed opt-in, no shipped host configures"), for which the third set removed the mark |

The planned non-composition gates for these two (`RW_PLAN_v13.md` rows NT-ROW-126 and NT-ROW-136, "composing from a STRICT/PRODUCT root raises") have no declaration in `scripts/gates/not_composed_declarations.py`, and for EX-L-14 the `PRODUCT` path above composes instead of raising.

Counter-reading, stated for the verdict: the manifest says a mark is valid only with a gate and these two say PENDING, so a reader could treat them as unproven marks and not as claims. I do not take it: they sit under `not_composed` with mark `NOT_COMPOSED`, and I applied the same standard to EX-L-10, which was PENDING too.

Smallest closing action, one change for both: the generator stops listing an entry without a declaration gate as `NOT_COMPOSED` (a separate list, mark NONE, composition not proven), with its unit test.

- Held path: yes (`scripts/maintenance/check_arch_freeze_manifest_drift.py`).
- Recorded disposition: not changed by that action. The Table A condition of both exceptions ("acceptable only with a gate and a mark") then stays unmet; that belongs to the exception rows and the owner of the disposition, not to this package.
- The document route (a later-fact row in the residual document, not a held path) does not work alone: EX-L-04 already records "no" there, and writing "yes" for EX-L-14 would assert a reopen trigger that I have not established.
- The other route, a real fail-closed gate, needs production code and declarations (held path: yes) and cannot be true for EX-L-04 as a whole directory.

Completeness within the `not_composed` list (10 entries at the candidate): the other 8 carry a gate and `mark_covers`, and `check_not_composed_reachability.py --closed-world` passes (exit 0, 8 capabilities, 20 entry symbols), so their marks hold for those symbols. EX-L-04 and EX-L-14 are the two entries without a gate. So the list of false `not_composed` entries is complete within that list. Not verified: the other mark lists of the composition manifest and its module inventory.

## 5. Own runs at the candidate

Detached scratch worktree at the candidate, locked environment, no xdist.

| Run | Result | Exit |
| --- | --- | --- |
| `check_arch_freeze_manifest_drift.py generate` into a scratch directory | manifests written | 0 |
| `scripts/gates/check_not_composed_reachability.py --closed-world` | closed world holds | 0 |
| `scripts/maintenance/check_harness_no_getattr.py` | full scan OK | 0 |
| `pytest tests/unit/architecture/test_ebh_2a_public_contract_boundary_gate.py` | 19 passed, JUnit sha256 `37e41ad48de65768bdcefa190f0ee3161cfb2a453074692890215c73f2696c4d` | 0 |

A first call of that test with `-p no:cacheprovider` ran no test (exit 4, the flag conflicts with the configured `cache_dir`).

## 6. Limits

- Not run: `evol_x`, `compat_x`, the other freeze selection modules, the generator unit test, FULL or FREEZE audit.
- PR runs `arch-freeze-manifest-drift` (51731121968) and `held-path-freeze` (51731121437) are red; their logs were not read. Both concern files the pin commit moves, by inference.
- The documents of the second set were not read row by row; no row of this package cites them.
- The compositions in section 4 were traced by reading the code, not by starting a host.
