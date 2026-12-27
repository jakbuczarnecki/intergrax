# IIAC Session B audit - ARCH-FREEZE RB-2 round g9

**DRAFT — PENDING VERIFICATION; no certification run, no activation**

Prepared by goal item AFS-W4-01-P371 (an implementer session, not an auditor). It carries no verdict and no signature. The independent auditor re-derives the facts, does the reading and writes the verdict.

| Field | Value |
|---|---|
| Role | independent-quality-auditor (Session B) |
| auditor_session_id | ________ |
| Audited commit | `4d605cc0ce7ed1a469ee4b9a42441a91e411d999` |
| Audited tree | `94974dc4f2505c42326b859f217c6225c450f12a` |
| Previous audited G (g8) | `75879377930b61c29c420ae3ab7aad2db47abc4e` |
| Pin state | G2 pinned by the delegate under OD-AF-51 (record OD-AF-99); not ratified by the Operator; merged to `development` as `7f6de042208e7b643574bd4dbd73933fe78269f2` |
| Policy | IIAC-2026-11-05.1 (IIAC-GOV-1) |
| Verdict | ________ (not audited) |

## 1. Authority and independence

To be written by the auditor. Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (1.8a, 1.8b phase C, AFS-W4-02).

## 2. Scope

Only the changed scope (spec 1.8a rule 2). The write set is every held-path file changed between the two G2 pins, listed in `audit_scope.json` with the git commands that produce it: 55 files, +957/-140 (intergrax 39, applications 16; 5 added, 50 modified, none deleted or renamed). `scripts/`, `agents/`, `.github/`, `pyproject.toml` and `uv.lock` do not differ.

Reading method: ________ (auditor).

## 3. Commit by commit

14 non-merge commits touch held paths. The count is held-path files per commit; the last two columns are for the auditor.

| # | Commit | Files | Subject | Product change (auditor) | Holds / weakens (auditor) |
|---|---|---|---|---|---|
| 1 | d02f5d3acc | 9 | bind RAG tool tenant to the run tenant (fail-closed) | | |
| 2 | 7be44796b8 | 7 | refuse wired-store tools and job-key reuse across tenants | | |
| 3 | ab2b225b47 | 7 | bind message bus, interaction, notify and trajectory tools to the run tenant | | |
| 4 | 56fc54fb5c | 2 | refuse tool calls of a run whose tenant differs from the wiring tenant | | |
| 5 | b3eacb8fcc | 6 | tenant-bind records, vector store, SQL, graph, document and codecraft tools | | |
| 6 | f7cb7cc146 | 1 | serve cloud task status and result only for a recorded tenant owner | | |
| 7 | af309f5fe4 | 3 | bind Celery by-id operations to the tenant task index | | |
| 8 | 1d22698ff1 | 18 | one host serves one tenant (M1, M2) | | |
| 9 | a1c5cb6d0f | 11 | bind the host tenant in the host layer, outside the execution core | | |
| 10 | 2ff335eab4 | 19 | gate self-composed worker runs, application-owned tools, contractor hosts and /runs admission on the host tenant | | |
| 11 | 899f4ec6b6 | 2 | gate a keyless strict contractor host on its composed host tenant | | |
| 12 | 4998e71681 | 1 | serve same-instance cloud task status from the recorded owner when no store is composed | | |
| 13 | 770a679a04 | 6 | fail closed in the vector store gate, exercise the real host binding in tests | | |
| 14 | fc9a64f51b | 1 | gate vector store health and collection listing on the run tenant | | |

## 4. Security, boundaries, gates

Preparer's text searches over the added lines of `intergrax`, `applications`, `agents` in the G2 diff (leads to check, not audit results):

- No added line matched `type: ignore`, a bare or `Exception`/`BaseException` except clause, `verify=False`, `shell=True`, an import starting `from agents`/`from applications`, `getattr(` or `hasattr(`.
- 12 added lines carry `noqa`, and no removed line does: `intergrax/queueing/providers/celery/celery_task_queue.py` 5, `intergrax/tools/registry/runtime.py` 4, `intergrax/tools/providers/records/handlers.py` 1, `intergrax/applications/_shared/application_owned_tool_conformance.py` 1, `applications/local_workspace_application/tests/host/test_lkw_host_tenant_gate.py` 1. OD-AF-99 states that the pre-commit hook forced such changes back and that the PR body lists them. The auditor judges them.
- One added `pytest.skip` (POSIX-only) in `tests/qualification/prod_q/test_prod_q_p0_integrity.py`. No test file was deleted.
- FRZ-SEC-06: none of the 55 held paths is under `intergrax/core/plugins`.

## 5. Evidence consumed

________ (auditor). Available: the PT-Q02 report for this G2 once it exists. The g8 dossier concerns the previous G2 and is not a g9 result.

## 6. Test matrix

Not run. See `test_matrix.txt`.

## 7. Findings

________ (auditor).

## 8. Points to examine (stated open in OD-AF-99)

- Cloud queue status and result are refused across instances, processes and restarts without a store; no current composition has a `DistributedKVStore` for a `CloudTaskQueue`.
- Celery by-id paths are refused where no KV store is composed.
- The unauthenticated non-strict local mode of the governed contractor application is not gated.
- The `document_parser.py` COMPAT-X entry is pending; the hits of OD-AF-90 and OD-AF-93 are accepted as heuristic false hits.
- 56 replay-X rows are PENDING VERIFICATION.
- The only full CI run of the package is red (run 52156543680 at `82c0e98eeb`); both causes are stated fixed and verified by targeted tests only.
- No row auditor has read the held delta (OD-AF-51 point 5).

## 9. Not verified and limits

To be completed by the auditor. This draft verified no behaviour and ran no test.
