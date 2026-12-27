# WP-E final ruling: FRZ-HRN-02 and FRZ-HRN-08 at T4 `277d417a70050850833c078bab1818be92d36145` (AFS-W7-05-P324)

Recorded from the independent row auditor's reply (item id in the title). Section 7 read at `a3369f5eba`; nothing committed, no tests run.

| Row | Verdict at T4 |
| --- | --- |
| FRZ-HRN-02 | **NOT DETERMINABLE, class P.** A records-only fix changes it to PASS. |
| FRZ-HRN-08 | **NOT DETERMINABLE, class O.** RESIDUAL is decided for the named remainder, but two items fall outside it. |

This replaces the RESIDUAL I gave for HRN-08 earlier. WP-E total: 26 PASS, 2 not determinable.

I also need to correct my last reply. I took "11 `NOT_COMPOSED`" from `composition_manifest.draft.json`. The writer is right that the final `composition_manifest.json` has 8, plus EX-L-04 and EX-L-14 as "not proven" and EX-L-10 as "reopen trigger occurred".

## One finding on row G
A strict-profile direct ACP run can open a default sandbox session instead of refusing. This is a static reading, not reproduced.
- Strict mode is set from the host profile (`intergrax/agents/authoring/acp_run.py:349-350`).
- The session hooks call `attach_isolation_to_exec_ctx` (`intergrax/runtime/nexus/agents/acp_uaep_shim.py:186`).
- The request metadata there is copied from the caller's request (same file, around lines 137-146).
- Only `graph_executor.py:1061-1068` puts the posture's sandbox manager into that metadata.
- Without it, `intergrax/runtime/workspace/exec_ctx_isolation.py:28-32` returns a default `SandboxSessionManager()`, used when `isolation.sandbox` is requested.

The session still has an operation allowlist. I have not established that a shipped strict host takes this path.

## FRZ-HRN-02
Section 7 covers all 26 rows. The row is not PASS for two reasons:
- Its row G line says "Strict posture refuses every use without a configured sandbox", which the finding above contradicts.
- Its run references point to my verdict file, which is in neither `origin/development` nor `a3369f5eba`.

**To reach PASS (records only, no new pin; the writer provides):**
1. Include `rows_m3_ef79ae44/WP_E_ROW_VERDICTS.md` (branch `afs-w7-rows-wpe-m3-ef79ae44` at `718d0d3c7e`) in the same records publication.
2. Append this to section 7:

> ### 7.6 Auditor readings at T4 (correct 7.1)
> Row G: the sentence "Strict posture refuses every use without a configured sandbox" holds for `NexusLoop`, the graph path and `UaepExecutor`'s own manager. It is not shown for the direct ACP session path: `acp_uaep_shim.py:186` calls `attach_isolation_to_exec_ctx`, only `graph_executor.py:1061-1068` supplies the sandbox manager in metadata, and `exec_ctx_isolation.py:28-32` otherwise returns a default `SandboxSessionManager()` whatever the posture. Static reading, not reproduced.
> Row F: holds. `ContextManager` is built at `application_environment_context_composition.py:107` (with an engine), `nexus_loop.py:402` (guarded) and as the default at `graph_executor.py:283`; the only `GraphExecutor` construction found (`nexus_loop.py:463`) passes the loop's manager.
> Row R: at the vector store layer, vespa validates scope (`vespa/adapter.py:99`, `:135`, `:156`), native milvus CRUD refuses (`milvus/rag_store.py`), and the typesense and milvus integrations delegate to a required inner store. The tool path is outside this layer.
> Row C: "core" is read as the row's owner, core/plugins. No vendor-name comparison was found in `intergrax/core`; `runtime/transport/bootstrap.py:36`, `:52` select a transport backend and are not plugin runtime.

I will confirm the appended text by reading it. CE-02, backup/restore and the section 16 counts do not block this row.

## FRZ-HRN-08
**Items with authority**

| Item | Authority |
| --- | --- |
| `parity.py:50`, `:52` (`NOT_WIRED`) | OD-AF-82 point 3, RESIDUAL |
| 8 `NOT_COMPOSED` entries: EX-D1-03, D1-05, D1-06, D2-03, D3-02, D5-02, D7-02, D8-02 | OD-AF-82 point 3, or the earlier decision it excludes |
| EX-L-04, EX-L-14 | OD-AF-82 point 5 |
| `parity.py:51` (`PARTIAL`) | OD-AF-64 point 4, OD-AF-67 |
| Row U parity; CE-02 | OD-AF-29 R21g ("HRN-08 closes as D") |
| Row W limit | Row is classified outside frozen scope |
| Global backup/restore | Tracked debt owned by STATE-X, not a PARTIAL/GAP/TARGET label |

D1-05, D3-02, D5-02 and D7-02 do **not** need the Operator. Each is `NOT_COMPOSED`, so it is either one of point 3's entries or covered by the earlier decision. The DECIDED DS-EXC row also covers them by reference to plan section E. "10 plus 1" matches the draft manifest's 11, which I infer was the source of the count.

**To the Operator (two items)**
1. **EX-L-10.** It is not `NOT_COMPOSED` in the final manifest, so point 3 does not reach it, and I found no decision naming it. Its open parts are the missing overlap guard and the one-shot behaviour (G-27). OD-AF-38 ruling 6 covers D7-R006..R008, not this entry. My recommendation is RESIDUAL with that limitation; no new pin.
2. **The row G path.** Either accept it as a residual at T4, or repair it, which is a product change and needs a new pin. I recommend a probe at T4 first (someone allowed to run tests; no new pin). If it refutes the reading, this item drops.

With both settled without a product change, HRN-08 is RESIDUAL. The limitation text must list every item in the table and both answers.

## Outside these two rows: needs triage by the SEC/TEN auditor
`rag.retrieve` takes the tenant from its tool arguments (`tools/providers/rag/service.py:66-74`, `contracts.py:20`). If no manager is bound to that tenant, one is built for it (`scope.py:65-97`). The check at `nexus/tools/invoker.py:692-698` compares the invocation context, not the argument, and I found no other binding to the run's tenant. Plan-driven calls use the host's configured tenant.

If a model or caller can set that argument, it could read another tenant's data. I have not reproduced this or established that the argument is reachable.

## Not verified
- Either static finding by execution, or whether a shipped host reaches them.
- The ladder and pin status text in section 7, and the run counts line by line against my file (I checked the six row O digests, which match).
- Each composition entry's state in code.
- The STATE-X R5 record, the certification section 16 counts and the CI artifact.

DONE: HRN-02 is NOT DETERMINABLE (P) until section 7.6 is appended and the verdict file is published; HRN-08 is NOT DETERMINABLE (O) pending EX-L-10 and the row G sandbox path.
