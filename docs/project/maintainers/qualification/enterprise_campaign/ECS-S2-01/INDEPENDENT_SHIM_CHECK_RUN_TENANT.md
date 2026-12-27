# ECS-S2-01: independent check of the `rag/run_tenant.py` shim hit

- Decision it serves: OPD-139 (`OPERATOR_DECISIONS_2026-12-26.md`).
- Reader: a separate read-only AI reviewer session that wrote none of the code or the re-pin. Static reading of `ec-integration`; no scanner run, no tests. Advisory, not a certification. Recorded by the orchestrator from the reviewer's report.
- **Verdict: CONFIRMED** as a heuristic hit on native tenant-enforcement code; no part of the file is a compatibility shim.

## Limit on the label

`TRANSLATION_ONLY` is only what the scanner prints for this file. It comes from the keyword fallback (`_compat_x_classifiers.py:77-78`); the file does not meet the working definition (every callable named `from_*`, `to_*`, `decode_*`, `normalize_*`, `translate*` or `convert*`, `_compat_x_ast_signals.py:688-705`). The file refuses calls and namespaces job keys, so it must not be described as "only translating".

## Findings

1. **Trigger.** Only line 11, the import of `effective_wiring_for_request` from `invocation_wiring_adapter`. No other shim signal applies.
2. **Old surface.** None: no re-export, alias, deprecated parameter, old path or old-signature wrapper. Production importers are ten sibling RAG modules using the current names; none in `agents/` or `applications/`.
3. **Authority.** No own state; it compares the run tenant with the store's bound scope. The scanner did not clear the file of `PARALLEL_AUTHORITY` (that check is skipped for keyword-only hits), so this is the reader's judgement, not a scanner result.
4. **Fail-open check (not part of the classification).** Missing tenant, mismatched tenant and unbound store are refused before the service runs.

| Id | Severity | Finding | Status |
|---|---|---|---|
| RT-1 | LOW | `run_tenant.py:35-36`: the helper returns a key without a namespace when the tenant is blank. The catalog handlers always inject the run tenant; the only direct service callers found are unit tests without an explicit key. | OPEN, code of PR 2357 (ARCH-FREEZE) |
| RT-2 | LOW | `run_tenant.py:60-66`: only the vector store's tenant is checked, so a context pairing it with another tenant's graph store would pass. Whether wiring can produce that pairing was not checked. | OPEN, code of PR 2357 (ARCH-FREEZE) |

Not checked: Git history, dynamic imports, callers outside the four trees, delta counts, fingerprints and the other list members.
