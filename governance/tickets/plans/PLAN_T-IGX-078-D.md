# PLAN T-IGX-078-D — Runtime event tenant propagation (FRZ-TEN-02, FRZ-TEN-07, A4-006)

**Status:** DRAFT — IMPLEMENTATION AUTHORITY REQUIRED. No `Approved:` line.

**Owner ticket:** T-IGX-078-D (lane K1-C, WL-K1-C-08). **Rows:** FRZ-TEN-02, FRZ-TEN-07, A4-006. **Landing-order predecessor (amendment A1):** T-IGX-051-A (train ordering; see Dependencies). **Evidence inputs (not owners):** T-IGX-056-A, T-IGX-065-A.

## Purpose

Replace regex-window detection in the runtime-event tenant propagation gate with per–`RuntimeEvent` constructor AST analysis. Ensure each emitter call site binds `tenant_id` on that call; preserve authoritative tenant sources and event-id persistence semantics.

## Functional contract

In `scripts/maintenance/check_runtime_event_tenant_propagation.py`:

- Analyse each `RuntimeEvent(...)` call individually (Python `ast`, not a character window).
- Required `tenant_id` must appear as a keyword on **that** `Call` node; a keyword on a later constructor must not satisfy an earlier call.
- Comment, string literal, literal `None`, and blank tenant literal are not valid bindings.
- Missing file or invalid Python syntax → gate failure (non-zero / reported violation).

Canonical emitter scope (unchanged):

- `intergrax/runtime/nexus/uaep/uaep_executor.py`
- `intergrax/runtime/middleware/trace_middleware.py`

Authoritative tenant sources (unchanged):

- `_tenant_id_from_ctx(exec_ctx)`
- `_tenant_id_from_hook(ctx)`

No default tenant. Do not change the persisted event identity model.

## Write set (exact)

| Path | Intent |
|---|---|
| `scripts/maintenance/check_runtime_event_tenant_propagation.py` | AST per-call gate |
| `intergrax/runtime/nexus/uaep/uaep_executor.py` | Emitter binding if required by gate |
| `intergrax/runtime/middleware/trace_middleware.py` | Emitter binding if required by gate |
| `tests/unit/scripts/test_t01_runtime_event_tenant_propagation_emitters.py` | **New** — NT-T01-A4-006 |
| `tests/unit/scripts/test_check_runtime_event_tenant_propagation.py` | Adjacent gate regression |
| `tests/unit/runtime/events/test_event_id_persistence_semantics.py` | Adjacent persistence regression |
| `tests/unit/runtime/kernel/test_step_kernel.py` | Adjacent kernel regression |

## NT-T01-A4-006 — `test_nt_t01_a4_006_seeded_emitter_without_tenant_is_reported`

Negative fixture contract:

- First `RuntimeEvent` without `tenant_id`; second with `tenant_id` within 600 characters (regex window would miss the first).
- Old checker incorrectly accepts; corrected checker reports the first call.

Additional controls: valid constructor; missing tenant; `None`; blank literal; misleading comment/string; missing file; invalid syntax.

## Out of write set (unauthorized extension)

- NT-04b, NT-07, NT-15e routing changes unless explicitly amended in a future plan.
- FRZ matrix promotion; held-out tenant rows owned by T-IGX-051-A.

## Verification (post-approval)

- `uv run pytest tests/unit/scripts/test_t01_runtime_event_tenant_propagation_emitters.py tests/unit/scripts/test_check_runtime_event_tenant_propagation.py tests/unit/runtime/events/test_event_id_persistence_semantics.py tests/unit/runtime/kernel/test_step_kernel.py -q`

## Dependencies

- T-IGX-051-A is a landing-order predecessor (amendment A1): implementation and red-first evidence of this write set (disjoint from the T-IGX-051-A write set) may proceed before it; T-IGX-078-D is not recorded landed before T-IGX-051-A.
- Plan approval before any product or test implementation.
