# T-IGX-410-A: AHI-ADAS-50 core - design events, hook protocol and hook dispatcher

Mandate: governance/mandates/M-004.yaml
Implementer session: local_384a24ca-c763-4b31-b8e7-8865f792e4c9

## Scope

AHI-ADAS-50 items 1-3 only: `AgentDesignEvent`, `AgentDesignHook` protocol and the hook
dispatcher (architecture satellite sections 16 and 17).

Operator chat order of 2026-12-08: run only this core package, not the rest of the M-004
campaign, and merge it into `development`. It is treated as an explicit exception to the
2026-12-07 freeze split that holds new AHE features until ARCH-FREEZE CLOSED.

Status of the work: implemented pending qualification, no acceptance claimed.

Out of scope: wiring into `search_controller.py`, event emitter adapter, lifecycle emission,
custom evaluator, ranker and operator override hooks.

## Lifecycle state

quality_gate

## Write set

- `intergrax/runtime/adaptive/agent_design_search/events.py`
- `intergrax/runtime/adaptive/agent_design_search/hooks.py`
- `intergrax/runtime/adaptive/agent_design_search/__init__.py`
- `tests/unit/runtime/adaptive/agent_design_search/test_events.py`
- `tests/unit/runtime/adaptive/agent_design_search/test_hooks.py`
- `governance/tickets/T-IGX-410-A.md`

## Design

- `AgentDesignEvent` is a frozen model with a closed event type enum; only search events may omit
  `candidate_id`, and naive timestamps are refused.
- The dispatcher calls hooks in registration order and stops at the first rejection or fault:
  reject at candidate points, stop at search points. Failure records carry no exception text.
- Hooks receive their own copy of every object. A failed static gate or evaluation result yields
  reject whatever the hooks do. A draft returned by a hook is revalidated and must keep identity,
  scope, lineage, provenance and baseline.
- A deliberate rejection is `AgentDesignHookRejection` with a short reason code.
- `StaticGateDecision` is the existing static gate result used where section 16.1 names
  `AgentStaticGateResult`; `AgentDesignContext` is the one new type.

## Residuals (need an owner)

- Nothing calls the dispatcher or emits events yet; the caller must honour the verdict.
- The protocol is typed for `AgentCandidateDraft`, as in section 16.1; W2 drafts are not typed.
- Hooks are trusted in-process code: copies protect the caller's objects, not the process, and a
  hanging hook is not interrupted.
- Human review requests and custom evaluation and ranking from section 16.2 have no channel yet.

## Review

Review: PASS @ fd807eec60349e2e8f9d3133385792ffa81be4cb
Reviewer session: cli_427678a3-ee22-452d-b847-5783f4ed7342
Reviewed PR: #1180 merged as 0ebeaac1b414533f7df8b218d6846b130af0c147
