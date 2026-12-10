---
description: Campaign orchestrator handoff - only on real context exhaustion, minimum progress first, successor always a top-level session
loading: explicit
---

# Orchestrator handoff (T-IGX-147-A)

A campaign orchestrator keeps its delivery specification until its context is really exhausted. Auto-compaction plus the checkpoint
(`.tmp/checkpoints/<session_id>.md`, read back through `igx_compact_pointer.py`) is the normal way to continue. A
handoff to a successor orchestrator is the exception.

## Facts behind the numbers (measured 2026-12-05)

- A fresh session starts at 71-86k context (system prompt, tools, rules); auto-compaction fires at about 161-168k
  with `CLAUDE_CODE_AUTO_COMPACT_WINDOW=200000`.
- A threshold of 100k or 140k is crossed within 1-10 calls of a fresh orchestrator, so it triggers a handoff loop:
  successors ran 7-39 calls and opened no PR before handing off again.

## When a handoff is allowed (all four)

1. **Real exhaustion:** current context >= 150k **and** at least two auto-compactions in this session **and** the
   context after the last compaction was >= 120k (compaction no longer frees enough room).
2. **Minimum progress:** since this session started, at least 3 specification results: merged or opened PRs, or completed
   plan steps that are recorded in the state file.
3. **Not first:** at least 150 assistant calls in this session (all transcripts of it together). A handoff is never
   the first or the only action of a session; a session started from a handoff document works first.
4. **No context-size rule from a handoff document** overrides 1-3. Figures such as "context target 100k" or "hand
   off above 140k" are void.

Below these limits, on a context reminder: finish the current step, write the checkpoint, keep tool output short and
let auto-compaction run. Do not ask the Operator to run `/compact` for a context below 150k.

## Handoff package (minimal)

One file `.tmp/session/handoff/<slug>-<YYYYMMDD-HHMM>.md`, at most 60 lines, with these lines:

```text
Specification: <repo path of the delivery specification (core, Delivery specifications)>
Plan: <repo path of the derived plan / state file>
Predecessor: <session id>
Context-at-handoff: <N>k
Compactions: <N>
Post-compaction-context: <N>k
Session-calls: <N>
Progress:
- <PR #NNN or completed step id>   (at least 3 lines)
Delta:
- <what changed since the state file was last written; open items; next step>
```

The successor executes the named specification unchanged and reads the plan and the delta only; it never selects another document. It does not re-read the whole specification, the accounting
document or earlier handoff files.

## The successor is a top-level session

A successor orchestrator is never a linked sub-session, child or fork of the predecessor.

- Mandatory marker: the successor's title starts with `Orchestrator successor:` and its prompt names the handoff
  file. A session started without both is not a successor and must not take over the specification. Worker, signer and
  auditor sessions never carry the marker.

- Forbidden: `hand_off_to_session`, `start_session` with `context: "fork"`, and leaving a successor started with
  `start_session` linked.
- `start_session` always creates a linked session. The only tool that removes the link is
  `detach_session` (app action "Detach to top level"). Route A, when the session is attended:
  1. `start_session` (`initiation: "user_asked"` only on a turn the Operator started, `context: "fresh"`), with the
     marker title and a prompt that names the handoff file and nothing else of the specification;
  2. in the next call, `detach_session` with the new session id;
  3. `get_session` on that id must show `detached: true`. Otherwise stop with `ESCALATION: forbidden action needed`.
  The successor's first action is `get_session("self")`; if it shows a `parentSessionId` that is not detached, it
  calls `detach_session("self")` before any specification work.
- Route B (default when route A is unavailable: unattended session, a turn not started by the Operator, a failed
  detach): write the handoff file, stop all new work and end with
  `ESCALATION: missing access - open a new top-level orchestrator session with: <handoff file path>`.
  The Operator opens that session from the sidebar.

## Enforcement

`scripts/hooks/igx_orch_handoff_guard.py` (PreToolUse on `start_session` and `hand_off_to_session`) treats a call as
a successor start only when it carries the marker title or a `.tmp/session/handoff/*.md` path; other briefs, even
ones that mention an orchestrator, are not inspected. It denies a successor start that is a fork or a
`hand_off_to_session`, lacks the marker title or the handoff file, names a file that misses the fields above or the
limits 1-3, or is made while the measured context is below 150k. A `start_session` with only `proposal_id` is not
re-checked: the call that created the proposal was. An allowed start gets a reminder to detach. The counted limits
are self-reported in the handoff file; only the current context is measured. `IGX_HOOKS=off` switches it off.
