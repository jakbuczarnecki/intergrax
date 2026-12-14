# DS-3 audit rerun (ECS-S5-42-DS3-R): results

Companion to [`RESULTS.md`](RESULTS.md) (pin `2765679a5e4e388e7de27a083a99325bbfc08d89`, unchanged) and [`CRITERIA.md`](CRITERIA.md) (unchanged). Same independence statement and limits as RESULTS.md: separate AI agent session, not the producer. This record changes no status, register row, product code or test and grants no qualification PASS.

| Field | Value |
| --- | --- |
| Rerun SHA | `c0c9d75143d93384a1e0c70fa32ef739e0b43a39` (`origin/development` tip, merge of PR 2018) |
| Earlier pin | `2765679a5e4e388e7de27a083a99325bbfc08d89` |
| Date | 2026-12-14 |
| **Verdict** | **CONDITIONAL, unchanged**: C-1, C-2, F8 and C0 still hold at the rerun SHA; the C-4 disclosure addendum is still open (written by someone else, not by me); F-03 and F-04 are still not established |

## Commands and results (one pytest at a time, one run each)

| Set | Command | Exit | Count | Earlier (pin) |
| --- | --- | --- | --- | --- |
| C-1 | `uv run pytest tests/unit/runtime/tools/test_tools_side_effect_safety.py -q -rA` | 0 | 38 passed | 38 passed |
| C-2 | `uv run --extra mcp pytest tests/unit/applications/test_mcp_catalog_f3_streamable_http_physical_l3.py -q -rA` (whole module, in order) | 0 | 5 passed | 5 passed |
| F8 | `uv run --extra mcp pytest <the 12 files of CRITERIA G6> -q` | 0 | 67 passed | 67 passed |
| C0 | `uv run pytest tests/unit/runtime/nexus/tools/test_tool_life_x_c0_no_boundary_submit_failure_terminal.py -q -rA` | 0 | 6 passed | 6 passed |

Comparison by test id: my earlier logs were written without per-test ids (`-q` only), so an id-by-id comparison with them is not possible. What I can state: identical counts per set, zero failed, zero skipped, zero xfail in every set, and `git diff 2765679a5..c0c9d7514` touches only one test file of these four sets (`test_tools_side_effect_safety.py`), so no test was added or removed in the other three (their ids are unchanged by the diff). In C-1 the test count is the same (38), and the diff adds no `def test_`.

## `invoker.py` drift since the pin (read in full, `git diff 2765679a5 c0c9d7514`)

| Commit | Change | C-1 | C-2 | F8 | C0 |
| --- | --- | --- | --- | --- | --- |
| `45171b134` P39 (#2009) | new `_record_broken_wait_terminal`; replaces `_record_physical_failure_terminal` in the two `except BaseException` branches around the caller's wait (with and without dependency boundary). If the worker future is unsettled it is cancelled (queued: `mark_unknown`, boundary completed) or, if running, recorded UNKNOWN and detached; if settled, the tool's own outcome is classified; the boundary is completed inside the helper | Could: only for a non-timeout exception during the wait; the timeout branch (`except` above it, `mark_unknown` and re-raise) is unchanged. Test file ran green | No (MCP catalog host transport; the invoker path is not the subject) | Could: the terminal-lifecycle invoker test and the redrive/E2E files exercise wait outcomes. Ran green | Not in the changed path: C0 is `pool.submit` failure before the wait. Ran green |
| `c0c9d7514` OPP (#2018) | `_require_canonical_meaningful_side_effect_authorization` gets `declarative_enforcer`; with no authorization port a side-effecting tool is now refused (`NO_APPLICABLE_RULE`) unless the enforcer has an applicable rule; new imports | Yes: this is why the fixtures needed edits (judged below) | No | Could, for side-effect tools with no authorization port; ran green | Could (same gate before submit); ran green |

Not covered by any set I ran: P39 has its own tests (not part of the four named sets, not run by me); the new behaviour of an unsettled future under a broken wait is therefore verified here only by the absence of regressions, not by direct probes. I did not mutate-test either change.

## Judgement on the test edits (PR 2018, `test_tools_side_effect_safety.py`)

The diff has 36 added and 4 removed lines, in four places: `_enforce_allow_bundle`, and the allow environments in `test_deny_then_allow_executes_once_without_cached_denial`, `test_cross_operation_same_key_conflicts_on_invoke`, `test_replay_after_success_does_not_execute_again`. In each, `inline_rules=[]` becomes one explicit rule (`test.allow.all`, tool, resource `*`, action `allow`). No assertion line, count, status check, skip or xfail changed. I judge:

- The edit is a precondition adaptation to the new OPD-16a gate: with an empty rule list the enforcer now has no applicable rule and the invoker refuses before any effect, so the fixture would no longer reach the behaviour under test. An explicit allow-all rule restores the same effective state (allowed) that the empty list had before.
- It does not weaken a C-1 safety assertion: the replay, uncertain-key, once-only-execution and conflict assertions are untouched and passed (38/38), and the deny path in `test_deny_then_allow...` still starts from a deny environment.
- Observations, not defects: the rule uses `handler_id: "deny_tool"` with `action: "allow"`, which reads oddly; allow-all in fixtures means these tests no longer cover "side-effect tool with no rule" (that is the new refusal, which is covered, if at all, outside my sets: not checked). The ABANDONED expectations from RESULTS.md G2 are unchanged.

## Limits

One run per set; no repetition (C-2 was order dependent historically); no mutation tests; P39's and PR 2018's own new tests not run; other invoker dependents (waves A-E, L3/TL11, tenant, LKW files) not run; no Operator-mode run; Docker PostgreSQL L3, durable SQLite C0 variant and Redis not run; F-03, F-04, F-12 and the status label are out of reach of this check.

## Verdict

At `c0c9d75143d93384a1e0c70fa32ef739e0b43a39` the DS-3 findings of RESULTS.md hold: C-1, C-2, F8 (67/67) and C0 are green after both invoker changes, and the test edits do not weaken an assertion. No negative result. The overall verdict stays CONDITIONAL because C-4 (disclosure addendum in the closure reconciliation record, and recording `test_tools_side_effect_safety.py` in the standing L2 inventory) is open and is to be produced by someone else; F-03 and F-04 are unchanged. The proposed per-item states of RESULTS.md stand; DS-3 may cite this record as the rerun after P39 and PR 2018.
