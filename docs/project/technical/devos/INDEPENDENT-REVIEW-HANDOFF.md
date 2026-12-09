# Independent review: C4 code review and G6 / IIAC

Summary. Full description: [AGENT-OPERATING-LAYER.md, section 9](./AGENT-OPERATING-LAYER.md#9-independent-review).

Two different things are called "independent review". Keep them apart.

| | C4 code review | G6 / IIAC certification |
|---|---|---|
| Purpose | Merge condition of one package | Formal qualification |
| Recorded in | Ticket `## Review`: `Review: PASS @ <sha>`, `Reviewer session:` | Audit manifest, activation record |
| Checked by | Merge guard C4 | IIAC verifiers (`verify_iiac_*`, activation gate) |
| Required | Elevated and operator-tier merges only; an ordinary change merges with `igx_gov merge` without review (R6) | Only when certification is the task goal or a binding requirement |

## C4 routes

1. **Desktop reviewer session** (`local_<uuid>`): `igx_gov review-record --pr <n> --ticket <path> --sha <head> --session local_<uuid>`. The id is written literally; the bash guard reads the command text before expansion and binds it to the desktop session record.
2. **Headless review** (`cli_<uuid>`): the orchestrator runs `igx_gov review-run --pr <n> --sha <head> --ticket <path>`. A read-only `claude -p` session (Read, Grep, Glob) reviews a detached worktree; the transcript is validated; the PASS is recorded with `Reviewer session: cli_<uuid>`.

The reviewer is never a current or previous implementer session. The `igx-reviewer` subagent is advisory only and never records a PASS. Both routes are process-attested: all sessions share one GitHub token and session ids are not identity proof. C4 never writes an IIAC manifest and never changes G6 or IIAC status.

## Separation of duties (G6 / IIAC)

| Session type | May declare G6 PASS? | May declare IIAC PASS / IN_FORCE? |
|--------------|----------------------|-----------------------------------|
| Implementer / tester | **No** | **No** |
| Cursor `bugbot` / `security-review` subagent | **No** | **No** |
| `igx-reviewer` subagent, C4 reviewer session | **No** | **No** |
| `independent-quality-auditor` in a **new** Operator-authorized chat | Findings and scoped verdict per protocol | **No** activation - certifier and Operator only |
| Certification / governance agent | **No** G6 alone | Manifest validation and publication **after** auditor PASS |

Subagents do not provide organizational independence.

Norm: the independent-agent certification protocol the task cites
and the IIAC policy activation record (the IIAC session
history is recorded there, not here).

## Implementer stop line

1. Lifecycle state `quality_gate`.
2. Checkpoint: the output of `uv run python -m scripts.governance.igx_gov ticket` and the test list from the ticket Test contract.
3. For an elevated or operator-tier package: request C4 review, then the guarded merge. An ordinary change merges with `igx_gov merge` without review. When a G6 audit is required: the Operator moves the ticket to `ready_for_audit` and starts the auditor session with `/intergrax-independent-audit`.

An auditor never closes a ticket without Operator sign-off.
