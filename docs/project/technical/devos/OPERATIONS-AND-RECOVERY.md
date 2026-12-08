# Operations and recovery (DCP)

Layer A operations. Context: [AGENT-OPERATING-LAYER.md](./AGENT-OPERATING-LAYER.md) and [ARCHITECTURE.md](./ARCHITECTURE.md).

## Stale advisory ticket lock

Locks live in `.tmp/session/ticket-locks/*.json` (advisory only).

```powershell
uv run python scripts/governance/ticket_lock.py status T-IGX-001-A
uv run python scripts/governance/ticket_lock.py release T-IGX-001-A
```

If holder session crashed, operator may `release` or delete lock file under `.tmp/`.

## Failed push gate

1. Read stderr from pre-push (ticket Ref vs regression).
2. Fix issues locally; rerun `uv run python -m scripts.governance.igx_gov ticket`.
3. Emergency only: set bypass env vars documented in DEVELOPER-QUALITY-PROCESS.md with operator approval.

## Doctor failures

```powershell
uv run python -m scripts.governance.igx_gov bootstrap
uv run python -m scripts.governance.igx_gov doctor
```

Fix missing skills/YAML reported by verify scripts before continuing delivery.

## `igx_gov merge` refused

`igx_gov merge` (and `pr-ready`) prints the failing check ids (C1-C8) and exits with:

| Exit | Meaning | What to do |
|------|---------|------------|
| 0 | All checks pass; merged and verified | Nothing |
| 2 | A condition failed (for example C3 required check pending or red, C4 no review PASS at the head, C5 wrong session, C2 head moved; `[BLOCK_PUBLICATION]` when only the merging session is wrong) | Fix the cause and run again; for `[BLOCK_PUBLICATION]` run `igx_gov publish-run --pr <n> --sha <head>`, never ask the Operator to merge. Use `--dry-run` first. Never use `gh pr merge`, `--admin` or `--auto` |
| 3 | Operator merge required, or `STOP_EXECUTION` | See below |
| 125 | Tool failure (`gh` or `git` error) | Read the stderr line, fix the tool problem, then run again |

Exit 3 causes:

- `OPERATOR MERGE READY: PR #<n> @ <sha>` (stderr `[OPERATOR_MERGE_READY]`; every other exit 3 ends with
  `[HUMAN_MERGE_REQUIRED]`) - only operator-tier paths prevent the agent merge. Record one
  `WAITING: operator merge PR #<n> @ <sha>` and continue independent work.
- `[HUMAN_MERGE_REQUIRED] ... modified merge controls` - the working copy of a merge-control file differs from
  `origin/development`. Fetch and rebase onto `origin/development`; do not edit guard files in a package PR.
- New ticket without a mandate, invalid or expired mandate, or `guarded_merge` not permitted - the Operator decides.
- Elevated paths on a ticket without `Mandate:`, or a failed non-weakening check - Operator merge.
- Invalid merge policy, or a merge policy whose `base_branch` is not `development` - Operator (exit 3).
- A PR whose base branch is not `development` is not an exit 3 case: it fails C6 with exit 2.
- Post-merge verification mismatch (`[STOP_EXECUTION]`) - stop; escalate as `forbidden-action`.

`igx_gov review-record` and `review-run` refuse in the same way when the self-check differs (exit 3) or when the reviewer
is an implementer session; a `local_` session is also refused when its desktop session record does not match the bash guard
payload. Pass `--session local_<uuid>` literally in the command.

## Inventory

```powershell
uv run python -m scripts.governance.igx_gov inventory
```
