# InterGRAX delivery tickets (traceability records)

Ticket path: `governance/tickets/T-IGX-<NN>-<L>.md` where `<NN>` is zero-padded batch number and `<L>` is scope letter (A, B, …).

## DCP closure program (batch 004+)

Remaining Delivery DevOS closure work is tracked in **[`governance/DCP-CLOSURE-BACKLOG.md`](../DCP-CLOSURE-BACKLOG.md)** (waves W1–W8). Use ticket batches **`T-IGX-004-A`** through **`T-IGX-008-A`** (and `-B` splits only when file trees do not conflict). Batch **001–003** cover phase 0–7 delivery and proportionate doc follow-ups.

## Required sections (mandate traceability record)

An Operator mandate (`governance/mandates/M-NNN.yaml`, see its README) authorizes the work; the ticket is only the
minimal traceability record (`/igx-autonomy`, Publication by guard class). A record for a new package includes:

1. `Mandate: governance/mandates/M-NNN.yaml` — exactly one line; never together with `Approved:`.
2. `Implementer session: <session id>`; after a handover also one `Previous implementer sessions: <id>, <id>` line
   (base history + the replaced implementer; T-IGX-178-A).
3. **Lifecycle state** — e.g. `in_progress` (see the table below).
4. **Write set** — backticked paths, all inside the mandate `allowed_paths`.
5. **Review** — `Review: PASS @ <sha>` and `Reviewer session:` from a session other than any implementer, written
   with `igx_gov review-record` (T-IGX-178-A).

Optional: a short **Scope** line, **Test contract**, **Out of scope**, **Lease holder** (advisory, `ticket_lock.py`)
and **Checkpoint** (paste of `igx_gov ticket` stdout), and `History: preserve` (merge commit instead of squash). A
new ticket without `Mandate:` is not an authorization: it is Operator-merged. A legacy ticket already on
`origin/development` may migrate to a mandate: add `Mandate:` and drop `Approved:`/`Delegation:`/`Delegate
session:` when the mandate is valid there and covers the `## Write set` (T-IGX-178-A).

## Legacy approval fields (tickets authorized before the mandate model only)

Tickets already on `origin/development` before T-IGX-177-A may carry the historical fields below; validators keep
honoring them for those tickets only, and no new ticket uses them.

1. **Scope**.
2. **Plan digest** — `Plan digest: <sha256>` from `scripts/governance/plan_digest.py`.
3. **Approved** — the historical two-line form: `Approved: <approver> @ <ISO8601>`, or the delegate form followed on
   the next line by `Delegation: <path>@<40-hex sha>` (IIAC Amendment 01; checked by `verify_iiac_delegation_refs.py`
   and `ticket_approval.py`).

## Commit trailer

Each commit that touches product paths (`intergrax/`, `agents/`, `applications/`, `scripts/`) MUST include a trailer line:

```text
Ref: governance/tickets/T-IGX-012-A.md
```

Enforced by `verify_commit_ticket_refs.py` on pre-push (and `igx_gov ticket`).

## Lifecycle (summary)

| State | Meaning |
|-------|---------|
| `draft` | Record started; work not yet begun. |
| `plan_pending` | Legacy tickets only: awaiting their historical approval. |
| `plan_approved` | Legacy tickets only: historical approval present. |
| `in_progress` | Active worktree / agent batch. |
| `quality_gate` | Implementer ran `igx_gov ticket`; ready for PR/review. |
| `ready_for_audit` | Independent auditor session may start (G6), only when a G6 audit is required. |
| `closed` | Merged or abandoned with operator note. |

Implementer MUST NOT set `ready_for_audit` to PASS or claim G6 certification — see `INDEPENDENT-REVIEW-HANDOFF.md`.

## Related docs

- [`governance/DCP-CLOSURE-BACKLOG.md`](../DCP-CLOSURE-BACKLOG.md)
- [`docs/project/technical/devos/DEVELOPER-QUALITY-PROCESS.md`](../../docs/project/technical/devos/DEVELOPER-QUALITY-PROCESS.md)
- [`governance/agent-control-plane/`](../../governance/agent-control-plane/)
