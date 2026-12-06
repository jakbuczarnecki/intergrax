---
name: igx-devos-trace-record
description: Create the minimal traceability record (ticket) for a package inside an Operator mandate.
---

# Traceability record

The mandate (`governance/mandates/M-NNN.yaml` on `origin/development`) authorizes the work; the ticket only records it.
Create `governance/tickets/T-IGX-<NN>-<L>.md` (or reuse one that already covers the package) with:

- `Mandate: governance/mandates/M-NNN.yaml` (exactly one line; never an `Approved:` line);
- `Implementer session: <session id>`;
- `## Lifecycle state` (e.g. `in_progress`);
- `## Write set` (backticked paths, all inside the mandate `allowed_paths`);
- `## Review` (the independent reviewer adds `Review: PASS @ <sha>` and `Reviewer session:`).

Start work as soon as the record exists; no separate plan publication or approval step. Work outside every mandate
goes to the Operator.
