# AFS-W2-06 - historical delegation residue

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md`, block AFS-W2-06.

**Authority.** Operator decision package of 2026-12-11, item D2, accepted with conditions (English rendering of the relayed Polish text; the orchestrator relayed it, the author of this record did not see the Operator chat): the 28 documented historical non-conformities may be settled by name as historical residue. They are not accepted as valid delegation evidence. Historical tickets are not modified and the validator is not weakened. The real verification result is kept, no new non-conformity is allowed, and validation of active artefacts stays fully strict.

**What this record is not.** It is not delegation evidence, not an allowlist read by any code, not a certification and not a closure of AFS-W2-06. The verifier keeps reporting every row below. Adding, replacing or removing a row changes the acceptance criterion and needs an Operator decision.

## Verification result

Run at `841ede2b13ee0ddfc2c421c2fdbfd642bd5f9430`:

```
uv run python -m scripts.governance.verify_iiac_delegation_refs governance/tickets/T-IGX-*.md
```

Exit 1: `FAIL (28 error(s), 240 warning(s))`.

## The 28 findings

One finding per ticket. Tickets are `governance/tickets/T-IGX-<id>.md`.

| No | Ticket | Finding code | Defect |
|---|---|---|---|
| 1 | `T-IGX-022-A` | `DELEGATION_MISSING` | Delegate line has no Delegation reference |
| 2 | `T-IGX-022-B` | `DELEGATION_MISSING` | Delegate line has no Delegation reference |
| 3 | `T-IGX-023-A` | `DELEGATION_NOT_ADJACENT` | Delegation line not directly after the Approved line |
| 4 | `T-IGX-023-B` | `DELEGATION_NOT_ADJACENT` | Delegation line not directly after the Approved line |
| 5 | `T-IGX-024-A` | `DELEGATION_NOT_ADJACENT` | Delegation line not directly after the Approved line |
| 6 | `T-IGX-030-A` | `DELEGATION_UNPINNED` | `.tmp/` path without a commit pin |
| 7 | `T-IGX-034-B` | `DELEGATION_UNRESOLVED` | Path does not exist at the cited commit |
| 8 | `T-IGX-035-E` | `DELEGATION_NOT_A_PATH` | Free text instead of a path |
| 9 | `T-IGX-035-F` | `DELEGATION_NOT_ADJACENT` | Delegation line not directly after the Approved line |
| 10 | `T-IGX-036-Y` | `DELEGATION_SCOPE_MISMATCH` | Cited record does not name the ticket |
| 11 | `T-IGX-036-Z` | `DELEGATION_SCOPE_MISMATCH` | Cited record does not name the ticket |
| 12 | `T-IGX-041-M` | `DELEGATION_SCOPE_MISMATCH` | Cited record does not name the ticket |
| 13 | `T-IGX-041-N` | `DELEGATION_SCOPE_MISMATCH` | Cited record does not name the ticket |
| 14 | `T-IGX-041-O` | `DELEGATION_SCOPE_MISMATCH` | Cited record does not name the ticket |
| 15 | `T-IGX-050-A2` | `DELEGATION_SCOPE_MISMATCH` | Cited record does not name the ticket |
| 16 | `T-IGX-071-A` | `DELEGATION_NOT_ANCESTOR` | Cited commit is not an ancestor of HEAD |
| 17 | `T-IGX-072-A` | `DELEGATION_NOT_ANCESTOR` | Cited commit is not an ancestor of HEAD |
| 18 | `T-IGX-075-A` | `DELEGATION_NOT_A_PATH` | Free text instead of a path |
| 19 | `T-IGX-075-D` | `DELEGATION_NOT_ADJACENT` | Delegation line not directly after the Approved line |
| 20 | `T-IGX-076-A` | `DELEGATION_NOT_A_PATH` | Free text instead of a path |
| 21 | `T-IGX-080-A` | `DELEGATION_NOT_ADJACENT` | Delegation line not directly after the Approved line |
| 22 | `T-IGX-081-A` | `DELEGATION_NOT_ADJACENT` | Delegation line not directly after the Approved line |
| 23 | `T-IGX-082-A` | `DELEGATION_NOT_ADJACENT` | Delegation line not directly after the Approved line |
| 24 | `T-IGX-083-A` | `DELEGATION_NOT_ADJACENT` | Delegation line not directly after the Approved line |
| 25 | `T-IGX-094-A` | `DELEGATION_NOT_ADJACENT` | Delegation line not directly after the Approved line |
| 26 | `T-IGX-095-A` | `DELEGATION_NOT_ADJACENT` | Delegation line not directly after the Approved line |
| 27 | `T-IGX-097-A` | `DELEGATION_NOT_ADJACENT` | Delegation line not directly after the Approved line |
| 28 | `T-IGX-097-B` | `DELEGATION_NOT_ADJACENT` | Delegation line not directly after the Approved line |

The codes are those of the verifier at the SHA above. PR #1549 (not merged when this record was written) makes the verifier name parenthesised references precisely, which renames the code of rows 1-5 to `DELEGATION_UNTRACKED_PATH`. A more precise code for the same ticket is the same residue row; the ticket set and the count of 28 do not change.

## How to check

Run the command above at the candidate SHA and compare the `ERROR` lines with the table: the same 28 tickets, one error each, and no other ticket. Any other error fails the AFS-W2-06 criterion. The comparison is manual; no gate performs it.
