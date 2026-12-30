# SFS-W0-03: GEN set custody record (blank form)

**Not used.** [OD-SFX-23](operator_decisions/OD-SFX-23.md) of 2026-12-27 settled PF-4 with a new set and simpler custody. The form stays blank as a record.

To be filled in and performed **by the human custodian only**. An agent must not fill in this form, move the files, or open them. Nothing here is a result: every field is `NOT_RUN`.

Seal: [`SFX_GEN_SET_SEAL.md`](SFX_GEN_SET_SEAL.md) (`SFX-GEN-SEAL-01`).

## What counts as restricted access

A folder permission (ACL) under the same Windows account does **not** keep agents out: agent sessions run as that account and can read, and can change, what it can. Suitable custody is either:

- removable medium that is kept disconnected from this machine, or
- storage that belongs to a separate account that is not signed in on this machine (not a synchronized folder of an account used here).

A matching digest proves integrity only. It is not evidence of restricted access.

## Steps

1. Move `GEN_SET.json` and `GEN_SET.md` to the new location. Do not open or paste their content anywhere.
2. Remove all old copies, JSON and MD, including backups, synchronized copies and the recycle bin.
3. Recompute the digest at the new location. This prints only the hash (replace the path):

   ```powershell
   (Get-FileHash -Algorithm SHA256 -LiteralPath 'E:\custody\GEN_SET.json').Hash
   ```

4. Compare it (case does not matter) with `8b6ff8ebbc1a1eb839ffe80b502a6ad7896d38214836077803934ac37d3e6e0d`. On a mismatch, stop and record it.
5. Disconnect the medium or sign out of the other account, then fill in the table.

## Record

| Field | Value |
|---|---|
| Custodian | `NOT_RUN` |
| Date | `NOT_RUN` |
| New location class (the exact path is not required if publishing it weakens custody; then say who holds it) | `NOT_RUN` |
| Who can access it | `NOT_RUN` |
| Confirmed: agent sessions under the Operator's Windows account cannot read it, and how this is known | `NOT_RUN` |
| Confirmed: all old copies removed (JSON and MD) | `NOT_RUN` |
| Recomputed SHA-256 | `NOT_RUN` |
| Equal to the seal digest | `NOT_RUN` |
| Known exposures, or "none" | `NOT_RUN` |

If an exposure is recorded, the Operator decides whether an independent author writes and seals a new set. After the record is complete, an entitled owner appends the custody note to the seal record.
