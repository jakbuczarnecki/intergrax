<!--
© Artur Czarnecki. All rights reserved.
Intergrax framework – proprietary and confidential.
Use, modification, or distribution without written permission is prohibited.
-->

# Contradiction - PC-4 and the door stored in a record

**DECIDED on 2027-01-01: option A**, recorded in [OD-SFX-28](../operator_decisions/OD-SFX-28.md). This file is the basis of that decision; it is not itself a signature or evidence. Code and test paths named below exist on the SFX integration branch (`sfx-integration`) until the product is published. The text below is the state before the decision.

**Question:** does the same operation have to give the same `canonical_digest` through every door, when the record itself states the door?

## The two accepted texts

| Text | Says |
| --- | --- |
| [ADR-SFX-004](../../../../technical/adr/entries/2026-11-12/ADR-SFX-004.md), PC-4 | The same operation MUST produce the same `canonical_digest` through any door |
| `sfx.business_problem_statement.v1` (`source_door`, required), `sfx.scenario_lifecycle_record.v1` (`door`), `sfx.sfx_session_state.v1` (`door`) | The door is a member of the record |
| [Canonicalization](../design/SFX_CANONICALIZATION.md), CF-2 | Only `canonical_digest` is left out of the digest, so the door counts |

Both cannot hold. The digest of the problem statement differs by door, and so does every record that refers to it.

## What was measured

A direct call of the parity test function on the 72 operations that had a parity world at that time, Studio against MCP. A development check without pytest; not evidence. Today 76 operations have a world; the measurement was not repeated, but the parity test still finds the same 10 differences.

| Run | Result |
| --- | --- |
| Test as written | 62 equal, 10 different |
| Door set to one value in the request context, every member compared, digests included | 69 equal: results, stored records and lifecycle transitions |
| Remaining 3 | `sfx.save_session`, `sfx.resume_session` and `sfx.scenario_clone` were not equalised: two are refused because the session state names another door, the clone still differs |

In the 69 operations the door is the only cause of a difference. The clone differs with or without this change of the context, because its command names the door itself and its problem statement keeps it in `source_door`. A scenario is opened once, so its later readers see one digest through every door.

## Options

| # | Option | Cost | Effect |
| --- | --- | --- | --- |
| A (recommended) | Read the door as an input of the operation: with the same door value the records are byte-equal, and between doors only the door members and the digests that follow from them differ. State it in PC-4 and test exactly that | One sentence in the ADR and in the canonicalization design, a change of the parity test | The record keeps saying where a scenario came from |
| B | Take the door out of every record and keep it in an audit entry outside the digest | Contract change of three schemas, a new audit entry, new digests for all records | PC-4 holds word for word |

**Until it is decided** the parity test fails for the 10 operations. It is not everywhere as strict as the ADR. It leaves out two things, and both need this decision too:

- the members `door` and `canonical_digest`, at every depth, in the results of `sfx.open_session`, `sfx.save_session`, `sfx.resume_session` and `sfx.scenario_clone`;
- the record's own `door` and `canonical_digest` in the stored session states and lifecycle records.

Everything else is compared whole, `source_door` and the digests that follow from it included. The browser rows of the same cause fail too (`test_pc4_web.py`, 11 requests), so 21 tests are red. Option A is a change of an acceptance text, so the test is not relaxed before the signature.
