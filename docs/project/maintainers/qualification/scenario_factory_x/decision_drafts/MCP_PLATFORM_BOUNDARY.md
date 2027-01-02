<!--
© Artur Czarnecki. All rights reserved.
Intergrax framework – proprietary and confidential.
Use, modification, or distribution without written permission is prohibited.
-->

# Deviation - two answers the platform MCP boundary gives instead of Scenario Factory

**DECIDED on 2026-12-31: option A**, recorded in [OD-SFX-27](../operator_decisions/OD-SFX-27.md). This file is the basis of that decision; it is not itself a signature or evidence. Code and test paths named below exist on the SFX integration branch (`sfx-integration`) until the product is published.

**Question:** may the composed MCP door answer these two cases in the platform form, while the API and the CLI answer in the `sfx.error` form?

## The two cases

| Case | ADR-SFX-004 expects | The composed MCP server answers | Where |
| --- | --- | --- | --- |
| A call without a valid caller | `sfx.error` with `sfx.policy.principal_required` | `MCP_PRINCIPAL_REQUIRED` | `intergrax/applications/_shared/mcp_server_engine.py`, the gate around every custom tool |
| A result above 1 MiB | The same result as on the API; Scenario Factory accepts artifacts up to 5 MiB | `MCP_RESULT_BOUND_EXCEEDED` | `intergrax/applications/_shared/mcp_wire_errors.py`, the result bound |

The first answer comes before the Scenario Factory tool runs, the second after it. Scenario Factory cannot change them without changing the platform, and it owns no platform mechanism (specification, section 1.8b).

## Safety

Both cases fail closed. The unauthenticated call reaches no operation. The large result is withheld whole, not cut. The effect is a different error form, and an artifact between 1 and 5 MiB cannot be read over MCP; the API still gives it. The CLI reads local files only, so it gives such a result for a local file and not for a stored artifact.

The size is checked after the tool has run. A writing operation whose answer is too large is therefore stored, although the caller gets an error. Read the record over the API before you repeat the call.

## Options

| # | Option | Cost | Effect |
| --- | --- | --- | --- |
| A (recommended) | Accept the platform answer for these two cases as a recorded deviation of PC-2 and PC-4 on the MCP door, and name both in the MCP manual | One sentence in the ADR, one paragraph in the manual, the two tests then state the platform answer | No platform change |
| B | The platform owner lets an application map the two answers to its own error form and set its own result bound | A platform change after ARCH-FREEZE, with its own review | The three doors answer alike |

`tests/parity/test_pc2_composed_mcp.py` requires the platform answer in both cases, so a platform change is noticed.

## Added after the decision (2026-12-31)

An independent audit measured the composed server again. These facts were not part of the question above, and the decision does not cover them.

- **An unknown argument of a tool** was answered by the MCP library in its own words, with the value the caller sent. It is not a platform answer and needed no deviation: Scenario Factory now answers it in the `sfx.error` form (`mcp/unknown_members.py`). A second audit found the same library answer for an argument of a wrong type (`mode`, `level`, `workspace`, `content`), for a missing `content` and for an unknown argument of an artifact tool; Scenario Factory answers these in the `sfx.error` form too. `tests/parity/test_pc2_composed_mcp.py` sends the invalid inputs of PC-2 that an MCP client can send through the composed server and compares them with the API, a command above the size bound included. `NaN` and `Infinity`, which a client writes as `null`, and numbers beyond a double are sent as raw protocol text in `tests/host/test_mcp_raw_calls.py`.
- **Two failure answers of the platform** remain in the platform form: `MCP_INTERNAL_ERROR` (an unexpected exception; the class name only) and `MCP_CONCURRENT_CALL_LIMIT_EXCEEDED` (too many calls at the same time). They report a failure or an overload of the server, not a refusal of Scenario Factory, so no PC-2 rule has an answer to compare them with. They are named here and are not claimed as accepted.
- **The size of a command** is measured on different bytes. The API counts the body as it was sent. An MCP client sends members, not a body, so the MCP door counts them written as compact JSON. A command close to 5 MiB with much white space or many escapes is therefore refused by the API and taken over MCP. The bound and the refusal are the same; the smaller form is never above the bound.
