<!--
© Artur Czarnecki. All rights reserved.
Intergrax framework – proprietary and confidential.
Use, modification, or distribution without written permission is prohibited.
-->

# Deviation - two answers the platform MCP boundary gives instead of Scenario Factory

**DRAFT - NOT SIGNED.** Prepared for the Operator and the owner of the platform MCP engine. It decides nothing and is not a signature or evidence.

**Question:** may the composed MCP door answer these two cases in the platform form, while the API and the CLI answer in the `sfx.error` form?

## The two cases

| Case | ADR-SFX-004 expects | The composed MCP server answers | Where |
| --- | --- | --- | --- |
| A call without a valid caller | `sfx.error` with `sfx.policy.principal_required` | `MCP_PRINCIPAL_REQUIRED` | `intergrax/applications/_shared/mcp_server_engine.py`, the gate around every custom tool |
| A result above 1 MiB | The same result as on the API; Scenario Factory accepts artifacts up to 5 MiB | `MCP_RESULT_BOUND_EXCEEDED` | `intergrax/applications/_shared/mcp_wire_errors.py`, the result bound |

Both answers come before or after the Scenario Factory tool runs. Scenario Factory cannot change them without changing the platform, and it owns no platform mechanism (specification, section 1.8b).

## Safety

Both cases fail closed. The unauthenticated call reaches no operation. The large result is withheld whole, not cut. The effect is a different error form, and an artifact between 1 and 5 MiB cannot be read over MCP; the API and the CLI still give it.

## Options

| # | Option | Cost | Effect |
| --- | --- | --- | --- |
| A (recommended) | Accept the platform answer for these two cases as a recorded deviation of PC-2 and PC-4 on the MCP door, and name both in the MCP manual | One sentence in the ADR, one paragraph in the manual, the two tests then state the platform answer | No platform change |
| B | The platform owner lets an application map the two answers to its own error form and set its own result bound | A platform change after ARCH-FREEZE, with its own review | The three doors answer alike |

**Until it is decided** `tests/parity/test_pc2_composed_mcp.py` holds both cases as strict expected failures, so a platform change that closes one of them is noticed.
