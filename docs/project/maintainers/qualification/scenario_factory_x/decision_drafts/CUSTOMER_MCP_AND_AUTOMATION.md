<!--
© Artur Czarnecki. All rights reserved.
Intergrax framework – proprietary and confidential.
Use, modification, or distribution without written permission is prohibited.
-->

# Customer MCP servers and automation platforms

**DRAFT - NOT SIGNED.** Prepared for the Operator. It decides nothing and is not a signature or evidence.

**Question:** how does Scenario Factory use an MCP server or an automation platform that the customer already runs? (SFP-S9-04)

**Sign when:** before a scenario at a customer depends on such a system. Who decides: the platform owner whether the platform gets an MCP client (dependency E-5); the Operator the behaviour of Scenario Factory.

**Facts at `5e030bf874`:**

| Fact | Where |
| --- | --- |
| The platform has an MCP server | `intergrax/applications/_shared/mcp_application_server.py:49`, tool export `intergrax/tools/exporters/mcp.py:14` |
| No module of `intergrax/`, `agents/` or `applications/` outside tests imports the MCP client library | search for `mcp.client` and `ClientSession` |
| A client is used only by tests and evidence scripts | `tests/fixtures/tool_life_x_mcp_subprocess_qualification.py:75`, `docs/project/maintainers/qualification/iiac_evidence/PDC-X/MCP-RC/adversarial_scripts/adv_probe4.py:11` |
| The capability catalog knows agents, skills and tools only | `intergrax/contracts/capability_catalog/kind.py:12` |
| The platform has an n8n workflow provider over the HTTP API; it is not verified on a customer account | `intergrax/integrations/providers/workflow_orchestrator/n8n/integration.py:28`, `intergrax/integrations/_shared/p8/factories.py:577` |

Scenario Factory builds no mechanism of another owner (specification, section 1.8).

| Option | Consequence |
| --- | --- |
| A. The platform owner adds an MCP client as a governed provider | One client with the policy, secrets and audit of the platform. A server and its tools are qualified like any provider. Needs a platform change with its own review; no date today |
| B. Scenario Factory builds its own client | Fast for one scenario. A second way to call tools, outside platform policy and qualification; breaks section 1.8 and H2 |
| C. Customer MCP servers stay unsupported and are reported | No new code of another owner. The inventory names the gap and its owner; a process that needs only such a server cannot be automated yet |
| D. The customer's automation platform is used through its HTTP API as an ordinary connector | Existing automation is used where a provider exists. Same qualification and policy as any provider. Does not help with a system that offers an MCP server only |

**Recommendation (proposal):** no own client (not B). C until the platform owner delivers A. Automation platforms only as ordinary providers (D).

## Behaviour of Scenario Factory under the recommendation

- A system is declared with `reached_through`: `DIRECT` (default), `MCP_SERVER_ONLY` or `AUTOMATION_PLATFORM_ONLY`. The person or intake that declares the system states it; Scenario Factory does not detect it.
- A system of the last two kinds is kept in the inventory with a gap: class `missing_capability`, closing route `REQUEST_PLATFORM_SUPPORT`, detail that starts with `unsupported:` and names what is missing and who owns it. It is not matched and cannot be written to. Other systems are matched as usual.
- An automation platform that has an HTTP API and a connector is declared as its own `DIRECT` system and matched by a claim like any provider.
- When the platform delivers a client, the composition names it (`PlatformChannelClient`: channel, exact catalog identity). A claim of exactly that identity then passes the catalog match and the write path like any provider. Nothing in the product names one today. This is tested with a double only; it is not evidence that a customer server works.

## Signature

| Field | Value |
| --- | --- |
| Option chosen | NOT SIGNED |
| Platform owner, date | NOT SIGNED |
| Operator, date | NOT SIGNED |
