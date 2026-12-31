<!--
© Artur Czarnecki. All rights reserved.
Intergrax framework – proprietary and confidential.
Use, modification, or distribution without written permission is prohibited.
-->

# Open risk - an IDE agent holding a human token can approve and submit

**DRAFT - NOT SIGNED.** Prepared for the Operator. It decides nothing and is not a signature or evidence.

**Question:** how is an approval or submit kept a human act when an IDE agent holds that human's token?

Related: [OD-SFX-17](../operator_decisions/OD-SFX-17.md) (any door may record, human-attributable principal only), [OD-SFX-18](../operator_decisions/OD-SFX-18.md). Found by reading code; nothing was run.

Paths: `APP` = `applications/scenario_studio_application`, `SF` = `agents/scenario_factory`.

## Enforced today

| Fact | Where |
| --- | --- |
| Tenant and principal come only from the verified credential | `APP/serving/door.py:54-92` |
| An API key is capped at L1; a bearer token at L2 | `SF/services/policy.py:25-31`, `SF/contracts/policy.py:16` |
| Approve, agentic handoff and certification acts require `IDP_BEARER` and actor `HUMAN` | `SF/services/support.py:84-99` |
| The author or a contributor cannot approve their own blueprint | `SF/blueprint/approval.py:150` |
| Blueprint approval needs an explicit, revocable approval grant | `SF/blueprint/approval.py:302-316`, `APP/host/approval_rights.py:47` |

## Not enforced

| Fact | Where |
| --- | --- |
| Every verified IdP token becomes `principal_type=USER`, so a machine client with a tenant passes as `HUMAN` (platform defect) | `intergrax/contracts/request_identity_spine.py:27`, used by `APP/serving/door.py:76-77` |
| MCP exposes every catalog operation as a tool, including approve and submit, with ceiling L2 | `APP/mcp/server.py:54`, `:76`; `SF/services/policy.py:24` |
| The extension sends the human's token; only prose forbids the agent from approving or submitting | `APP/ide/extension/mcp.json:7`, `SESSION_GUIDE.md:21` |
| `sfx.submit_engineering` has no `human_approver` check; only its L2 level and authorship check protect it | `SF/services/operations.py:230`, `:458` |
| A person who writes a specification with an API key (recorded as `SERVICE`) and approves it with an own bearer token (recorded as `HUMAN`) is seen as two principals, so the self-approval check does not notice it | `SF/services/product.py:576-577`, `SF/services/support.py:75` |
| No token scope, client id or delegation claim is checked | scopes are only copied, `APP/host/identity.py:58` |

The same token also works on the HTTP API (`APP/serving/api_v1.py:56`), so removing MCP tools alone does not close the risk. With a non-author approver's token an agent can approve; after approval it can submit, and the record names the human. OD-SFX-17 holds as attribution, not as proof that the human acted.

## Remedies

| # | Remedy | Cost | Effect |
| --- | --- | --- | --- |
| R1 | Approve, submit, export and certify require a scope or fresh interactive sign-in issued only to a human approval client, never to the IDE token; fix the `USER` hard-coding | IdP configuration (Operator), platform identity contract change, small SFX checks | Closes MCP and HTTP, fails closed, as long as that token is never given to an agent |
| R2 | Mark the IDE token as delegated (token exchange, `act` claim) and map it to actor `AGENT`, which the existing ceiling holds at L1 | Similar, plus IdP support | Reuses the ceiling; a full token pasted into the IDE still counts as human |
| R3 | Set the MCP door ceiling to L1 (`SF/services/policy.py:24`) | One line, plus amendment of OD-SFX-17 | Closes MCP only; the HTTP API stays open |

**Interim, no code:** give the IDE agent a separate member principal without the approval grant. It stops blueprint approval, not submit or other L2 acts.

**Recommendation (proposal):** R1, and the interim step until it lands. Requiring a stronger proof is a security decision and belongs to the Operator.

## Signature

| Field | Value |
| --- | --- |
| Option chosen | NOT SIGNED |
| Operator, date | NOT SIGNED |
