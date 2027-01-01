<!--
© Artur Czarnecki. All rights reserved.
Intergrax framework – proprietary and confidential.
Use, modification, or distribution without written permission is prohibited.
-->

# Platform sandbox with no outgoing traffic

**DECIDED on 2027-01-01: option A**, recorded in [OD-SFX-32](../operator_decisions/OD-SFX-32.md). This file is the basis of that decision; it is not itself a signature or evidence. The text below is the state before the decision.

**Question:** who adds the missing "no outgoing traffic" attestation to the platform sandbox, and with which provider?

**Sign when:** before the first counted agentic run (SFS-W2-06, SFS-W2-12). [OD-SFX-31](../operator_decisions/OD-SFX-31.md) makes that run a condition of Release 1.

**Facts at `7f83c12152`:** Studio runs code that is no deterministic scaffold only in a platform sandbox that attests an enforced denial of outgoing traffic. No provider on the platform attests it, so every such run is refused before it starts.

| Place under `intergrax/` | What is missing |
| --- | --- |
| `runtime/sandbox/hosted_session.py` | A session that requires `deny` opens as a plain session, with no security evidence |
| `integrations/providers/sandbox_host/e2b/backend.py` | Supports an allowlist of hosts only; rejects `deny` and attests it as not enforced |
| `integrations/providers/sandbox_host/e2b/integration.py` | File upload passes keyword-only arguments by position, so an upload fails |
| `integrations/contracts/sandbox_host.py` | No way to destroy a session; it lives on at the provider until its time limit |

`daytona` and `modal` attest nothing. OD-SFX-24 allows one storage change in `intergrax/` and covers none of these. The specification forbids Scenario Factory to build a mechanism of another owner without a decision.

| Option | Consequence |
| --- | --- |
| A. The platform change is made now as its own small PR: `deny` for e2b read back from the provider, the upload repair, and destroying the session. Independent review before merge | Smallest change; the existing e2b adapter already reads the network state back. Needs an e2b account and key. Package code is sent to an outside provider |
| B. A provider that runs on the customer's own infrastructure is added to the platform | Code never leaves the customer. A new provider and a longer task; the environment rules exclude Docker today |
| C. Wait for the platform roadmap (`PROD-Q-P1`, open) | No change now. Release 1 cannot be accepted until that row is done |

An allowlist with one unreachable host in place of a denial is not an option: it would not be the denial the criterion names.

**Recommendation (proposal):** A for Release 1, with reference and synthetic data only. B belongs to the customer environment of Release 2.

**What the Operator provides for A:** an e2b account; the key as `INTERGRAX_E2B_API_KEY` in the environment, never in a file of the repository; a template with Python 3.12 and the platform installed, named by `INTERGRAX_E2B_TEMPLATE_ID`; a cost limit.

## Signature

| Field | Value |
| --- | --- |
| Option chosen | NOT SIGNED |
| Operator, date | NOT SIGNED |
