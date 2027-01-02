# Architecture Reopen Record: sandbox denial of outgoing traffic and scenario side-effect port (SFX)

Specification: [`SCENARIO_FACTORY_DELIVERY_SPECIFICATION.md`](../delivery-specifications/SCENARIO_FACTORY_DELIVERY_SPECIFICATION.md).

Status: **prepared, not approved**. The change needs a held-path exception in phase `POST_FREEZE`. Under [OD-AHE-01](arch_freeze_program/operator_decisions/OD-AHE-01-POST-FREEZE-EXCEPTION-2027-01-01.md), point (d), every exception needs its own Operator approval. None is recorded for this change, and no exception record is filed. The classification below is the author's.

Form: [`INTEGRAX_POST_FREEZE_EVOLUTION_GOVERNANCE.md`](INTEGRAX_POST_FREEZE_EVOLUTION_GOVERNANCE.md), "Architecture Reopen Record (Class C)".

## Trigger

Scenario Factory runs code that a model wrote. It may run it only in a platform sandbox whose provider attests isolation and an enforced denial of outgoing traffic. The E2B adapter of the platform supported an allowlist only, so no configured host could give that attestation. Scenario Factory must not build a second sandbox mechanism of its own.

A read-only scenario also has to refuse every write before it happens. The scenario runtime resolved the authorization port from the environment alone and gave a caller no way to supply one, although the harness host wiring already accepts an explicit port.

## Scoped surface

Eight held files. Nothing else in `intergrax/` is reopened.

| Path | Change | Class |
| -- | -- | -- |
| `intergrax/integrations/contracts/sandbox_host.py` | New optional protocol `SandboxSessionTeardown`; existing protocols unchanged | C (public contract module) |
| `intergrax/integrations/providers/sandbox_host/e2b/network_policy.py` | Deny-all payload and a check of the state the provider reports | C (security attestation) |
| `intergrax/integrations/providers/sandbox_host/e2b/backend.py` | Accepts `deny`; a refusal stays the reported error when teardown also fails | C (security attestation) |
| `intergrax/integrations/providers/sandbox_host/e2b/client.py` | No empty `allow_out`; command limit equals sandbox lifetime; a failed teardown raises | C (behaviour of an existing adapter) |
| `intergrax/integrations/providers/sandbox_host/e2b/integration.py` | `destroy_session`; upload arguments passed by name | C (behaviour of an existing adapter) |
| `intergrax/integrations/providers/sandbox_host/e2b/USAGE.md` | Text | C (follows the adapter) |
| `intergrax/runtime/sandbox/hosted_session.py` | Security requirements reach a capable host for `deny` too; `close()` | C (sandbox security path) |
| `intergrax/applications/_shared/scenario_runtime_baseline.py` | Optional `meaningful_side_effect_authorization`, kept by a rebuild | C (authorization boundary) |

The governance document sends every unclear case to Class C. Single rows could be argued as Class A or B; that is not claimed.

## Default behaviour

- The allowlist path keeps its payload and attestation. Without `deny`, no new rule applies.
- Without `meaningful_side_effect_authorization`, the port is resolved from the environment as before, in strict mode as well.
- A host without the security capability still opens a plain session for `deny`. Its evidence stays unknown, and a consumer that needs the denial must refuse the session.

Changes an existing user of the adapter can notice:

- `destroy_sandbox` raises after a failed teardown; it used to stay silent.
- A command may run for the whole sandbox lifetime; the SDK used to end it after 60 seconds.
- A session opened with `deny` on E2B used to be a plain session; it is now denied and attested, or refused.

## Affected invariants

None of INV-1 to INV-10 and REL-1 to REL-8 is meant to change. `DENY`, `REQUIRE_HUMAN` and `ALLOW` keep their meaning. The authorization port is an existing contract with an existing owner; the scenario runtime only passes it on. An explicit port replaces the resolved one in strict mode too, exactly as in the harness host, so the host that composes the runtime is responsible for the port it supplies.

## Reason and alternatives

- **Own sandbox in Scenario Factory:** refused, it duplicates a platform mechanism.
- **Allowlist with an empty or dummy host:** refused, it is not a denial and could not be attested truthfully.
- **Own copy of the scenario runtime builder in the Studio:** refused, it duplicates platform composition.
- **No change:** Scenario Factory then cannot run generated code under attested denial, and diagnostic runs in the Studio sandbox stay refused.

## Compatibility and migration plan

All additions are optional. No persisted schema, identity, event or stored record changes, so no data migration is needed.

## Recertification scope

Results: [`SFX_SANDBOX_POST_FREEZE_RECERTIFICATION.md`](SFX_SANDBOX_POST_FREEZE_RECERTIFICATION.md). An independent review at the exact published SHA is required before the exception is filed.

## Known limitations

- No live E2B sandbox was started. The account, the key and the cost limit come from the Operator.
- The provider documents no IPv6 rule, and inbound public sandbox addresses keep the provider default.
- `resolve_craft_sandbox` does not catch `E2bSandboxSecurityError`; the refusal surfaces as an error and nothing runs.

## Rollback plan

Revert the merge commit. No stored data depends on the change. Scenario Factory then refuses agentic runs again, which is its behaviour without an attested host.

## What this record does not change

`G2`, `M3` and `FCS` stay unchanged. There is no re-freeze, no production activation and no claim of a passed gate.
