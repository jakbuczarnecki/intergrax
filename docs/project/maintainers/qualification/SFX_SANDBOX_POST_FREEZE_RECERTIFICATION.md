# Sandbox denial of outgoing traffic and scenario side-effect port: post-freeze recertification record

Specification: [`SCENARIO_FACTORY_DELIVERY_SPECIFICATION.md`](../delivery-specifications/SCENARIO_FACTORY_DELIVERY_SPECIFICATION.md).

Status: **recorded by the implementing side.** This is evidence for the independent reviewer. It is not a certification, an approval or an independent review, and it claims no passed gate.

Companion: [`ARCHITECTURE_REOPEN_SFX_SANDBOX.md`](ARCHITECTURE_REOPEN_SFX_SANDBOX.md).

## Tested state

| Item | Value |
| -- | -- |
| Tested commit | `75a260f9f9632d0b719a001d7ac8d4d47b1a2517`; later commits of this change may alter record files only |
| `development` contained | `2fb8de3c775a372f31faec3584a3dd2d4da04e72` |
| Freeze baseline `G2` | `4d605cc0ce7ed1a469ee4b9a42441a91e411d999`, unchanged |
| Date and place | 2027-01-02, Windows, Python 3.12, one file list per run, no `-n` |

The logs carry no commit SHA; the SHA is the commit checked out when the runs started. They are kept outside the repository, in `.tmp/session/tasks/` of the implementing worktree.

## Results

| Group | Paths | Result | Log SHA-256 |
| -- | -- | -- | -- |
| Scenario runtime | `tests/unit/applications/`: `test_scenario_runtime_baseline.py`, `test_scenario_runtime_profiles.py`, `test_diagnostic_readiness_composition.py`, `_shared/test_normal_close_releases_admission_thread.py`, `_shared/test_startup_failure_releases_admission_thread.py` | 63 passed, 2 skipped | `b6880aaa31767182667c0a0b67eb02086008a5816ea83d6e8851d2eee017037b` |
| E2B adapter and sandbox runtime | `tests/unit/integrations/providers/sandbox_host`; `tests/unit/runtime/sandbox/`: `test_sandbox_security_configurable_conformance.py`, `test_rw_tenant_hosted_session_per_tenant.py`, `test_cap_c1b_provider_capability_trust.py`, `test_p1_8_execution_environment.py` | 98 passed | `06a7cfbaab2a22fe41383418aa74ccabf06c16b0a415975e00b74c03fe3d82e4` |
| Sandbox consumers | `tests/unit/runtime/codecraft/`: `test_network_egress_allowlist_substrate.py`, `test_aw_7b_gate.py`, `test_ecc_maint_depth.py`; `tests/unit/runtime/security/test_p0_safety_7_sandbox_isolation_fail_closed.py`; `tests/unit/applications/`: `test_p6_integration_tool_wiring.py`, `test_rw_tenant_hosted_session_per_tenant.py`; `tests/integration/providers/sandbox_host/e2b/test_e2b_physical_egress_qualification.py` | 84 passed, 7 skipped | `1f9fd943aba4c87d9ae8f78265d7397ea22aaa19197c0a9fa25eb2b82d2ab763` |
| Attestation | `tests/unit/integrations/providers/sandbox_host`, `tests/unit/integrations/test_aw_7c_p4_sandbox_attestation.py`, `tests/unit/runtime/sandbox/test_sandbox_security_configurable_conformance.py` (partly the same files as above) | 55 passed | `b9a76d7fad5c981d18315d927e548ba88a2d4b42d35feb2c0961191b4753e4ec` |
| Policy gate and em dash ratchet | `tests/unit/governance/test_pfp_post_freeze_policy_gate.py`, `test_no_em_dash_ratchet.py` | 67 passed | `087093c6718282817e3e30559b6229de8ee93c66eb0a41404a2c49294d70af86` |

An earlier run at `7e7dc44a817f4d4d6fa00a03573214f7da45e8c6` failed the em dash ratchet because of two added comments. The tested commit corrects them; nothing else differs in the product code.

`ruff check` passes for every changed Python file.

## Skipped tests

- 2: package `fastmcp` is not installed in the environment of the runs.
- 6: the physical egress qualification needs E2B credentials, which were not available.
- 1: no enforceable hosted substrate is configured.

## Not covered

- **No live E2B sandbox was started.** That the provider really stops outgoing traffic is not proven here. Scenario Factory refuses agentic runs until a real probe passes.
- No full CI profile was dispatched.
- The held-path guard refuses this change until an exception with its own Operator approval is filed. That is the expected state of this record.
