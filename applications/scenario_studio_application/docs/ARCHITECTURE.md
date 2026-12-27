# scenario_studio_application architecture

| Part | Owner |
|------|-------|
| HTTP composition | platform `ApiConfig -> create_app` |
| Runtime and its lifespans | platform `build_harness_host_runtime`, `build_factory_lifespans` |
| SFX validation, authorization, identity | `agents/scenario_factory/services/` |
| Manifest and package | `ApplicationManifest`, `ApplicationPackage` (unchanged) |

Binding decisions: ADR-SFX-003 (host and web door), ADR-SFX-004 (one service layer),
ADR-SFX-005 (operation catalog sidecar).

Rules: LAB only; no business routes before API v1; no no-op JWT verifier; CORS stays closed.
