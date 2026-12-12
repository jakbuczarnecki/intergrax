# KR-24 — product scaffold vs STRICT agent-contract authority (T-IGX-115-G)

Diagnosis only. The `xfail` marker, the scaffold, the authority and `T-IGX-039-A` files are unchanged.

## Base

`52ef6c2d0` (development `3da2fec104c019ac64356009a0e2681261e20e63` plus the T-IGX-115-C to F commits).

## Failure

`uv run pytest "tests/unit/applications/test_mcp_surface_opt_in.py::test_scaffold_defaults_mcp_to_opt_in[product]" --runxfail -q`: 1 failed with
`StrictAgentContractAuthorityError: STRICT agent contract resolution requires revision-bound authority`.

Path: `scaffold/new_application.py` (`_create_product_application`) → `scaffold/package_emit.py` (`write_scaffold_package_json`) → `applications/_shared/package_wiring.py` (`build_scaffold_application_package` → `build_application_package` → `collect_application_dependencies`) → `applications/_shared/roster_agent_contract_authority.py` (`resolve_roster_agent_contract`).

## Failing rule

`collect_application_dependencies` requires revision-bound authority when no `contract_authority` is passed, the environment is `STRICT` and the profile is `PRODUCT`; the compatibility resolver is then off and `resolve_roster_agent_contract` fails closed. The rule works as written.

## Owning module

`intergrax/scaffold/package_emit.py`: `write_scaffold_package_json` passes no `contract_authority`. At scaffold time no installed runtime revision exists, so `RosterAgentContractAuthority.from_revision_roster` cannot be used.

## Proposed fix (needs a plan amendment and a new Operator digest)

`package_emit.py` passes an explicit `ManifestAgentContractAuthority` holding the contracts of the agents the scaffold has just generated or bound (authoring-time snapshot, local channel only), and the strict `xfail` marker is removed.

Files: `intergrax/scaffold/package_emit.py`, `tests/unit/applications/test_mcp_surface_opt_in.py`.

Open point for the owner: `materialize_manifest_contract_authority_lab_compat` already builds such a snapshot but is documented as compatibility-only and not for production, so reusing it for a product scaffold is an authority decision. The STRICT rule itself stays unchanged.

## Limits

The proposed fix was not implemented or run.
