# T-IGX-330-A | AHE-W8 consumer contracts and tooling

Mandate: governance/mandates/M-004.yaml
Implementer session: local_f6d84072-36ed-46a7-97bf-5578e323f385

## Scope

AHE-side parts of AHE-W8-01..05 that need neither W7 results nor another owner's code: versioned consumer
contracts, scenario design advice over already executed arms, an II-W7-01..06 evidence reference map, a
synthetic reference scenario with benefit measurement, and an exact-commit audit input package. No execution
authority, no provider call, no benefit claim, no acceptance verdict.

## Test contract

- `uv run pytest tests/unit/runtime/adaptive/agent_design_search/test_adas_w8_consumers.py tests/unit/qualification/test_ahe_w8_tooling.py tests/unit/runtime/adaptive/test_package_imports.py`

## Write set

- `governance/tickets/T-IGX-330-A.md`
- `docs/project/maintainers/plans/satellites/AHE_EXECUTION_REGISTER.md`
- `intergrax/runtime/adaptive/agent_design_search/consumer_contracts.py`
- `intergrax/runtime/adaptive/agent_design_search/intelligence_evidence.py`
- `intergrax/runtime/adaptive/agent_design_search/scenario_design.py`
- `scripts/qualification/ahe_w8/__init__.py`
- `scripts/qualification/ahe_w8/__main__.py`
- `scripts/qualification/ahe_w8/audit_package.py`
- `scripts/qualification/ahe_w8/reference_scenario.py`
- `scripts/qualification/ahe_w8/w7_reference.py`
- `tests/unit/qualification/test_ahe_w8_tooling.py`
- `tests/unit/runtime/adaptive/agent_design_search/test_adas_w8_consumers.py`

## Not built

- W8-01: qualification and acceptance of the contracts by consumer owners.
- W8-02: Intelligence-side wiring (Intelligence-owned); measured W7 evidence (W7 not run, protocol not
  approved); composition evidence is not an input of the map.
- W8-03: Scenario Factory-side consumption (Scenario Factory-owned).
- W8-04: a measured adaptive benefit (needs admitted root execution, an approved protocol and budget).
- W8-05: the independent audit and final acceptance.

## Out of scope

- `search_controller.py`, W6 promotion modules, merge.

## Lifecycle state

quality_gate

## Ticket id

Renamed before merge: the first id was already taken on `development`; earlier branch commits carry that
id in their `Ref:` trailer.

## Review

Review: PASS @ b84465af690975daf170189f8d5b32d3ff1f7b03
Reviewer session: local_7b63f63b-4cba-4b14-bf4b-1daa43dc128b

Review: PASS @ 26495fba9664310018f56695a742d6e2ae656eb7
Reviewer session: cli_e127c711-d655-4c07-8a3f-34c4bce01f22

Review: PASS @ 4f8e545e3a57b101a6438715a96736f67a3c048b
Reviewer session: local_7b63f63b-4cba-4b14-bf4b-1daa43dc128b
