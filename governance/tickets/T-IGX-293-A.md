# T-IGX-293-A | AHE-W7 offline qualification tooling and protocol proposal

Mandate: governance/mandates/M-004.yaml
Implementer session: local_be80ff68-b12c-4c61-ace5-cf2aa40e947b

## Scope

Prepare AHE-W7-01..06 without executing it: offline tooling that validates a digest-bound protocol, the three
task partitions and an evidence bundle of canonical `EvalRun` records, and renders a dossier with per-criterion
statuses; a synthetic dry run; one protocol proposal with thresholds, cost estimate and the decisions needed.
No paid or provider call, no verdict, no runtime change.

## Test contract

- `uv run pytest tests/unit/qualification/test_ahe_w7_tooling.py`
- `uv run python -m scripts.qualification.ahe_w7 dry-run` (synthetic data only)

## Write set

- `governance/tickets/T-IGX-293-A.md`
- `docs/project/maintainers/qualification/ahe_w7/W7_PROTOCOL_PROPOSAL.md`
- `scripts/qualification/ahe_w7/__init__.py`
- `scripts/qualification/ahe_w7/__main__.py`
- `scripts/qualification/ahe_w7/dossier.py`
- `scripts/qualification/ahe_w7/dry_run.py`
- `scripts/qualification/ahe_w7/evidence.py`
- `scripts/qualification/ahe_w7/protocol.py`
- `tests/unit/qualification/test_ahe_w7_tooling.py`

## Out of scope

- Protocol approval, thresholds and cost (reserved to the Operator); any measured run.
- Execution-owned root execution composition, blind random control strategy, experience publication authority.
- Execution register status changes; merge.

## Lifecycle state

quality_gate

## Review


Review: PASS @ 68039b39a12d2b33bb1aca82d6c9fd0b69e42e29
Reviewer session: local_7b63f63b-4cba-4b14-bf4b-1daa43dc128b
