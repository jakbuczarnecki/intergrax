# T-IGX-182-A | ARCH-FREEZE roadmap 5.2: agent-executable documentation and evidence nodes

Mandate: governance/mandates/M-002.yaml
Implementer session: local_6d3db48d-bfe6-4d1e-87e9-433b1059ae84
History: preserve

## Scope

Roadmap section 5.2 dispositions for PT-D01, PT-D05, PT-D06, PT-D07, PT-R03, PT-E02, PT-E03, PT-R02,
T-AF2-ECAP-REVISION, T-AF2-MANIFESTS, T-AF2-RED-CLASSES and T-AF2-VBN-DOSSIER, recorded as a dated section of the node
ledger. PT-E03 (findings EQOA-A6-001, A6-006) is the one node with executable work left: it is delivered here from the
plan and write set of `T-IGX-115-J` (no work had started under that ticket): a certifying-mode hook that turns skips
under the ENT-AUDIT-X acceptance tree into failures, and a content check replacing the presence-only architecture debt
gate. The gate needs row `P1-ARCH-01` settled: the register's currency note names the domain plan as the deciding
source, and that plan records APP-EVOL-8 (P1-ARCH-01) as Done.

The other nodes were delivered earlier under `T-IGX-042-A/B/C`, `044-C`, `046-B/E`, `047-A`, `115-K`; those tickets
are not changed here.

## Test contract

- `uv run pytest` on the two new `test_e03_*` files and the two `ideal_harness` consumer tests.
- `uv run python scripts/maintenance/check_architecture_debt_register.py`
- `uv run ruff check` on the changed Python files.
- `uv run python -m scripts.governance.igx_gov ticket`

## Write set

- `governance/tickets/T-IGX-182-A.md` (new)
- `docs/project/maintainers/qualification/arch_freeze_program/ARCH_FREEZE_NODE_LEDGER.md`
- `docs/project/technical/guides/ARCHITECTURE_DEBT_REGISTER.md`
- `scripts/maintenance/check_architecture_debt_register.py`
- `tests/qualification/ent_audit_x/acceptance/conftest.py` (new)
- `tests/qualification/ent_audit_x/acceptance/test_e03_debt_gate_content.py` (new)
- `tests/qualification/ent_audit_x/acceptance/test_e03_semantic_wrappers_fail_not_skip.py` (new)

## Merge class

Not agent-mergeable: `scripts/maintenance/check_architecture_debt_register.py` (default deny) and
`tests/qualification/ent_audit_x/acceptance/conftest.py` (`never_agent_mergeable: **/conftest.py`).

## Out of scope

Roadmap, Operator decision register, manifests, `known_red_register.v1.json`, `rw_plan.v1.json`, the SHA ladder,
`tests/unit/governance/`, wrapper files, `.github/`, a certifying run, FRZ promotion, merge.

## Lifecycle state

quality_gate

## Review

Pending: independent review by a session that did not implement.

Review: PASS @ de5b3753abcba7c923f389ae94e47ce3f7ac781a
Reviewer session: local_2ef8efa0-5c17-470f-9748-ba78904f8b97
