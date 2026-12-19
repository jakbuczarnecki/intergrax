# DW2 A2-051: original selection of the 47 COMPAT-X-R2-P0-R2 failures

Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md`, task ECS-S5-27-DW2.
Revision searched: `6e0837090cf3301c1fb28e72c70fd3f24b846022` and all refs reachable from `git log --all`.

## What the records say

Only one record states the figure: `docs/project/maintainers/qualification/COMPAT_X_CONTRACT_SCHEMA_EVOLUTION_CERTIFICATION.md:443`, introduced by commit `e5ae6a3e3` (2026-10-11, "docs(compat-x): close R2 persisted inventory after audit"), accepted evidence head `78bd502b5da5284b1bdaae2e321b7076fa22227d`:

> "representative targeted `uv run pytest -p no:xdist` on current HEAD @ accepted evidence records **47 failed / 1633 passed** (session capture `.tmp/session/compat-x-r2-p0-r2/pytest-targeted.log`). Failures span governance identity (`active execution governance identity required`), tool side-effect safety, agent-distribution architecture gates, integration catalog double-registration (`redis`), and runtime events spine/export composition."

So the run was 1680 tests (47 + 1633), selected as "representative targeted" without a path list. The register entry `EDER-D-0750` (a mirror of the same line) says "47 failed of 1680 targeted tests".

## Searches made (all returned nothing that supplies the command or the 47 node ids)

| Search | Result |
|---|---|
| `git grep -n "pytest-targeted\|compat-x-r2-p0-r2" -- .` (current tree) | only `COMPAT_X...CERTIFICATION.md:443` (the claim) and an unrelated PROD-Q-P3 log name |
| `git log --all -S"pytest-targeted"` | `e5ae6a3e3` (the claim) and `e17c6aec6` (PROD-Q-P3, unrelated log) |
| `git log --all -S"compat-x-r2-p0-r2"` | `e5ae6a3e3` only |
| `git log --all --grep="R2-P0-R2"` | no commit message names it |
| `git log --all -S"47 failed" -- docs` | `e5ae6a3e3` plus unrelated commits (AFS-W3G-09: a different "47 failed" in `AFS_W3G_09B_CW11_LIVE_TREE_RECORD.md:130`, a 109-file run, not this suite) |
| `git grep -n "uv run pytest" 78bd502b5 -- <certification>` | lines 160-162, 256-258: three commands (`tests/qualification/compat_x/`, `tests/unit/runtime/schema/test_schema_registry_b07.py`, `tests/qualification/external_contract_compatibility/...`), the R2 gate commands, not the 1680-test selection |
| the four register documents (`KNOWN_RED_REGISTER.md`, `known_red_register.v1.json`, `EC25_KNOWN_RED_CLASSIFICATION.md`, `AFS_W3_22_KNOWN_RED_DISPOSITION.md`) for `COMPAT-X-R2-P0-R2`, `47`, `1633` | no hit (also stated in the AUD) |
| `git grep -ln "active execution governance identity required"` | 9 files; none is a failure list for this run |
| `.tmp/session/compat-x-r2-p0-r2/pytest-targeted.log` | not tracked, not in any commit |

## Result

- The original selection command does not exist in the repository, in its history, or in any record. It cannot be reconstructed: "representative targeted" names no path list, and 1680 tests are not the three R2 gate commands.
- The per-failure list does not exist either; no per-failure mapping to fix, waiver or still-red can be produced. Only five failure categories are recorded (governance identity, tool side-effect safety, agent-distribution architecture gates, integration catalog double registration `redis`, events spine/export composition), with no node ids or counts per category.
- Not run: re-running a guessed selection at today's tree would produce different failures and would not be the 47; it was not attempted.

## What remains

The original session capture or its command exists only with whoever ran R2-P0-R2 on 2026-10-11. Options for the QUAL-X owner (decision): (a) supply the capture or command, then the mapping can be derived; (b) declare the 47 not recoverable and state the claim as an unrecoverable historical count with the five categories (this needs the Operator if it becomes an accepted limitation, D-2). Register items settle in ECS-S5-38 (known-red). Nothing further is doable by a repository agent.
