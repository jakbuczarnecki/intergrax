# ECS-S5-33 - A4-003 / A4-004 gate run record

Contract C-RUN, verification V-RUN. Gap class G-EVD. Legacy refs: EC-25, EQO-X-01.

## Gate identification

EQOA-A4-003 (BLOCKER) and EQOA-A4-004 (HIGH) are both assigned to `EQO-W2-02` (`EQO_B2_DISPOSITION.jsonl`), ticket `T-IGX-043-G`
(`governance/tickets/T-IGX-043-G.md`, S5). The named gate is the Tier-boundary gate of EQO-W2-02:

- A4-003: `scripts/maintenance/check_intergrax_no_applications_imports.py` (closure condition: exit 0 at an exact SHA) and
  `tests/unit/runtime/architecture/test_wa_boundary_inversion_gate.py` (NT-ROW-001).
- A4-004: `tests/unit/agents/test_wa_agent_import_rule.py` (NT-ROW-002, NT-WA-13/17) and `scripts/maintenance/check_agent_registry_bypass.py`
  (informational per the ticket).

Targeted only; not a broad profile, so no Operator-mode blocker applies.

## Run

Revision: `a29a917f6f77e3c02090a482ebbffa93dfcfdb6d` (equal to origin/development at run time, clean worktree). Claimed with `igx_goal test-claim --epoch 1` (answer: run).

| # | Command | Exit | Result |
|---|---------|------|--------|
| 1 | `uv run python scripts/maintenance/check_intergrax_no_applications_imports.py` | 0 | `tier-3 applications import audit: OK` |
| 2 | `uv run pytest tests/unit/runtime/architecture/test_wa_boundary_inversion_gate.py tests/unit/agents/test_wa_agent_import_rule.py -q` | 0 | 7 passed, 0 failed |
| 3 | `uv run python scripts/maintenance/check_agent_registry_bypass.py` | 0 | `check_agent_registry_bypass: OK` |

An earlier attempt of command 2 with an extra `-p no:cacheprovider` flag exited 4 (`Unknown config option: cache_dir`, 0 tests ran): a command-line error, not a gate result; superseded by row 2.

## Verdict

Gate PASS on the stated revision. No defect record is needed (no failure). The result is scoped to this revision and these commands; it does not
by itself close A4-003/A4-004 (the disposition belongs to ECS-S5-03).

## Link

ECS-S5-03 will link this record as evidence for the A4-003 and A4-004 dispositions (PT-Q02 input).
