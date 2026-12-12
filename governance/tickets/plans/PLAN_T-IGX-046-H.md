# PLAN T-IGX-046-H — PT-G01 G2-only: registry bypass gate AST (DP-14)

Status: **FINAL FOR APPROVAL** (batch S1.4a). Not approved. Phase: **pre-G2 in full** (`scripts/` is held from G2, MEP-AF2 V6.3).

## 1. Purpose and state at `development` @ `993c071ae`

EC-02/P1 slice of PT-G01 (OD-EC02-P1): AST enforcement of DP-14 in `scripts/maintenance/check_agent_registry_bypass.py` (finding EQOA-A4-004).

- The rewrite and its tests are already on `development` (`f364202f0`, `d80ed0875`, segment-aware package matching). The gate script exits `0` at `993c071ae`. Tests were not re-run for this plan.
- Those commits landed while the ticket was `plan_pending` with no `Approved:` line. Approving this plan authorizes the remaining work of section 3; it does **not** by itself approve the earlier commits. Their disposition is an Operator item and an input to the independent review. Recommended default: ratify them through that review, with no revert; a different answer needs a plan amendment (new digest).
- One deviation from section 4.4 found by reading the merged code: `check_imports_in_tree` catches `OSError` and `SyntaxError` only, so a file that is not valid UTF-8 raises `UnicodeDecodeError`. The process still fails, but no `relative_path:line: reason` finding is produced and later files are not scanned.

The earlier target branch `arch-freeze/rw-train` is obsolete: W3 runs on `development` (RW_PLAN section 15). Worktree per `/igx-worktree` from `development`.

## 2. Scope and dependencies

FRZ rows: FRZ-BND-01..03, FRZ-OWN-01, FRZ-OWN-04, FRZ-DOC-02, FRZ-DOC-04. Master-plan node PT-G01 (`WP12_DAG.md`; prerequisites DS-2, M1). Downstream: `T-IGX-053-I` (PT-S06) needs this slice merged. The remaining PT-G01 gates (seam ledger, closed-world, EBH-3 scan extension, construction, profile parity, direct serving) are **not** in this ticket.

## 3. Frozen write set and remaining work

```text
scripts/maintenance/check_agent_registry_bypass.py
tests/unit/maintenance/test_check_agent_registry_bypass_ast.py
```

1. Red-first: add a test with a non-UTF-8 `.py` file under a `tmp_path` `agents/` tree plus a second violating file; the test asserts one `relative_path:0: read error` finding for that file **and** the second file's violation. At the base it fails with `UnicodeDecodeError`.
2. Fix: decode errors become a `relative_path:0: read error: ...` finding; the scan continues.
3. No other behaviour change. No product path, `.github/` or `pyproject.toml` edit.

## 4. Technical contract (gate)

### 4.1 Internal API

```text
check_imports_in_tree(root: Path) -> list[str]
```

- Scan `root/agents/**/*.py`.
- Exclusions: paths with `tests` in `path.parts`; path allowlist `agents/__init__.py` only.
- Return sorted deterministic findings as `relative_path:line: reason` (violations and parse/read failures).
- No file mutation; no subprocesses in the checker.
- CLI: resolve repo root, call `check_imports_in_tree`, print findings, exit `0` iff empty else nonzero (same invocation as today).

Use `ast` for import classification (not regex). Comments and string literals are not imports.

### 4.2 `ast.Import` — each `alias.name` independently

| Import | Result |
|---|---|
| `import intergrax.integrations.contracts` | ALLOW |
| `import intergrax.integrations.contracts.foo` | ALLOW |
| `import intergrax.integrations.providers` | DENY |
| `import intergrax.integrations._shared` | DENY |
| `import intergrax.integrations` | DENY |
| `import intergrax.tools` | DENY |
| `import intergrax.tools.providers` | DENY |
| `import intergrax.integrations.contracts.foo as alias` | ALLOW |

`as alias` does not change module-name policy.

### 4.3 `ast.ImportFrom` — `node.module`

| Import | Result |
|---|---|
| `from intergrax.integrations.contracts import Foo` | ALLOW |
| `from intergrax.integrations.contracts.foo import Bar` | ALLOW |
| `from intergrax.integrations.providers import Foo` | DENY |
| `from intergrax.integrations._shared import Foo` | DENY |
| `from intergrax.integrations import contracts` | DENY |
| `from intergrax import integrations` | DENY |
| `from intergrax.tools import Foo` | DENY |
| `from intergrax import tools` | DENY |

Relative imports: no new policy in this plan (no expanded relative-import interpretation).

### 4.4 Failure semantics

- `SyntaxError` → finding, exit nonzero.
- Other read/parse failures → finding, not PASS.
- Stable sorted `relative_path:line` in CLI output.
- No allowlist of six historical contract-leaf files.
- Zero findings → exit `0`.

### 4.5 Expected outcome

Six historical `intergrax.integrations.contracts.*` imports under `agents/` are no longer violations; true bypass imports remain blocked.

## 5. G1 residual

`scripts/maintenance/check_intergrax_no_applications_imports.py` is not edited. The Q-WA-01 residual recorded in `PLAN_T-IGX-043-G.md` keeps its owner there; that script is regression-only here.

## 6. Test contract

One process at a time; pytest only behind `D:\Projekty\_wt\_locks\pytest.lock` (`_acquire.py`).

1. Red-first and verification (one command): `uv run pytest tests/unit/maintenance/test_check_agent_registry_bypass_ast.py tests/unit/agents/test_wa_agent_import_rule.py::test_wa_13_agents_tree_uses_only_integration_contract_leaves tests/unit/agents/test_wa_agent_import_rule.py::test_wa_17_old_gate_pattern_matches_only_contract_leaf_files`
2. `uv run python scripts/maintenance/check_agent_registry_bypass.py` (exit `0`)
3. `uv run python scripts/maintenance/check_intergrax_no_applications_imports.py` (exit `0`)
4. `uv run python -m scripts.governance.igx_gov ticket`

## 7. Acceptance and review

- Only the two write-set paths plus this ticket change; this plan changes only through a new digest.
- Commands 1-4 green at the implementation SHA; red-first output recorded.
- Independent V reviewer (not implementer, not plan author) checks the whole gate against section 4, including the earlier commits.

Nothing in this plan claims PASS, FRZ promotion, stage closure, independent verification, G2 or M3. An implementer never approves or independently reviews their own work. Push, PR, merge and integration are human-only. Commits carry `Ref: governance/tickets/T-IGX-046-H.md` and no AI-tool attribution.

## 9. Amendment A1 (under mandate M-002): remaining pre-G2 PT-G01 gates

Supersedes the sentence of section 2 that leaves the remaining gates outside this ticket. Gates, definition sources and the write set are in the ticket (`## Scope`, `## Write set`). Every gate carries a seeded red case. No product path changes; an existing violation outside product code is recorded as a closed census that may shrink and may not grow.

Test commands (one process at a time):

```text
uv run pytest tests/unit/architecture/test_g01_*.py tests/unit/architecture/test_seam_ledger_gate.py tests/unit/architecture/test_ebh_3_dependency_ownership_gate.py -q
uv run python scripts/maintenance/check_seam_ledger.py
uv run python -m scripts.governance.igx_gov ticket
```

