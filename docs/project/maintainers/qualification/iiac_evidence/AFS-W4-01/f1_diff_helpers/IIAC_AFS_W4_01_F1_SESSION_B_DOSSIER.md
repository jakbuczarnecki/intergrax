# IIAC AFS-W4-01 R1 Session B - Independent Audit Dossier (`stage_id=IIAC-GOV-1`)

| Field | Value |
|---|---|
| Role | Independent Quality Auditor, Session B |
| Mandate | Finding F1: `paths_changed_between` / `product_paths_changed_between` were rename-blind and mishandled quoted non-ASCII paths |
| Audited commit | `d3423efbbb2de211c3a1efa07d08d4d98019dfc9` (branch `afs-w4-01/w3-fix-g2`, parent `ff53bf92701d929eac99d813ae75608bf332cbc2`) |
| Audited tree | `4371880f47750ea6974eedeea739de946acb20d8` |
| Policy | `IIAC-2026-11-05.1` |
| Verdict | **PASS** |

## 1. Authority
Read-only audit in a separate worktree (`r1-session-b`). No tracked file was left modified, nothing committed or pushed. The N1 mutation was reverted with `git checkout`.

## 2. Code review (`git diff ff53bf927 d3423efbb`, 3 files)
- `paths_changed_between` now returns `[p for p in changed_paths_strict(...) if p.startswith(prefixes)]`; `product_paths_changed_between` delegates with `PRODUCT_PATH_PREFIXES`. Signatures and `list[str]` return unchanged.
- ASCII equivalence: same prefix filter and backslash normalisation. Intended differences: no per-line `.strip()`, no rename collapsing.
- Fail-closed: `changed_paths_strict` raises `RuntimeError` on git failure; the only scripts/ caller, `verify_iiac_role_separation.py`, catches `RuntimeError` and records an error (no silent pass).
- Rename: `--no-renames` reports old and new path. Non-ASCII: `core.quotePath=false` plus `-z`.
- Callers: `verify_iiac_role_separation.py` (2 sites); `test_iiac_activation_gate.py:736` only an AST name check; remaining callers are historical evidence scripts under docs/.
- Nothing else changed.

## 3. Test matrix
See `test_matrix.txt`. (a) 115 passed, 1 skipped, 2 failed (only ACT-N11 on `iiac_common.py`, expected); (b) 82 passed.

## 4. Mutation check N1
`elif not is_ancestor_or_equal(repo, sha, commit):` -> `elif False:`; `-k approval_history` failed (1 failed, exit 1); restored, status clean.

## 5. Evidence only
`verify_iiac_policy_activation --require-in-force`: exit 1, "ACT-N11 stale audit after material governance change: scripts/governance/iiac_common.py" (expected; rebind follows this PASS).

## 6. Findings
None.
