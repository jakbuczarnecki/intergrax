# AFS-W6-11 M3 preconditions (DF-035, DF-036)

Base: development at fb01d69800 (branch `afs-w6-11/prep`). Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (AFS-W6-11).

## 1. DF-035 F10 normative matrix

- Script (unchanged, under held `scripts/`): `scripts/qualification/render_ebh7_f10_normative_matrix.py`.
- Outputs (both under `docs/project/maintainers/qualification/`, not held): `EBH_7_B6_F10_ECAP_NORMATIVE_MATRIX.md` (matrix) and `EBH_7_ECAP_CURRENT_HEAD_AUDIT_REPORT.md` (computed block).
- Cause: outdated rendered matrix file, not a script or product defect.
- `--check` before: exit 1, STALE.
- Re-render (no flag): exit 0. Only the matrix file changed; the report block was already in sync.
- `--check` after: exit 0, IN SYNC.

| File | sha256 before | sha256 after |
|---|---|---|
| EBH_7_B6_F10_ECAP_NORMATIVE_MATRIX.md | c0cbcf38c242688738fa69159bf34a113def5c2cbebe925b597aade9017a6d33 | 6fd289e10130a4c93a3c22eb368eebca34a25fa677a8558f02b350a44ebe066e |
| EBH_7_ECAP_CURRENT_HEAD_AUDIT_REPORT.md | cf6d17022da8d85eb4804275234bddf247f16fa31b4c3707cc5f86938a8a5e70 | cf6d17022da8d85eb4804275234bddf247f16fa31b4c3707cc5f86938a8a5e70 |

Finding: the re-render disposition is `B6-F10 BLOCKED / EXACT MISSING OBLIGATIONS`:
C1 n=32 failed=30; C2 n=43 failed=43; C3 n=105 failed=99; C4 n=11 failed=11; C5 n=3 failed=3.
The matrix is now in sync, but F10 does not PASS. It stays BLOCKED, consistent with the B6-F10 BLOCKED render in `AFS_W5_06_MATRIX_ATTESTATION.md`. The B6 PASS precondition of AFS-W6-11 is not met by this re-render; the missing obligations need a decision (no repair here).

## 2. DF-036 classification of the 3 red tests

Each test was run alone, bounded (`igx_bounded.py run --limit 900`), no xdist, basetemp `.tmp/pt/w611/<n>`. Logs: `.tmp/session/tasks/w611{a,b,c}.log` in the executor worktree.

| Test | Result | Cause | Class |
|---|---|---|---|
| `tests/unit/compat/langchain/test_wf_campaign_b_tenant_bridge.py` | exit 5, 1 skipped, nothing collected (7.7 s) | module-level `pytest.importorskip("langchain_core")`; `No module named 'langchain_core'` (optional extra, `llm-langchain-ollama`) | ENV |
| `tests/qualification/ebh_7/tenant_platform_e2e/test_ebh7_platform_tenant_boundary_proofs.py::test_ebh7_ten_e2e_14_backend_switch_preserves_tenant` | 1 failed (37 s) | `RuntimeError: ... mandatory dependency 'duckdb' missing` raised by `require_python_module` | ENV |
| `tests/qualification/ebh_7/cross_domain_e2e/test_ebh7_cross_domain_platform_proofs.py::test_ebh7_xdm_016_vbn_composition_factory_behavioral` | 1 failed (8 s) | same `duckdb` missing | ENV |

Evidence basis: each failure is a missing optional or extra dependency (duckdb in `integrations-duckdb`, langchain-core in `llm-langchain-ollama`) and no assertion on product behaviour failed. Caveat: the classification holds for an environment synced without those extras (as here); no extras were installed (environment freeze). It is not proven that the extras install and pass the tests. The M3 run environment must either carry the extras (then the tests run) or keep these 3 as ENV rows. No FIX row results from this analysis.

## 3. DF-036 ENV proof with declared extras

`duckdb` is declared in extras `dev-ci` and `integrations-duckdb`; `langchain-core` in `dev-ci-rag`, `dev-unit-cert` and `llm-langchain-ollama`. Both are in the existing locked set (no pyproject.toml or uv.lock edit, no new vendor).

- Sync: `uv sync --frozen --extra dev-ci --extra dev-ci-rag` (bounded, succeeded).
- Rerun, once each, bounded, `uv run --frozen --no-sync pytest <nodeid> -q --basetemp .tmp/pt/w611/r<n>`, no xdist:

| Test | Result with extras |
|---|---|
| `test_wf_campaign_b_tenant_bridge.py` | 2 passed (0.98 s) |
| `test_ebh7_ten_e2e_14_backend_switch_preserves_tenant` | 1 passed (36.7 s) |
| `test_ebh7_xdm_016_vbn_composition_factory_behavioral` | 1 passed (5.5 s) |

Conclusion: ENV proven for all 3 (they fail only when the declared extras are not synced and pass with them). The M3 run environment must be synced with `dev-ci` and `dev-ci-rag`, otherwise these 3 stay known-red ENV. The caveat in section 2 is superseded.
