# ECS-S5-17 (WB03) stages EXE and EVD

Specification: docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md (ECS-S5-17 WB03 DES-EXE-EVD-DIS)

## DES binding
- Preregistration: `PREREGISTRATION.md`, sha256 `3073589c5dd7e0955c1978bdf35f0ca86c3f1a0f87cc42df5789f2aa48ee9e10` (file `PREREGISTRATION.sha256`).
- DES commit (separate, pushed before any probe ran): `fa20547f31358f226489a1f93933459d930a1496`.

## EXE: run revision
- Probes ran in this worktree (branch `worktree-agent-a97d2d47ba35a39e5`) after merging `origin/development`; merge HEAD at run: `2173d380c66dda71366d756236d61504e02750ca`.
- Run revision (`origin/development` before the run): `2756394d326a7ddc61a7033ab842d0dffa38a94c`. Merged tree equals it for code and tests.
- `origin/development` after the run: `3f2dc796e0d253b0ec39c2f52bad8a0e918f0567` (parallel merges by other sessions). The preregistered rule asks before == after; they differ, but `git diff --stat 2756394d3 3f2dc796e -- intergrax agents applications tests pyproject.toml uv.lock` is empty (docs-only delta), so the probed code and tests are identical at both. A first run at `edea0bf78cf44c6debd7a3cf5b716fca0181c7bf` (also all green, same counts) was superseded by this one because development moved by one test file (`test_ecs_s1_03_admission_vs_execution_outcome.py`) and is not used as evidence.
- Environment: Windows, `uv run pytest`, Python 3.12.11, pytest 8.4.2, one pytest at a time, no `-n`.

## EVD: manifest (run logs in `run/`)
| Probe | Finding | Command (exact text in PREREGISTRATION.md) | Exit | Result | Log sha256 |
|---|---|---|---|---|---|
| P1 | EQOA-A4-026 | pytest fc3_inbound_verifier_fail_closed + interaction_intake_service | 0 | 22 passed (12 + 10), 1 warning | `e0366f1603ce2f70adf3a99d0656603a5e49d0322085a02ef2fd2dab67dfcdc9` |
| P2A | EQOA-A4-031 | `git grep -n -e "if self._context_engine is not None and self._llm_adapter is not None" -e "raise" -- intergrax/runtime/nexus/uaep/uaep_executor.py` | 0 | match at line 373; the `if` block (lines 373-397) has no `else`; only `raise` inside it is a structured-input denial (line 395) | `26ad9c85b167907e7792ceb74b7a728e445f6e862f9d0d749ee1f058d1e36764` |
| P2B | EQOA-A4-031 | pytest mem_xint6 `test_fail_closed_without_context_engine_when_sources_active` + d2r `test_f_d2_10_markers_without_the_relocated_uaep_root_fail_closed` | 0 | 2 passed | `b659a9a8a74d4c4d43169be8685eb8204377b7c2378f87242e62c08380d614cb` |
| P3 | EQOA-A4-037 | pytest od_037_guard + nexus_loop_governance + d1_adversarial_lifecycle | 0 | 31 passed (4 + 5 + 22), 1 warning | `459224c56c3e18539811f905ce4517c2a13142c80bee7c477aaaf88ef71cf703` |
| P4 | EQOA-A3-027 | pytest skill_execution_pinning_wiring_store_precedence | 0 | 9 passed | `c9456b5ed76c46dd5ceb32a8411c4c667314479e5e5caad00b07749fce1bc3c7` |

Per-file counts were taken with a supplementary `pytest --collect-only -q` over the five P1/P3 files (counts above); it ran no tests. P2A output is the transcript of the plain command (one action per call).
