# AFS-W6-04 independent verdict: ROADMAP-REPLAY-X counters and DUP-X closure

Specification: docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md (Stage W6, AFS-W6-04; acceptance: closure counters 0 independently; evidence V-AUD; contract C-AUD; N3 predecessors ROADMAP-REPLAY-X "counter 0, independent" and DUP-X)
Package audited: `docs/project/maintainers/qualification/AFS_W6_04_REPLAY_DUP_AUDIT_PACKAGE.md` (sha256 `e9822eedfa959afb3e4841c276c3fd96b6d42c9b3efd57e483d94087bcb686b9`).

## Verdict summary

| Item | Verdict | Short reason |
| --- | --- | --- |
| ROADMAP-REPLAY-X closure counters at S | **PASS** (all six counters 0, recomputed independently) | Counters, prod-delta disposition and the 160 ROADMAP-REPLAY-X tests are green at S. |
| ROADMAP-REPLAY-X (N3 row) | **CLOSED** | Counter 0 established independently at S (this record); prior B6 verdict at `5a3a0534` superseded for N3 purposes by this re-audit. |
| DUP-X (N3 row) | **CLOSED** | 44 DUP-X tests and the NPSC-4.2 residual gate green at S; findings register has no open gap and no unresolved DUPLICATE/BLOCKER; NPSC-4.2 exclusion record byte-identical since DUP-X acceptance `a7d83925`. |

The RM@499 independence of an AI auditor session is an Operator matter (see the independence statement); within that limit both rows meet N3.

## Independence statement

- Auditor: AI agent session (Claude Code), host session `local_11da1461-1388-444e-977b-5f04f703d652`, CLI session `b6dc6e27-99a2-4f12-8f4d-06c8619b7303`, role `independent-quality-auditor`, started for W6 audits only.
- Distinct from: the planner/orchestrator (session `2507f248-c217-445f-bb9b-cff9fc52ab09`, side-session root `local_c5060c4a-b621-4b84-8571-5809de57e900`), the executor that wrote the package, the implementers of the counters, gates and records, and the B6 auditors of `5a3a0534` / `a7d83925`. This session wrote no audited material and changed nothing except this file.
- Limits: same model family as other campaign sessions; whether this satisfies RM@499 / Q2 is for the Operator. Prior verdicts were read as claims only; counters were recomputed and tests re-run.

## Pins and tree identity

| Item | Value | Check |
| --- | --- | --- |
| Audit pin S | `00234f0a3b38091a05d0b5306fb4cdf1e1110f27` (`origin/development` tip at audit start) | contains `18f8c0f3993c1473d2ff387123200807d3988619` (`merge-base --is-ancestor`, exit 0) |
| G2 | `bcb445293091656b47c22d6589b23398c0c23666` | `git diff --stat bcb44529 S -- intergrax agents applications`: empty |
| FCS | `65f08e048a41fc78ae0e9bc3f969b2e45c50318d` | ancestor of S; product diff FCS..S empty |
| Held paths | `uv run python -m scripts.governance.verify_held_path_freeze --repo-root . --head HEAD` | `FREEZE_HOLD: 0 held path(s) changed since bcb445293..., 0 without a valid exception` |
| ROADMAP-REPLAY-X B6 pin (prior) | `5a3a05347aaea93a8e4086fc90bc08e6d5eeaf92` | ancestor; not reused |
| DUP-X B6 pin (prior) | `a7d83925b375b5f08eb0f175ced2c17fa026bba9` | ancestor; not reused |

## Preregistration

Written to `.tmp/session/audit-w6-04/PREREG.md` at 2026-12-17T15:24:58Z, before any run (sha256 `a7c3c88303a600eec664fc7dbbd462eac522984356a86eeea5a9bd435bd6d320`):

- (E1) product diff `bcb44529..S` over `intergrax agents applications` empty; held-path freeze 0 changed.
- (E2) all six closure counters 0, recomputed via `tests.qualification.roadmap_replay_x._closure_counters.all_counters()`.
- (E3) `tests/qualification/roadmap_replay_x/` and `tests/qualification/dup_x/` green (0 failed, 0 error), no xdist.
- (E4) prod-delta disposition: no undispositioned production path.
- (E5) `DUP_X_FINDINGS_REGISTER.md`: no OPEN finding in scope; NPSC-4.2 exclusion record unchanged since `a7d83925`.
- Decision: counter verdict PASS iff E1 & E2 & E3(roadmap_replay_x) & E4; DUP-X CLOSED iff E1 & E3(dup_x) & E5; any failure gives NOT CLOSED / FAIL with cause; skips judged individually.

## Results at S

### E1: tree identity: met (table above).

### E2: closure counters (recomputed)

Command: `uv run python -c "from tests.qualification.roadmap_replay_x._closure_counters import all_counters; print(all_counters())"` (in the audit worktree at S).

| Counter | Value | Denominator / basis |
| --- | --- | --- |
| reopened_historical_stages | 0 | replay ledger, 26 stage rows |
| unresolved_replay_blockers | 0 | blocker register, 0 rows |
| roadmap_drift | 0 | roadmap vs ledger |
| historical_evidence_invalidated_by_later_changes | 0 | prod-delta disposition |
| unclassified_replay_findings | 0 | 250 ledger rows plus inventories |
| vendor_neutrality_replay_failures | 0 | 7 VBN rows plus EBH-6 register |

Met. Matches the executor's count at `18f8c0f39`.

### E3: tests

Command (one run, Windows, no xdist; a whole-directory invocation is refused by the pytest admission point as a whole-layer run, so the files are listed):

```text
uv run pytest tests/qualification/roadmap_replay_x/test_*.py tests/qualification/dup_x/test_*.py \
  tests/unit/runtime/architecture/test_npsc4_2_residual_compatibility_gate.py \
  -q --basetemp .tmp/pt/audit-w6-04 --junitxml .tmp/session/audit-w6-04/junit.xml -rs
```

Result: **231 passed, 0 failed, 0 errors, 0 skipped**, exit 0, 1817 s (junit `tests="231" failures="0" errors="0" skipped="0"`).

| Area | Files | Tests passed |
| --- | --- | --- |
| `tests/qualification/roadmap_replay_x/` | 7 (`test_ec03_prod_delta_disposition`, `..._b6_r2_reconciliation`, `..._closure_counter_integrity`, `..._mechanical_exit_gates`, `..._repin_window`, `..._row_head_freshness`, `..._scoped_path_net_zero`) | 160 |
| `tests/qualification/dup_x/` | 7 (`..._b4_npsc_orchestration_backend_negative_boundary`, `..._closed_world_integrity`, `..._mechanical_exit_gates`, `..._npsc_boundary_gates`, `..._parent_closure_mechanical_gates`, `..._tools_base_production_import_gate`, `..._wave_b_authority_gates`) | 44 |
| NPSC-4.2 residual compatibility gate | 1 | 27 |

Met for both directories.

### E4: prod-delta disposition

`_prod_delta_disposition`: `scoped_prod_delta_disposition_violations` = `()`, `historical_evidence_invalidation_violations` = `()` over 1585 production paths changed since `a7d83925`. Met.

### E5: DUP-X register and NPSC-4.2 exclusion

| Record | sha256 at S | Observation |
| --- | --- | --- |
| `DUP_X_FINDINGS_REGISTER.md` | `689070f57c305158c79373863a3864951dfed336ee9c3c404a3c54cd108c7543` | open gaps 0; unresolved DUPLICATE/BLOCKER 0; DUPX-GAP-CLASS-D PASS, DUPX-GAP-L3-TIER3-DEDUPE PASS, DUPX-F-COMPAT-R3-FENCE RATIFIED; CAND-01..15 all classified. Changes since `a7d83925` are documentation only (`7ea3194854`, `3a63b25e35`, `994b40380b`: EQO-W4 governance metadata annex). |
| `DUP_X_NPSC_4_2_DUPX_EXCLUSION_RECORD.md` | `7456c48a7e8f980df29fb9b6f4202b8e3f98c0684f7813ceec3c28214b0afbe1` | unchanged since `a7d83925` (`git diff --quiet`). |
| `DUP_X_CLOSURE_MATRIX.md` | `4604324ad9a0df6067e09bc22f30b475f9f5485a03330beadf2fd5e4a20e6112` | |
| `ROADMAP_REPLAY_X_CLOSURE_MATRIX.md` | `b21ebbf738fe7e8e5453d918d5221ff08789861e4560c8aeb4dec1ac6d1920ba` | |

NPSC-4.2 gate drift since `a7d83925` (`test_npsc4_2_residual_compatibility_gate.py`, commits `59d0fe5d7f` 2026-10-30 and `b7b6dce705` #1543 2026-12-11), read in full:

- line-length reformatting only in most hunks;
- allowlist path follows the relocation `intergrax/harness/lab_fastapi.py` to `intergrax/applications/harness/lab_fastapi.py`;
- raw `NexusLoop` import scan widened to the relocated application modules (stricter);
- `_orchestration_backend` scan: the execution owner zone `intergrax/runtime/execution/` is exempt (aligned with DUP-X B4) and the bare-substring match became attribute / accessor / `materialize_host_orchestration_backend(` matches with a separate caller allowlist. Auditor check at S: outside the owner zone exactly one production file contains the substring `_orchestration_backend` without matching the new patterns (`intergrax/applications/_shared/scenario_runtime_baseline.py:61`, an import of module `host_orchestration_backend_spec_builder`, i.e. a false positive of the old pattern). No real access escapes the narrowed gate at S.

Met.

## Decisions

- Counter verdict: E1 & E2 & E3(roadmap_replay_x) & E4 all met: **PASS**. ROADMAP-REPLAY-X row: **CLOSED** (counter 0, independent).
- DUP-X: E1 & E3(dup_x) & E5 all met: **CLOSED**.

## Not run

None required by the preregistration. No heavy, Docker or Operator-mode command belongs to this item.

## DF candidates (ACCEPTANCE FIRST, not fixed here)

- **DFC-W6-04-1 (LOW, gate design):** the NPSC-4.2 `_orchestration_backend` gate was narrowed after DUP-X acceptance (`b7b6dce705`) from a substring match to specific access patterns plus an owner-zone exemption. Effect at S is nil (only a false positive dropped), but a future access by a different spelling (for example `getattr(obj, "_orchestration_" "backend")`) would no longer be caught. Record for review; no action taken.

## Not established by this record

No product defect claim; no change to parent status, FRZ rows, IIAC records or the closure matrices; no stability under repetition (one run) and no mutation testing.
