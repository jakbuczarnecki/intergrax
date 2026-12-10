# ECS-S5-21 (WB07, recovery and durable execution): DES preregistration

Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md`, block ECS-S5-15 .. ECS-S5-26, row ECS-S5-21 (gap class G-DEF: duplicate retry budgets and vocabularies, one owner).
Stage: DES (producer). Findings: EQOA-A2-043, EQOA-A2-049, EQOA-A4-034, EQOA-A4-045 (definitions: `enterprise_quality_oversight/campaign_a/deliverables/ENTERPRISE_CAMPAIGN_B_C_HANDOFF.md`).
This file, `probes.py` and `../_s5_probe_lib.py` are fixed by `PREREGISTRATION.sha256`, which is committed and pushed before any probe of this instance runs. A probe or oracle change after that needs a new, dated amendment with a new hash; the first hash stays in history.

## Probes

Revision rule: probes run once at `origin/development` (fetched immediately before EXE), working tree identical to it except documents under `docs/`.

- Pytest probe `PT21` (one invocation, no xdist):
  `uv run pytest tests/unit/runtime/execution/test_decision_durable_recovery.py tests/unit/runtime/resilience/test_decision_durable_recovery_w3_c4.py tests/unit/runtime/resilience/test_decision_durable_recovery_admission.py tests/qualification/trace_x/test_trace_x_p6_adversarial_bundle.py tests/qualification/trace_x/test_trace_x_p6_restart_resume_directory_prefix.py tests/qualification/harness_01/test_harness_01_gates.py -q --tb=line --junitxml=.tmp/proof/ECS-S5-21/run1/junit.xml`
- Static probe `ST21`: `uv run python docs/project/maintainers/qualification/enterprise_campaign/ECS-S5-21/probes.py .tmp/proof/ECS-S5-21/run1/static_results.json` (read-only; one JSON record per finding).

## Per finding: probe and oracle

| Finding | Probe | Oracle (pass condition and verdict labels) |
|---|---|---|
| EQOA-A2-043 certified surfaces changed after closure, no requalification record | `PT21` (replay of the HARNESS-W4 / durable-recovery gates) plus `ST21.a2_043` (commits on `intergrax/runtime/resilience`, `runtime/execution`, `llm_adapters/__init__.py`, `memory/default_memory_control_plane.py` since `258bbf6a`; search of qualification markdown outside campaign dossiers for a file naming EBH-2E/2G/2H or HARNESS-W4 together with "requalif") | `PT21` exit != 0 for the decision-recovery or harness_01 files: `REGRESSED_AT_REV` (confirmed defect, for COR). Exit 0 and no record file: `CONFIRMED_RECORD_GAP` (evidence deficiency; COR = independent requalification record). Exit 0 and a record file found: `RECORD_PRESENT_PENDING_AUD`. |
| EQOA-A2-049 P6 restart/resume classifier defaults directories to canonical resume | `PT21` files `test_trace_x_p6_restart_resume_directory_prefix.py` and `test_trace_x_p6_adversarial_bundle.py` plus `ST21.a2_049` (classify a synthetic uninventoried module under six resume directory prefixes) | The prefix test or the bundle test fails: `REGRESSED_AT_REV`. All pass and `auto_canonical_prefixes` empty: `REFUTED_FAIL_CLOSED`. All pass and `auto_canonical_prefixes` non-empty: `CONFIRMED_DEFAULT_CANONICAL`. |
| EQOA-A4-034 dormant and duplicate retry-budget mechanisms | `ST21.a4_034` (AST: concrete classes whose name contains `RetryBudget`, excluding Error/Kind/Enum/Protocol/BaseModel; product references outside the defining file) | One mechanism: `REFUTED_SINGLE_MECHANISM`. More than one: `CONFIRMED_MULTIPLE_MECHANISMS`; those with zero product references are listed as dormant. G-DEF: the one-owner choice is a reserved design decision (blocker, not taken here). |
| EQOA-A4-045 artifact reference vocabularies beside DurableArtifactRef without mapping | `ST21.a4_045` (AST: classes named `*ArtifactRef*`/`*ArtifactReference*` in `intergrax/` other than `DurableArtifactRef`; a class is mapped when its module mentions `DurableArtifactRef` or an architecture document names both) | No unmapped class: `REFUTED_ALL_MAPPED`. Otherwise `CONFIRMED_UNMAPPED_VOCABULARIES` with the list (G-DEF: owner decision is a blocker). |

Disposition vocabulary for DIS: `CONFIRMED_DEFECT` (product defect, recorded for COR, not fixed here), `CONFIRMED_EVIDENCE_GAP`, `REFUTED_AT_REV`, `EXACT_BLOCKER` (names missing input and owner). Every disposition cites a manifest entry. AUD, COR, DRV and CLS are pending stubs.

## Amendment 1 (before the valid run)

First EXE attempt (artifacts in `evidence_attempt1/`, run at HEAD `a45aa6ecf`; its preregistration hash is in the version history of `PREREGISTRATION.sha256`): the pytest command ended with exit code 4, "no tests ran", `ERROR: Unknown config option: cache_dir`, because `-p no:cacheprovider` disables the plugin that owns the repository `cache_dir` option. No test was executed and no test oracle was evaluated. The only change of this amendment is the removal of `-p no:cacheprovider` from `PT21`; probes, oracles and `probes.py` are unchanged. The static probe `ST21` ran in the first attempt as well; its attempt-1 output is kept and the amended run repeats it (determinism check). The amended hash is committed and pushed before the amended run.
