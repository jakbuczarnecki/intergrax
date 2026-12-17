# Campaign B omega run set, light part (AFS-W6-01)

Status: PARTIAL evidence record. AFS-W6-01 acceptance is NOT claimed by this record.

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (AFS-W6-01). Legacy refs: PT-B1W, PT-B2W, T-IGX-052-F.

Executed at development `18f8c0f3993c1473d2ff387123200807d3988619` (product tree = G2 `bcb445293091656b47c22d6589b23398c0c23666`; accepted ENT baseline `38db01540ecb797108ae6d9a054f23205f96f675`). Executor: AFS-W6-01 implementer session. Not an independent audit (AFS-W6-02). Status: PARTIAL, not complete.

## Limits (read first)

- No omega preregistration for W00..W35 exists in the repository. The only manifest is the alpha manifest `scripts/qualification/campaign_b_w2_manifest.v1.json` (b1 19 cases R00..R17, b2 9 cases R20..S03; canonical 18+4 / 9+3 slots; classification PARTIAL_DIAGNOSTIC). These runs reuse its commands unchanged; the manifest is not a W00..W35 preregistration, so the run set is NOT complete.
- R04 and R24 reference `.tmp/campaign-b-overlay/probes/*`, which is untracked; the tracked copies `scripts/qualification/campaign_b_w2_alpha/probes/pp_ten.py` and `pp_nt19.py` were run instead (deviation). R04 gave 14 skipped, R24 6 passed and 4 skipped: skips are not certifying passes.
- Each case ran once, each command in its own process, via a scratch driver (`uv run python`, pytest with `--basetemp .tmp/pt/afs-w6-01/`). Logs are under gitignored `.tmp/`; only digests (SHA-256 of combined stdout and stderr) are recorded here.

## Light runs executed

| Case | Contract | Command (manifest) | Exit | Log sha256 (16) | Last line |
|---|---|---|---|---|---|
| R00 | AB-05 | `python scripts/governance/verify_arch_freeze_plan_traceability.py` | 0 | 123e32305dee60f8 |   [INFO] FIND-PROD-REACH-DEFERRED: historical, superseded by |
| R01a | AB-05 | `python scripts/governance/verify_rw_plan_phase_check3.py` | 0 | 3b87354ae3dfefca | CHECK3_STRUCTURE_GREEN=YES |
| R01b | AB-05 | `python scripts/maintenance/check_agent_registry_bypass.py` | 0 | b092d19910990a82 | check_agent_registry_bypass: OK |
| R02 | AB-05 | `python -m pytest tests/unit/governance/test_arch_freeze_plan_traceability.py -q --tb=line` | 0 | 08323d10348b2e3c | 242 passed in 19.41s |
| R03 | AB-06 | `python scripts/governance/arch_freeze_b1_closed_world_inventory.py --report-only --output-dir .tmp/session/w2-` | 0 | a1d438bbb1094043 | {"ok": true, "execution_sha": "18f8c0f3993c1473d2ff387123200 |
| R05 | AB-07 | `python scripts/governance/lint_iiac_closure_regex.py` | 0 | 3a83f73718dc3fea | scanned 12 file(s), 0 match(es) |
| R04 | AB-06 | `python -m pytest .tmp/campaign-b-overlay/probes/pp_ten.py -q --tb=line` | 0 | f34e8bb5ad3142b3 | 14 skipped in 0.22s |
| R09 | AB-09 | `python -m pytest tests/qualification/tenant_x/test_tenant_x_p0_fast.py -q --tb=line` | 0 | c3814a1c566fd607 | 64 passed in 0.64s |
| R11 | AB-09 | `python -m pytest tests/qualification/trace_x/test_trace_x_p0_baseline.py -q --tb=line` | 0 | f956eb5762b789ba | 48 passed in 16.54s |
| R14 | AB-09 | `python -m pytest tests/qualification/state_x/test_state_x_p0_baseline.py -q --tb=line` | 0 | 4ae7417002739e6d | 37 passed in 0.94s |
| R17 | AB-11 | `python scripts/qualification/render_ebh7_f10_normative_matrix.py --check` | 1 | 08f26423ee31e291 | STALE |
| R20 | AB-10 | `python scripts/governance/verify_rw_plan_phase_check3.py` | 0 | 3b87354ae3dfefca | CHECK3_STRUCTURE_GREEN=YES |
| R21 | AB-10 | `python scripts/governance/verify_arch_freeze_plan_traceability.py` | 0 | 123e32305dee60f8 |   [INFO] FIND-PROD-REACH-DEFERRED: historical, superseded by |
| R22 | AB-10 | `python -m pytest tests/qualification/roadmap_replay_x/test_roadmap_replay_x_scoped_path_net_zero.py -q --tb=li` | 0 | 0ada2f5be2fec1d3 | 8 passed in 3.04s |
| R23 | AB-10 | `python scripts/docs/check_docs_domain_pairs.py` | 0 | c1fe55ce7d62d3fb | check_docs_domain_pairs: OK (23 domain pairs; 10 additional  |
| S01 | AB-10 | `python -m pytest tests/unit/architecture/test_ebh_2d_d_application_contract_surface_recertification.py::test_w` | 0 | 55c1c7f57e634a2b | 1 passed in 4.29s |
| S02 | AB-10 | `python -m pytest tests/unit/runtime/architecture/test_harness_w5_typed_observability_transport_gate.py -q --tb` | 0 | fce36b5350e639cc | 9 passed in 0.72s |
| R24 | AB-10 | `python -m pytest .tmp/campaign-b-overlay/probes/pp_nt19.py -q --tb=line` | 0 | 5a373686757d18e4 | 6 passed, 4 skipped in 10.75s |

Result: 17 of 18 exit 0 (R04, R24 with skips). R17 exit 1: `render_ebh7_f10_normative_matrix.py --check` prints STALE (classified DF-035: deferred, blocks W6-11; not repaired).

## Tracked negatives NT-01..16 (AFS-W2-09 registry)

Command: `uv run python -m pytest tests/unit/campaign_b/test_pt_t01_matrix_registry.py tests/unit/campaign_b/test_pt_t01_nt02_posture_contract.py tests/unit/campaign_b/test_pt_t01_tracked_negatives.py -q --tb=line --basetemp .tmp/pt/afs-w6-01/bt-nt`. Result: 3 failed, 115 passed in 957.92 s; log sha256 (16) `a41f00b07c6f883d`. Failures: `tests/unit/compat/langchain/test_wf_campaign_b_tenant_bridge.py` (pytest exit 5, nothing collected), `test_ebh7_ten_e2e_14_backend_switch_preserves_tenant` (exit 1), `test_ebh7_xdm_016_vbn_composition_factory_behavioral` (exit 1). Classified DF-036: deferred, classification FIX/ENV/OUT pending; not repaired.

## Not run (heavy), exact commands

Run each in its own process from a clean worktree at the pinned SHA, in Operator mode (enabled by the Operator in the process environment), with `--basetemp .tmp/pt/afs-w6-01/<case>`:

- B-1: R06, R07, R08 (whole `tests/qualification/tenant_x`), R10, R12, R13, R15 (whole `dup_x`), R16 (whole `trace_x`); commands verbatim from the manifest `b1_cases`.
- B-2: S03 (`tests/qualification/harness_01 -q --maxfail=3`), R25 (tracked copy `scripts/qualification/campaign_b_w2_alpha/scripts/r25_impact12.py`).
- W19 (EBH-7 replay dispatch, AB-13/AR-53), A6-006 semantic run, family sweeps FS-1..FS-6, W20..W35 beyond the mirrors: no runner or preregistration in the repository; a preregistered manifest is needed first.
- Reproducibility at the pinned SHA is covered only for the light rows above.
