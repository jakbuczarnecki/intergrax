# M3 pin determination at candidate `af686cd497` (AFS-W6-11 / AFS-W6-12, AFS-W6-12-P405, g9 round)

Specification: docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md

**Ruling: M3 PINNED (delegate-pinned). M3 = FREEZE_CERTIFICATION_SHA = IMPLEMENTATION_SHA = TEST_EXECUTION_SHA = `af686cd497310f2133eae49caac86428a2a77546`** (= FCS, tree `ab4d80ba897605c28c0705997bbfeabf539a9310`) for G2 `4d605cc0ce7ed1a469ee4b9a42441a91e411d999`, pinned by the delegate under OD-AF-51 (section 1.8a rule 3), not ratified by the Operator (AFS-W6-12-P407). The pin is void if a held path or a path outside the EBH-7 identity allowlist changes after M3. It does not cover ENTRY, admission, CLOSED, any PASS of an FRZ row or any qualification status. The first determination (AFS-W6-12-P405, PENDING) is kept below as history.

Delegate: an `igx-implementer` sub-agent. I did not prepare the candidate, run the B6 audit or produce the pinned product work; I transcribed OD-AF-107, which this ruling relies on. Producers: the implementers of G2 and of the candidate preparation (AFS-W6-11-P400). Auditor: independent B6 (AFS-W6-11-P402, AI auditor; independence OD-AF-106). Judged at `development` `3386e0b2376968380679702f544fc18005f35b69`. R = `24831cb8d05be44ae176e6b7445c55ebad2aa9da`.

## Conditions (second determination)

| Condition | State | Basis (re-checked for this ruling unless stated) |
| --- | --- | --- |
| Product tree of M3 equals G2 outside `docs/` | MET | `git diff --name-only` outside `docs/`: G2 to M3, G2 to R and G2 to the judged head empty; ancestry G2, R, M3, head confirmed |
| Independent B6 PASS | MET (carried, not re-audited) | [B6 verdict record](../EBH_7_B6_G9_VERDICT_RECORD.md): run 52577791260 at replay head `5f0d22e11123658c1ed5bfa8634005c03097227d`, limits as stated there |
| F10 `--check` and `test_b6_f10_*` green | MET | `render_ebh7_f10_normative_matrix --check`: IN SYNC; corrective gate file with the two register test files: green (run below) |
| EDER ready | MET | `eder_freeze_counters --check`: exit 0, 1073 rows, partial 0, `freeze_ready: true` |
| Executable identity M3 to head | MET | `executable_identity_violations(af686cd4, 3386e0b2)`: empty |
| Held paths and manifest drift | MET | held-path freeze: FREEZE_HOLD, 0 changed since G2; `check_arch_freeze_manifest_drift.py check --root .`: OK |
| Register: no open FIX row, no EXPECTED-RED-UNTIL row | MET as worded in the register | 57 rows, unchanged; KR-31 reads `FIXED` although its three nodes are red (class OUT by OD-AF-107) |
| I-8: every red at M3 classified, ENV or OUT only | MET | the four nodes of the first determination are class OUT by [OD-AF-107](operator_decisions/OD-AF-107-FOUR-NODES-OUT-UNTIL-CLOSED-M3-AF686CD4-2026-12-29.md); the 19 `pdc_x/d3` nodes are shown ENV below |
| M3 is an ancestor of `development` (AFS-W6-12) | MET | `git merge-base --is-ancestor` exit 0 |

Local targeted runs of this ruling (Windows, not CI):

- `test_ebh_7_b6_f10_f11_corrective_gates.py`, `test_known_red_classification.py` and `test_known_red_register_twins.py`, run on the judged head before this record was written: 22 passed.
- `tests/unit/docs`, `test_pfp_post_freeze_policy_gate.py` and `test_check_arch_freeze_manifest_drift.py`, run on `d20228cc89`, the commit that writes the decision, register, ladder and pin rows: 562 passed, 0 skipped, 0 failed. The commit that adds this list changes this record only.
- `arch_freeze_ladder_check --require G2,R,FCS,M3`, manifest drift and `executable_identity_violations(af686cd4, d20228cc89)`: no violations.

## Known-red at M3

Class OUT by OD-AF-107, this record being their record of class for M3 until CLOSED:

- `tests/qualification/pdc_x/xd/test_xd_12_evol_ent_audit.py::test_xd12_every_pdc_touched_product_module_maps_to_a_domain_check`
- `tests/qualification/pdc_x/p6_impact/test_p6_impact_map_coverage.py::test_every_pdc_touched_product_module_maps_to_at_least_one_check`
- `tests/qualification/pdc_x/p6_impact/test_p6_impact_tier3_root_rule.py::test_synthetic_mcp_rc_range_leaves_no_pdc_touched_product_module_unmapped`
- `tests/qualification/prod_q/test_prod_q_r1_r7_q_od_r2_03_single_node_production_profile_v1_gate.py::test_od_r2_03_profile_02_ext4_probe_not_target_verified_off_linux`

No record cites KR-31 as current green. Other classes are the rows of `known_red_register.v1.json`.

Cause ENV (register row KR-21): the 19 `pdc_x/d3` nodes listed in section 2 of the [T4 addendum](AFS_W7_05_T4_RED_SET_ADDENDUM.md). They were run, not carried: at a tree equal to M3 outside `docs/`, `uv run --frozen --extra llm-anthropic --extra llm-mistral --extra llm-gemini --extra llm-cohere-native pytest tests/qualification/pdc_x/d3` exited 0 with 282 tests, 270 passed, 12 skipped, 0 failed, 0 errors; all 19 nodes passed. The skips are not among the 19 (missing `langchain_core` and `llm-langchain-ollama`, and one collection skip). Local Windows run; logs `.tmp/proof/m3-g9/` (session artifacts, not committed).

## Limits (second determination)

- No full CI, no dispatch, no broad run. The red set of the whole repository at M3 was not measured; "unclassified 0" covers the register, the four nodes above and the runs cited.
- The 13 PROVEN-ENV rows carry proofs at earlier SHAs; only the 19 nodes of KR-21 above were re-shown. None of those rows is counted as an expected red by a run cited here. OD-AF-82 point 10 is bound to T4 and is not relied on; the register's `m3_rule_proposed` is labelled proposed and is not applied as a condition. This is the delegate's reading, not ratified (DF-266).
- The L3 run, the B6 audit, the FCS portfolio and the FCS limitations (DF-262, DF-263) were not re-audited.
- The chat transcripts behind OD-AF-106 and OD-AF-107 are not in git.
- EVIDENCE_PUBLICATION_SHA, AUDIT_EXECUTION_SHA and CERTIFICATION_PUBLICATION_SHA are not changed (DF-260). The known-red register and its gate test are not changed (after CLOSED, OD-AF-107).

## First determination (AFS-W6-12-P405), history

**Ruling: M3 PENDING. No pin.** One condition is not met: invariant I-8 (every red at M3 is classified, unclassified = 0). No ladder row, no AFS-W6-12 decision row and no FREEZE_CERTIFICATION or TEST_EXECUTION value is written. The B6 verdict PASS is unchanged.

Delegate: a sub-agent under OD-AF-51 (section 1.8a rule 3). I did not prepare the candidate, run the B6 audit or produce the pinned product work. Judged at `development` `b5f1a18b69c8bda71e7cc22ad43940522ab679d4`.

M3 candidate = FCS = `af686cd497310f2133eae49caac86428a2a77546`; G2 = `4d605cc0ce7ed1a469ee4b9a42441a91e411d999`; R = `24831cb8d05be44ae176e6b7445c55ebad2aa9da`.

### Conditions

| Condition | State | Basis (this determination) |
| --- | --- | --- |
| Product tree of M3 equals G2 outside `docs/` | MET | `git diff --name-only` G2 to M3 excluding `docs/`: empty; G2 to R: empty; ancestry G2, R, candidate, `HEAD` confirmed |
| Independent B6 PASS | MET | [B6 verdict record](../EBH_7_B6_G9_VERDICT_RECORD.md), run 52577791260, limits as stated there (not re-audited) |
| F10 `--check` and `test_b6_f10_*` green (OD-AF-104, KR-09) | MET | `render_ebh7_f10_normative_matrix.py --check`: IN SYNC; `test_ebh_7_b6_f10_f11_corrective_gates.py` with the two register test files: 22 passed |
| EDER ready | MET | `eder_freeze_counters.py --check`: exit 0, 1073 rows, partial 0, `freeze_ready: true` |
| Executable identity M3 to `HEAD` | MET | `executable_identity_violations(af686cd4, b5f1a18b)`: empty |
| Manifest drift | MET | `check_arch_freeze_manifest_drift.py check --root .`: OK |
| Register: no open FIX row, no EXPECTED-RED-UNTIL row | MET as worded in the register | 57 rows: 38 FIX with status FIXED, 13 PROVEN-ENV, 6 of class OUT |
| I-8: every red at M3 classified | **NOT MET** | next section |

### The gap

1. **`prod_q` ext4 probe node, no class at this SHA.** `tests/qualification/prod_q/test_prod_q_r1_r7_q_od_r2_03_single_node_production_profile_v1_gate.py::test_od_r2_03_profile_02_ext4_probe_not_target_verified_off_linux` asserts `applicable is False`; `probe_linux_ext4_mount_for_path` returns `applicable=False` only when `sys.platform != "linux"`. The test and the probe are unchanged from T4 `277d417a70`, so the node is red on Linux (reading of the code; no Linux run was made). Its only class, OUT by [OD-AF-83](operator_decisions/OD-AF-83-PRODQ-EXT4-PROBE-OUT-2026-12-26.md), is limited to T4 ("At T4 only"). No register row covers the node.
2. **Three `pdc_x` impact-map nodes (KR-31), red while the register reads FIXED.** Measured at `b5f1a18b` (identical to the candidate outside `docs/`): 3 failed, 46 product modules map to no check. [OD-AF-79](operator_decisions/OD-AF-79-PDC-X-IMPACT-MAP-OUT-2026-12-26.md) classes these nodes OUT and defers the map until after CLOSED; its question was put at T4 and it decides no SHA. The permission to hold that class outside the register while row KR-31 stays `FIXED` is [OD-AF-81](operator_decisions/OD-AF-81-T4-RED-SET-RECORD-FORM-2026-12-26.md), limited to "these three nodes at T4". No red-set record exists for this candidate.

Why the delegate does not close the gap: class OUT needs a cited Operator decision (register gate); OD-AF-83 and OD-AF-81 name T4 and are not extended by inference (I-9). Section 1.8a rule 2 carries evidence, not the scope of a decision. KR-31 is not cited here as current green.

**KR-09 recurrence note.** Not a blocker: the reds it records are green at this candidate (table above). The row stays FIX / FIXED.

### One Operator question

For M3 = `af686cd497310f2133eae49caac86428a2a77546`: do you class as OUT, until CLOSED, the four nodes above (the three `pdc_x` impact-map nodes of OD-AF-79 and the `prod_q` ext4 probe node of OD-AF-83), with the M3 pin record as their record of class and the register and its gate test corrected after CLOSED (DF-235)?

- **A, yes (recommended).** A delegate records the decision and pins M3 at this candidate. No new candidate, L3 run or B6 audit, as long as only allowlisted records change.
- **B, no.** Repair the tests or the map, or correct the register and its gate test now: a new candidate, a new L3 replay (needs consent) and a new B6 audit. Completing the map also changes `intergrax/` and therefore G2.

### Limits

- No full CI, no dispatch, no broad run. The red set of the whole repository at this candidate was not measured.
- The 19 `pdc_x/d3` nodes shown ENV at T4 (green with the four provider extras, [T4 addendum](AFS_W7_05_T4_RED_SET_ADDENDUM.md) group B) were not re-measured or re-shown at this candidate. The follow-up pin record must either show them or record the equivalence.
- The host-setup reds of the FCS local runs ([FCS record](AFS_W4_04_FCS_G9_RECORD.md), DF-262, DF-263) are not counted as standing reds: the same files had a later green run at `af686cd4`. The mechanism of the three `test_w402_01` failures is still not established.
- This record declares no M3, ENTRY, admission, CLOSED, PASS of any FRZ row or qualification status.
