# AFS-W2-04 - closed-world register, BND-03B reconciliation, typing measurement

Specification: [`ARCH_FREEZE_DELIVERY_SPECIFICATION.md`](../delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md), task AFS-W2-04. Candidate SHA: `8794fa53195b06127cbecfc4a6ee9abe9002cc7b` (re-measured 2026-12-11; the first measurement at `1cced0ea3` is in the history of this file). This record promotes no FRZ row; the final strict-certify run stays in AFS-G2-01.

Ownership rule: the specification text (AFS-W2-04 Requirements) still reads "closed or assigned to a W3 task". The orchestrator relayed an Operator decision of 2026-12-11 replacing it with "closed or assigned to the proper task of the canonical Delivery Specification, regardless of stage". That line is **not yet published**: the permission system of the implementing session denied the edit. The assignments below follow the relayed rule and take effect for the acceptance of this task only when the line is published. No closure deadline, G2 criterion or final acceptance criterion changes.

## 1. Closed-world strict-certify

Command: `uv run python scripts/governance/arch_freeze_b1_closed_world_inventory.py --strict-certify --output-dir .tmp/session/w2-04/b1` - exit code `0`.

| Field | Value |
|---|---|
| `strict_pass` / `strict_fail_reasons` | `true` / `[]` |
| `closed_world_gates_pass` (CW-01..CW-10) | `true` |
| `mandatory_undisposed_count` / `mandatory_disposition_count` | `0` / `20` |
| `unresolved_import_pairs` / `unresolved_mandatory_pairs` / `unknown_modules` | `0` / `0` / `0` |
| `extractor_unknown_nodes` | `17`, all carrying a disposition |
| `module_count` / `universe_paths` | `9315` / `8812` |
| `PRODUCTION_EFFECTIVE` / `PRODUCTION_ELIGIBLE_UNVERIFIED` / `LAB_ONLY` | `12` / `8629` / `674` |
| `inventory_digest` | `bbd5ad8c537e629325cf501787700f845db8952a85c89941a3a8ea49ebdcc2da` |

## 2. Boundary closure

| Check (`uv run python scripts/maintenance/<script>`) | Result |
|---|---|
| `check_intergrax_no_applications_imports.py` | exit 0 |
| `check_agents_no_tier3_imports.py` | exit 0 |
| `check_agents_vendor_imports.py` | OK |
| `check_agent_registry_bypass.py` | OK |
| `check_integration_vendor_imports.py` | OK |
| `check_seam_ledger.py` | OK |
| `check_closed_world_tier_gate.py` (CW-11, CW-12) | **exit 1: 44 CW-11 findings**; CW-12 passes |

The 44 findings are `FORBIDDEN_TIER_IMPORT` edges into `intergrax.applications` (a declared Tier-3 package, `intergrax/applications/README.md` line 3), none from `intergrax/runtime`:

| Source | Findings |
|---|---|
| `intergrax/harness` | 16 |
| `intergrax/scaffold` | 15 |
| `intergrax/cli` | 10 |
| `intergrax/debug/router.py` | 2 |
| `intergrax/agent_distribution/sqlite_stores.py` | 1 |

Transitive import closure of those edges (T-AF2-BND-CLOSURE, input of PT-WA): 15 source modules, 30 directly imported `intergrax.applications` modules, **257** modules reachable inside `intergrax.applications` (static import edges of the closed-world inventory; names resolved to module files). Reproduce from the repository root with `PYTHONPATH=. uv run python <file>`:

```python
import os, subprocess
from testing_support.change_safety.discovery.closed_world import (
    build_closed_world_inventory, build_tier_enforcement_report)

def module_of(name):
    parts = name.split(".")
    while parts:
        base = "/".join(parts)
        if os.path.isfile(base + ".py") or os.path.isfile(base + "/__init__.py"):
            return ".".join(parts)
        parts.pop()
    return name

head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
inventory = build_closed_world_inventory(source_commit_sha=head, use_cache=False)
findings = build_tier_enforcement_report(inventory).findings
targets = {module_of(f.detail.rsplit(" -> ", 1)[1]) for f in findings}
graph = {}
for edge in inventory.edges:
    source = edge.source_id.split(":", 1)[-1]
    target = str(edge.target_id).split(":", 1)[-1]
    if source.startswith("intergrax.applications") and target.startswith("intergrax.applications"):
        graph.setdefault(module_of(source), set()).add(module_of(target))
closure, stack = set(), list(targets)
while stack:
    node = stack.pop()
    if node not in closure:
        closure.add(node)
        stack.extend(graph.get(node, ()))
print(len(findings), len({f.location for f in findings}), len(targets), len(closure))
```

Assignment: **AFS-W3-01** (its scope is the BND inversion, DP-13, and the boundary gates, DP-22). The closed-world gate belongs to the AFS-W3G-09 set, so AFS-G2-01 ("PT-G01 gates green") cannot pass while it is red. Open conflict between two records, to be settled by the orchestrator: [`AFS_W3_01_02_10_RED_AT_PREFIX_RECORD.md`](./AFS_W3_01_02_10_RED_AT_PREFIX_RECORD.md) treats `intergrax.applications` as a Tier-1 composition package that `cli`, `harness` and `debug` import by design; [`AFS_W3G_09B_CW11_LIVE_TREE_RECORD.md`](./AFS_W3G_09B_CW11_LIVE_TREE_RECORD.md) and the tier rules treat it as Tier-3 and leave the 44 imports OPEN.

## 3. Closed-world gap register

Source: [`ARCH_FREEZE_CLOSED_WORLD_GAP_REGISTER.md`](./ARCH_FREEZE_CLOSED_WORLD_GAP_REGISTER.md). It is parsed by `verify_arch_freeze_plan_traceability.py` and its rows are point-in-time records, so no row is edited; the dispositions live here. Every row is CLOSED or ASSIGNED to a task; rows without a disposition: 0. CLOSED means the code, gate or document finding is resolved in the tree. ASSIGNED and CLOSED are no FRZ promotion: each register row still closes only by independent acceptance at the FREEZE SHA, and that deadline is unchanged.

### 3a. Wave-1 rows

| Rows | Disposition |
|---|---|
| FIND-PRECHECKLIST-HEAD .. FIND-B1-SHA-PAYLOAD (11) | CLOSED: disposition recorded in the register; strict-certify green (section 1) |
| FIND-CW-EXTRACTOR-UNKNOWNS, FIND-CW-UNRESOLVED-IMPORTS | CLOSED: `mandatory_undisposed_count=0`, `unresolved_mandatory_pairs=0` |
| FIND-BND03-DEBT-STALE | CLOSED: section 4 |
| FIND-DEBT-REG | ASSIGNED AFS-W3-14 (DEBT-04, REG-09), with AFS-W2-03 and FIND-AF2-15 |
| FIND-VBN-PARTIAL | ASSIGNED AFS-W7-04 (section 3c) |
| FIND-FORMAL-B6, FIND-ACCEPTED-BASELINE | CLOSED per the register currency note; status owner: roadmap |
| FIND-PATHB-LIVE, FIND-PROD-REACH-DEFERRED | CLOSED: INFO rows, historical |

### 3b. FIND-AF2-01..23

| Row | Disposition |
|---|---|
| -01 runtime to applications imports | CLOSED for `intergrax/runtime` (no CW-11 finding there). The 44 remaining Tier-0 imports of the same class are ASSIGNED AFS-W3-01 (section 2) |
| -02 agents imports (DP-14) | CLOSED (code): section 2 scripts green |
| -05 Regression gate red at HEAD | ASSIGNED AFS-W3-22, and the AFS-G2-01 candidate run |
| -09 tenant | ASSIGNED AFS-W3-18 |
| -10 supply chain | ASSIGNED AFS-W3-13 |
| -11 trust boundary | ASSIGNED AFS-W3-12 |
| -12 runtime and recovery | ASSIGNED AFS-W3-10, AFS-W3-11 |
| -13 dormant capability contract marks | ASSIGNED AFS-W3-14, AFS-W3G-05; final manifests AFS-W5-08 |
| -14 claimed missing features (DS-EXC) | ASSIGNED AFS-W3-23 (residual decision OD-AF-10), scope decision AFS-W2-12 |
| -15 DEBT-04/05 partial and deferred rows | ASSIGNED AFS-W3-14, AFS-W2-03, AFS-W3-10..13 |
| -16 known-red classes | ASSIGNED AFS-W2-05, AFS-W3-22 |
| -19 workflow source probe | CLOSED (FALSE), per the register |
| -21 single plan | CLOSED, per the register (OD-AF-00) |
| -22 TYP-02..05 feasibility | CLOSED for the measurement (section 5); reduction work AFS-W3-16, AFS-W3-17 |
| -23 CODE_FIX findings without negative tests | CLOSED at plan-naming level: `verify_rw_plan_phase_check3.py` reports `NAMED_NEGATIVE_TESTS=39/39`; named test files marked `state: new` are created by their W3 tasks |
| -03, -04, -06, -07, -08, -17, -18, -20 | section 3c |

### 3c. The nine findings without a W3 task

| Finding | State in the tree at the candidate SHA | Owner task and why | Supporting tasks |
|---|---|---|---|
| FIND-VBN-PARTIAL | [VBN dossier](./ARCH_FREEZE_VBN_FREEZE_SHA_DOSSIER.md) is a W2 DRAFT, not independently accepted | **AFS-W7-04**: it is the independent acceptance of VBN 2.1-2.7 that the register names as the closing condition (PT-VBN) | AFS-W5-10 (final dossier) |
| -03 RM@499 independence | RM@499 entry recorded OPEN; predecessors lack independent closure | **AFS-W7-22**: its acceptance is the L499 check | AFS-W2-01 (entry record), AFS-W6-03/04/06/11 (predecessor evidence, N3) |
| -04 required checks on `development` | No GitHub-required check on `development` (ruleset 26771061: deletion, non-fast-forward), by decision AF-SPEC-C3; merge policy `required_checks` are `ci-smoke` and `boundary-gates`; no negative or positive trial recorded here | **AFS-W4E-01**: it delivers and trials the enforcement on `development` | AFS-W2-10, AFS-W4E-03, AFS-W4E-04 |
| -06 historical PASS replay | 116 PASS rows (traceability validator); no current replay | **AFS-W7-05**: its goal is to re-accept previously PASS rows at M3 | AFS-W6-04..07, AFS-W7-06..21 (families outside its scope) |
| -07 checklist vocabulary | 8 off-vocabulary labels remain: FRZ-EVOL-01, -06..-10, FRZ-FRZ-11, FRZ-AUD-10 | **AFS-W7-05**: label normalization (OD-AF-08) is its requirement, after the row verdict | AFS-W5-04 (checklist A/B split and stale line) |
| -08 package consistency, validator hard-codes | Validator amendment (#628, #653, #1025) and SSOT-RECONCILE-B (#627) landed; `verify_arch_freeze_plan_traceability.py` passes with the matrix cross-check enabled | **AFS-W2-06**: T-AF2-VALIDATOR-AMEND, the condition the row names | AFS-W2-01 (SSOT reconciliation) |
| -17 C10/C15 limits (DIST-SCALE-X) | Limits stated in the VBN dossier annex, question Q8 (draft); DP-62 keeps the freeze | **AFS-W5-10**: finalizes that annex (T-AF2-VBN-DOSSIER) | AFS-W6-03 (PT-Q09), AFS-W7-04 |
| -18 ACT-N11 fragility | Structural: a product-path change after the audited SHA voids the activation; known red KR-08; OD-AF-12 open | **AFS-W4-02**: the RB-2 activation rebinds IIAC to G2, after which held paths do not change | AFS-G2-01 (expected-red set), AFS-W3-22 (KR-08 record) |
| -20 freeze manifests | `arch_freeze_program/manifests/` holds drafts only; the drift gate reports INACTIVE until G2 | **AFS-W5-08**: it produces the final manifests (N8) | AFS-W3G-05 (drift gate) |

No `Depends` field changes: an assignment adds no task dependency.

## 4. BND-03 / HIST-F-BND-03B reconciliation (DP-21)

- HIST-F-BND-03B claimed Tier-0 dynamic imports of Tier-3 product manifests in `intergrax/applications/_shared/product_manifest_registry.py`. The module has static imports only and a `register_product_manifest` / `iter_product_manifests` registry that Tier-3 catalog wiring fills (`applications/shipped_product_manifest_catalog.py`, commit `01b3e1961`).
- Evidence: `tests/unit/architecture/test_bnd03b_product_manifest_registry_gate.py` green; the L2-BND reconciliation is in [`ARCH_FREEZE_B2_BND03_EVIDENCE_RECONCILIATION.md`](./ARCH_FREEZE_B2_BND03_EVIDENCE_RECONCILIATION.md).
- Disposition: HIST-F-BND-03B is remediated in code and reconciled. FRZ-BND-03 stays OPEN until independent PASS at the freeze SHA (AFS-W7-08); AFS-W3-01 owns the remaining reverse-dependency work.

## 5. Typing measurement baseline (TYP-02/04/05, OD-AF-11)

- Baseline JSON: `governance/qualification/typ_ratchet_baseline.v1.json` (Operator choice P-1b recorded in `baseline_metadata`; its note still reads "counts await Operator confirmation" under Q-TYP05-02).
- Consumer: `uv run python scripts/maintenance/check_frozen_contract_typ_ratchet.py` - `TYP_RATCHET_PASS`; measurers `measure_frozen_contract_typ.py --json` (792 files) and `measure_frozen_contract_typ05.py --json`.
- Referenced by AFS-W3-16 and AFS-W3-17.

| Metric | Measured | Baseline ceiling |
|---|---|---|
| any | 138 | 138 |
| object | 352 | 358 |
| getattr | 0 | 13 |
| hasattr / setattr | 3 / 0 | 3 / 0 |
| string_keyed_dispatch_tables | 24 | 24 |
| string_key_subscripts / getattr_string_key / dispatch_hint_tokens | 364 / 0 / 178 | 364 / 12 / 178 |

Tightening the looser ceilings is the baseline refresh of AFS-W3-17.

## 6. Status against AFS-W2-04

| Criterion | State |
|---|---|
| Requirement: every closed-world gap closed or assigned to a W3 task (published text) | NOT MET: nine findings are owned by non-W3 tasks (section 3c). Every gap does have a closure or an owner, so it is met once the relayed wording is published |
| Requirement: BND-03 evidence reconciled | MET (section 4) |
| Requirement: typing baseline emitted and consumed | MET (section 5) |
| Acceptance: `strict-certify` exit 0 at the candidate SHA | MET at `8794fa531` (section 1); final run in AFS-G2-01 |
| Acceptance: typing baseline present and referenced by AFS-W3-16/17 | MET |
| Result: closed-world register with 0 open in scope | NOT MET as register status: assigned rows stay OPEN until their owner task and independent acceptance; 44 CW-11 findings are open |

## 7. Repository settings after AF-SPEC-C3

Read through the repository settings API on 2026-12-11: 'Protect development' (26771061) has deletion and non-fast-forward rules, no required check, no bypass actor; 'Protect main' (20844442) has deletion, non-fast-forward, pull request, required checks `ci-smoke`, `governance-fast`, `governance-policy-pin`, no bypass actor. The AFS-W2-10 settings are therefore already in place.

One repository-owner action remains, in AFS-W4E-03 (after FCS): ruleset 'Protect main' (20844442), rule "Require status checks to pass", add the check `boundary-gates` (source GitHub Actions) once it has reported a result on a pull request targeting `main`. Reason: `boundary-gates` is a merge-policy required check that `main` does not yet require, and N10 / FRZ-AUD-10 are not LIVE without it. No setting on `development` changes.
