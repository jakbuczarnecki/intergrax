# PLAN T-IGX-051-F — T-AF2-RW-GATES

**Evidence pin:** `fc2ccb73dea161156d067019548f88e08f033fd9`. **Presence audit:** `.tmp/session/arch-freeze/execution/AF-20C/gate_presence.md` (untracked session file, may be unavailable; the table in section 1 is the authoritative copy).

**Status:** parts of this node are already landed on `development` under earlier commits (section 8); signing this digest does not approve them. Signature and lifecycle state are recorded in the ticket, not in this file.

**MEP allocation (quote):**

| Field | Value |
|---|---|
| Node | T-AF2-RW-GATES |
| Wave | W3 |
| Predecessors | SCOPE, PT-WA |
| Ticket | T-IGX-051-F |
| Sensitivity | PROD + NONPRODUCT |
| Scope text | `scripts/gates`, scenario contract, event payloads, eval digests, NOT_COMPOSED gates; EX-D5-03, EX-L-01/11/13, EX-D3-04, D1-R015, D5-R002, D6-R015 |

**Acceptance (MEP § remediation matrix, row T-AF2-RW-GATES):** gate bound to stage plus ticket; one canonical signature; schema reconciled; digest enforced; non-composition gates — *an unrelated ticket gets DENIED; composing a NOT_COMPOSED feature raises*.

**Owner role (Delivery DevOS):** `implementer` (`governance/agent-control-plane/role_registry.yaml`).

## 1. Gap inventory @ pin (cited, no re-audit)

| Capability | State @ pin | Source |
|---|---|---|
| Stage + ticket promotion gating | PRESENT | `gate_presence.md` §1 |
| Canonical scenario `get_steps` | ABSENT | `gate_presence.md` §2 |
| `RuntimeEvent` schema | PRESENT | `gate_presence.md` §3 |
| Eval digest | PRESENT | `gate_presence.md` §4 |
| NOT_COMPOSED executable raise path | ABSENT (pass-through only) | `gate_presence.md` §5 |

## 2. Design rules

1. Gates fail closed; no silent pass-through for NOT_COMPOSED features covered by this node.
2. Promotion authorization remains bound to governance ticket `Approved:` line (existing MVP promotion gate pattern).
3. Any edit under `intergrax/contracts/**` is minimized; prefer gate scripts and runtime wiring. Contract edits trigger OD-AF-11 wave-packet check on merge.
4. No claim of FRZ closure, stage certification, or G6 PASS in this plan.

## 3. Write set (exact paths — firm unless marked conditional)

Paths align with MEP T-AF2-RW-GATES scope string and gap inventory. Conditional rows activate only if the implementer discovers an unavoidable contract edit (amendment, not silent scope creep).

### 3a. Gate scripts and maintenance (firm)

| Path | Intent |
|---|---|
| `scripts/gates/check_mvp_promotion_gates.py` | Harden stage-plus-ticket binding; unrelated ticket → DENIED |
| `scripts/gates/check_agent_promotion_eval_gate.py` | Keep promotion eval path; extend assertions per plan step |
| `scripts/gates/check_not_composed_reachability.py` | **New** — NOT_COMPOSED composition → raise / gate FAIL |
| `scripts/gates/check_eval_digest_enforcement.py` | **New or extend** — corrupted digest/signature → DENIED |

### 3b. Contracts and runtime surfaces (firm / conditional)

| Path | Intent | Firm? |
|---|---|---|
| `intergrax/contracts/evaluation_contracts.py` | Canonical eval scenario `get_steps(context)` signature (EX-D3-04) | firm |
| `intergrax/contracts/runtime_event.py` | Schema version / payload reconciliation with consumers | firm |
| `intergrax/runtime/events/payloads/canonical.py` | Payload canonicalization per EX-L-13 / event drift tests | firm |
| `intergrax/runtime/observability/qualification_runtime_trace.py` | Align trace emission with reconciled schema | firm |
| `intergrax/applications/_shared/deploy_activate_pipeline.py` | Replace NOT_COMPOSED pass-through with fail-closed path where gate requires | conditional — only if reachability test cannot be satisfied gate-only |

### 3c. Tests (firm, new unless noted)

| Path | Marker / name |
|---|---|
| `tests/unit/architecture/test_rw_gates_promotion_unrelated_ticket_denied.py` | `NT-RW-GATES-PROMO-DENY` |
| `tests/unit/architecture/test_rw_gates_eval_digest_denied.py` | `NT-RW-GATES-DIGEST-DENY` |
| `tests/unit/architecture/test_rw_gates_not_composed_raises.py` | `NT-RW-GATES-NC-RAISE` |
| `tests/unit/architecture/test_rw_gates_partial_inventory.py` | `NT-DEBT-04-1` (PARTIAL register inventory; not eval-digest guard) |
| `tests/unit/architecture/test_rw_gates_gate_completeness.py` | **New** — `NT-REG-09-1` (completeness of the banned-import list) |
| `tests/unit/multimedia/test_rw_runtime_no_vendor_sdk_outside_providers.py` | `NT-REG-09-2`; run only, not edited |
| Existing tests under `tests/unit/runtime/observability/test_qualification_runtime_observability_o*.py` | regression only (edited only if schema reconciliation requires) |

### 3d. Explicitly out of write set

`pyproject.toml`, `uv.lock`, bulk `intergrax/contracts/**` edits unrelated to the three gates capabilities, `.github/`, docs trees, agents/applications product refactors outside paths above.

## 4. Negative tests (required)

| Id | Behavior | Expected |
|---|---|---|
| `NT-RW-GATES-PROMO-DENY` | Promotion evidence cites ticket without valid `Approved:` or wrong stage pairing | Gate / evaluator returns **DENIED**; no promotion |
| `NT-RW-GATES-DIGEST-DENY` | Eval run with corrupted `inputs_digest`, `result_digest`, or comparison digest | `EvalDigestMismatchError` or gate **DENIED** |
| `NT-RW-GATES-NC-RAISE` | Exercise the revision trust admission capability in state `RevisionTrustAdmissionState.NOT_COMPOSED` with `require_composed_trust_admission=True` (`intergrax/applications/_shared/deploy_activate_pipeline.py`); control: enforcement off | **Raises** `RevisionTrustAdmissionNotComposedError`; no silent pass-through (baseline: section 1, last row) |
| `NT-REG-09-1` `test_nt_reg_09_1_removing_a_banned_entry_fails_completeness` | The new file declares the required banned SDK set (`ollama`) and compares it with the banned set `{_SDK}` read from the NT-REG-09-2 module; the same check is applied to that set without `ollama` (empty) | Completeness check **fails** for the reduced set |
| `NT-REG-09-1c` `test_nt_reg_09_1c_current_banned_list_is_complete` | The unchanged banned set | Passes (control) |
| `NT-REG-09-2` `test_no_module_outside_the_provider_package_imports_the_ollama_sdk` | Scan of `intergrax/` outside the provider package and of `agents/` | A banned import **fails** the scan |
| `NT-DEBT-04-1` (`test_rw_gates_partial_inventory.py`, `test_nt_debt_04_1_*`) | PARTIAL rows of Table B against section 13 of the PDC debt register | Passes only for 13 rows with non-empty `EXCEPTION_ID`, `ARCH_FREEZE_IMPACT`, `REMEDIATION` and `OWNER`, a valid and unique id, one owner per id and ids equal to those of section 13; an added row fails the count and identity checks |

## 5. Overlaps (record only)

- Semantic overlap with `T-IGX-051-N` (RES-AB-3 NOT_COMPOSED, `production_validation.py` glob) — merge order per RW-PLAN: either order, second rebases (`PLAN_T-IGX-051-N.md` §9).
- Lane 4 serialization: after PT-WA / PT-WB; parallel with PT-FC3, PT-WE per MEP W3 table.

## 6. Red-first record and procedure

| Row | Node | Red-first position |
|---|---|---|
| FRZ-REG-09 | `NT-REG-09-2` | `RED_AT_PREFIX` at `754ee000675d71c1734656702beb0aef8ba58fd8` (`RED_FIRST_V5_RESULT.json#FRZ-REG-09`): `assert offenders == []` fails |
| FRZ-REG-09 | `NT-REG-09-1` | No red-first claim: the completeness check did not exist, so a prefix red would only be the absence of the file. Its negative input is the reduced list inside the test |
| FRZ-DEBT-04 | `NT-DEBT-04-1` | No red-first claim; the row stays `EVIDENCE_MISSING`. `NT-DEBT-04-2` (`test_rw_gates_eval_digest_denied.py::test_nt_debt_04_enforce_eval_run_digest_guard`) tests the digest guard only |

Prefix procedure for `NT-REG-09-2`: a detached worktree (per `/igx-worktree`) at `754ee000675d71c1734656702beb0aef8ba58fd8` with only `tests/unit/multimedia/test_rw_runtime_no_vendor_sdk_outside_providers.py` overlaid from the implementation pin; run `uv run --frozen pytest tests/unit/multimedia/test_rw_runtime_no_vendor_sdk_outside_providers.py`; expected: the node above fails; the same command at the pin passes. The same file overlaid is the only change.

`RW_PLAN.md` statements that the `NT-DEBT-04-1` file is absent are stale: the file exists. `RW_PLAN.md` is not in this write set.

## 7. Verification

The repository pytest plugin isolates cache and basetemp per invocation, so no cache or basetemp option is passed.

Run on the implementation pin, one step each, within the test budget (no `-n`):

1. `uv run --frozen pytest tests/unit/architecture/test_rw_gates_promotion_unrelated_ticket_denied.py tests/unit/architecture/test_rw_gates_eval_digest_denied.py tests/unit/architecture/test_rw_gates_not_composed_raises.py tests/unit/architecture/test_rw_gates_partial_inventory.py tests/unit/architecture/test_rw_gates_gate_completeness.py tests/unit/multimedia/test_rw_runtime_no_vendor_sdk_outside_providers.py tests/unit/runtime/observability/test_qualification_runtime_observability_o1.py tests/unit/runtime/observability/test_qualification_runtime_observability_o2.py tests/unit/runtime/architecture/test_agent_promotion.py tests/qualification/pdc_x/d5/test_xd08_eval_pass_cannot_authorize_promotion.py tests/qualification/pdc_x/d5_repair/test_d5r_promotion_and_gate.py`
2. `uv run --frozen python scripts/gates/check_mvp_promotion_gates.py` (exit 0)
3. `uv run --frozen python scripts/gates/check_agent_promotion_eval_gate.py` (exit 0)
4. `uv run --frozen python scripts/gates/check_eval_digest_enforcement.py` (exit 0)
5. `uv run --frozen python scripts/gates/check_not_composed_reachability.py --probe` (exit 0)
6. `uv run python -m scripts.governance.igx_gov ticket`

## 8. Landed changes outside this write set (not approved by this digest)

Commits referencing this ticket changed paths that section 3 does not list. Signing this plan does not approve, authorize or review them. Each needs a separate Operator authority record or an independent review before FRZ-REG-09 or FRZ-DEBT-04 closure relies on it.

| Commit | Paths |
|---|---|
| `866025070` (2026-11-22) | `agents/boundary_demo/boundary_demo_agent.py`, `agents/lab/mock_agents.py`, `intergrax/agents/authoring/base.py`, `intergrax/agents/authoring/patterns/base.py`, `intergrax/agents/harness_reference_agent.py`, `intergrax/agents/uaep_protocol.py`, `intergrax/runtime/nexus/uaep/uaep_executor.py`, `testing_support/nexus_hitl_test_agent.py`, `testing_support/obs_universal_spine/hitl_restart_harness.py`, `testing_support/uaep_gate_stubs.py` |
| `195e010e1`, `3cdec9909` (2026-11-24) | `intergrax/applications/_shared/package_wiring.py`, `intergrax/applications/_shared/strict_product_manifest_ci_gates.py`, `scripts/gates/check_application_production_gates.py` |
| `ff2948256` | `tests/unit/architecture/test_rw_gates_runtime_event_schema.py` |
| other commits of this ticket | `intergrax/applications/_shared/environment_wiring.py`, files under `tests/unit/agents/`, `tests/unit/runtime/architecture/test_diag_foundation_5_destructive_proof.py` |

## 9. Amendment A1 - FRZ-DEBT-04 red-first (unread PARTIAL declarations)

Supersedes, for `FRZ-DEBT-04` only: the `FRZ-DEBT-04` line of section 6; section 3a and 3c, which gain the paths of 9.5; and section 3d, whose exclusions do not apply to the new gate script and the two red-first logs of 9.5. Everything else in this plan is unchanged. Not implemented before a recorded approval of this digest.

### 9.1 Gap at base `93d1efd89d47b684571c366ba8c37e3e9dc16a83`

`NT-DEBT-04-1` requires that no new PARTIAL row appears. `validate_pdc_partial_inventory` (inside `tests/unit/architecture/test_rw_gates_partial_inventory.py`) compares Table B only with section 13 of `PDC_DEBT_REGISTER.md`. A row declared PARTIAL outside section 13 is never read and passes.

### 9.2 Repair

1. The gate moves unchanged from the test module into `scripts/gates/check_pdc_partial_inventory.py`. It accepts the debt register path, the exception register path and the Table B path as arguments.
2. Declaration grammar. Every line of the debt register outside section 13 that does not start with `>` is read; a table line is read cell by cell, any other line as one cell. A cell is a declaration when it holds the word `PARTIAL`, bare or in backticks (`PARTIALLY...` is not the word), and the word `row` or `rows`. Every row id in that cell is declared, also when one cell or one line names several rows. A shorthand id (`R004, R006`) takes the `PDC-D<n>` prefix of the nearest preceding full id in the same cell. A declaration cell with no readable id, or a shorthand with no preceding full id, is the violation `unreadable PARTIAL declaration: line <n>`.
3. Disposition. The declaring finding is the `F-D<n>-<nn>` id in the first cell of the line. A declared row is disposed only if (a) it is a section 13 identity, or (b) an exception register row, in a table with `Findings`, `Affected rows` and `Owner` columns, lists the row in `Affected rows`, lists the declaring finding in `Findings` and has a non-empty `Owner`. An `EX-` row that merely mentions the row, or lists it for another finding, disposes nothing. A line with no finding id can be disposed only by (a). Otherwise the violation is `undisposed PARTIAL declaration: <row>`.
4. A register with no declaration at all is a violation (the reader cannot go silently blind). No existing check is relaxed. No row status, register text or exception is edited.

### 9.3 Precondition for the green commit

At the base, the declaration of `F-D6-10` for `PDC-D6-R024` is not disposed under 9.2.3: section 13 does not hold the row, and `EX-D6-02` lists it only for `F-D6-04`. The register owner or Operator has to record that disposition, outside this write set, before commit G. Without it the implementer stops and escalates; no disposition is invented and the grammar is not narrowed to hide it.

### 9.4 Red-first

Three commits in order: (E) behaviour-preserving extraction including all three path arguments, existing nodes green; (R) new nodes; (G) repair, all nodes green. Counted node: `NT-DEBT-04-3` `test_nt_debt_04_3_undisposed_partial_declaration_fails` (a copy of the register with one added declaration for an undisposed row must yield the violation of 9.2.3); it fails at R with `AssertionError`. Synthetic negatives in the same file, not counted: backticked `PARTIAL`; shorthand ids `R004, R006` after a full id, each reported; one cell naming a disposed and an undisposed row; an exception row naming the row for a different finding; a shorthand with no full id; a register with no declaration. The unmodified register yields no violation at G. The test blob is identical at prefix R and pin G; no overlay.

Both red-first log paths are bound in `write_set.extra_paths` of `rw_plan_bindings.v1.json` by the `T-IGX-073-E` settlement note before the prefix run.

### 9.5 Exact write set

- `scripts/gates/check_pdc_partial_inventory.py` (new)
- `tests/unit/architecture/test_rw_gates_partial_inventory.py`
- `docs/project/maintainers/qualification/arch_freeze_program/continuation/RED_FIRST_EXECUTION_FRZ-DEBT-04_prefix_<sha8>.log` (new)
- `docs/project/maintainers/qualification/arch_freeze_program/continuation/RED_FIRST_EXECUTION_FRZ-DEBT-04_pin_<sha8>.log` (new)
- `governance/tickets/T-IGX-051-F.md`, `governance/tickets/plans/PLAN_T-IGX-051-F.md`

Settlement of the row in the ledger files (`RW_PLAN.md`, `rw_plan.v1.json`, `rw_plan_bindings.v1.json`, `SOURCES.sha256`, `RED_FIRST_GA2R_RESULT.json`) is owned by T-IGX-073-E and is not in this write set.

### 9.6 Disposition of the earlier implementation

Commits `0fdf0f4a8` (E), `b6d675f55` (R), `98d3b52b2` (G) and `828d67606` (logs) were made after a chat go-ahead on the first text of this amendment, before an approval was recorded on the ticket. Independent review returned `CHANGES_REQUIRED`. They are reverted by `d97766de6`, and the ledger settlement by `b36d78b60`; history is not rewritten. Their SHAs and logs are not red-first evidence. The work is reapplied as new commits only after a recorded approval.

### 9.7 Verification

`uv run pytest tests/unit/architecture/test_rw_gates_partial_inventory.py -q`; `uv run ruff check` on the two Python files; `uv run python -m scripts.governance.igx_gov ticket`.

## Plan digest

Computed with `uv run python scripts/governance/plan_digest.py governance/tickets/plans/PLAN_T-IGX-051-F.md`. The value is recorded outside this file, because a plan cannot contain its own digest.
