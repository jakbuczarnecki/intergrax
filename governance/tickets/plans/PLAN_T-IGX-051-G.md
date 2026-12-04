# PLAN T-IGX-051-G — T-AF2-RW-TYP

**Status:** The ratchet quartet of sections 1-6 is already tracked on `development` (ticket state `QUALIFIED_EXISTING_IMPLEMENTATION`, earlier plan digest; nothing here re-approves it). At drafting, Amendment A1 (section 7) is not implemented and no test was run. Signature and lifecycle state are recorded in the ticket, not in this file. **Evidence pin:** `fc2ccb73dea161156d067019548f88e08f033fd9`. **Measure slice:** `.tmp/session/arch-freeze/execution/AF-20D/typ_measure.md` (sibling worktree path, read-only citation).

**MEP allocation (quote):**

| Field | Value |
|---|---|
| Node | T-AF2-RW-TYP |
| Wave | W3 |
| Predecessors | SCOPE, PT-WA, T-AF2-TYP-MEASURE, OD-AF-11 |
| Ticket | T-IGX-051-G |
| Sensitivity | PROD |
| Scope | frozen contract surfaces; DP-36 |

**OD-AF-11 (quote):** ratchet on `intergrax/contracts/` frozen surfaces; fail on any new `Any`/`object`; TYP-05 reduction target; owner T-IGX-051-G.

**Owner role (Delivery DevOS):** `implementer`.

## 1. Frozen surface

- **Path rule:** all tracked `intergrax/contracts/**/*.py` (**446** files @ pin, `typ_measure.md`).
- **Not in scope:** `intergrax/` outside `contracts/`, `agents/`, `applications/`, draft manifest roots in ECAP drafts.

## 2. Design rules

1. **Ratchet only** — no bulk deletion of existing `Any`/`object` to “match” baselines in one ticket.
2. Baseline JSON is **tracked** after this ticket; today `typ_ratchet_baseline.v1.json` has 0 tracked paths (`typ_measure.md` §Ratchet test).
3. Promote measurers from gitignored `.tmp/session/arch-freeze/` only into paths listed in §3 (or equivalent tracked maintenance scripts).
4. Merges **after** the last train ticket that edits any `intergrax/contracts/**` path (RW-TYP rule in `PLAN_T-IGX-051-B.md` / sibling plans).

## 3. Write set (exact)

### 3a. Measurement and gate scripts (firm)

| Path | Intent |
|---|---|
| `scripts/maintenance/measure_frozen_contract_typ.py` | **New** (or promote from `.tmp/session/arch-freeze/closed-world/typ_measure.py`) — counts Any, object, reflection on frozen surface |
| `scripts/maintenance/measure_frozen_contract_typ05.py` | **New** (or promote from `.tmp/.../measure_typ05.py`) — string-key dispatch / TYP-05 tables |
| `scripts/maintenance/check_frozen_contract_typ_ratchet.py` | **New** — compares HEAD to tracked baseline; exit non-zero on regression |
| `governance/qualification/typ_ratchet_baseline.v1.json` | **New tracked** — baseline metrics + file fingerprints @ operator-approved pin |

### 3b. Tests (firm)

| Path | Marker |
|---|---|
| `tests/unit/architecture/test_rw_typ_ratchet_new_any_fails.py` | `NT-RW-TYP-RATCHET-ANY` |
| `tests/unit/architecture/test_rw_typ_ratchet_new_object_fails.py` | `NT-RW-TYP-RATCHET-OBJECT` |
| `tests/unit/architecture/test_rw_typ_ratchet_baseline_unchanged_passes.py` | steady-state pass at baseline |
| `tests/unit/architecture/test_rw_typ05_string_dispatch_reduction.py` | `NT-TYP-05-2` (string-keyed dispatch tables; not general Any ratchet) |

### 3c. Out of write set

Product feature code outside maintenance/gate paths; `intergrax/contracts/**` content edits except baseline-driven fixes explicitly listed in a future amendment (default: **none** in this ticket).

*Amended by A1 (section 7.6):* the exact write set of section 3 gains, for Amendment A1 only, the two FRZ-TYP-05 red-first logs `docs/project/maintainers/qualification/arch_freeze_program/continuation/RED_FIRST_EXECUTION_FRZ-TYP-05_prefix_<sha8>.log` and `..._pin_<sha8>.log`, plus this ticket file and this plan. No other `docs/` path is in the write set. Product feature code and `intergrax/contracts/**` content edits stay out as stated above.

## 4. Baseline metrics (method decided: Operator decision P-1b)

| Metric | OD-AF-11 packet 3 | Mechanical @ fc2ccb73 (`typ_measure.md`) |
|---|---:|---:|
| Any | 138 | 164 |
| object | 357 | 352 |
| getattr | (RW baseline) 11 | 11 |
| setattr | 0 | 0 |
| hasattr | 3 | 3 |
| TYP-05 tables | 5 (train cite) | not run |

Decided by Operator decision P-1b (`docs/project/maintainers/qualification/arch_freeze_program/OPERATOR_DECISIONS_2026-12-04.md`): neither column above is selected. The authoritative counts are those of the mechanical scan re-run at the implementation pin (7.5); they return to the Operator once, for a one-word confirmation before merge (Q-TYP05-02).

Both columns are historical (@ `fc2ccb73`); the count quotes in the ticket scope are historical too. The ticket statements that the operator chooses the authoritative baseline before implementation (Scope), that the counts are not reconciled and that the TYP-05 baseline is 5 (Test contract) are superseded by P-1b and 7.2 / 7.5; the ticket body stays unchanged. For orientation only, the baseline tracked at `b700307a94` records any 138, object 358, getattr 13, hasattr 3, setattr 0, files_scanned 788. `RW_PLAN.md` still reporting NT-TYP-05-2 as absent is stale: the file of section 3b exists. `RW_PLAN.md` is not in this write set.

**TYP-05 reduction target:** decided by P-1b: ratchet, no new string-keyed dispatch tables, ceiling = count measured at the pin and confirmed with the baseline (7.2).

## 5. Negative tests (required)

| Id | Setup | Expected |
|---|---|---|
| `NT-RW-TYP-RATCHET-ANY` | Add one new `: Any` (or equivalent annotation) in a frozen contract file in test fixture / temporary branch | `check_frozen_contract_typ_ratchet.py` or pytest **FAIL** |
| `NT-RW-TYP-RATCHET-OBJECT` | Add one new `: object` annotation in frozen contract file | **FAIL** |
| Steady control | Clean tree at approved baseline | **PASS**; no metric above baseline |

## 6. Verification (for promoted ticket)

- One `uv run --frozen pytest` invocation over the four files of section 3b: `tests/unit/architecture/test_rw_typ_ratchet_new_any_fails.py`, `tests/unit/architecture/test_rw_typ_ratchet_new_object_fails.py`, `tests/unit/architecture/test_rw_typ_ratchet_baseline_unchanged_passes.py`, `tests/unit/architecture/test_rw_typ05_string_dispatch_reduction.py`.
- `uv run --frozen python scripts/maintenance/check_frozen_contract_typ_ratchet.py` exit 0 on train head after merge.
- CI gate selector: `pytest.mark.gate` where applicable (mirror `T-IGX-051-H` pattern).

## 7. Amendment A1 — FRZ-TYP-05 OP-B red-first (2026-12-04)

Draft for Operator approval; nothing here is implemented or run. It changes sections 3, 4 and 5 only as stated below, and amends section 3 at the line marked "Amended by A1" (section 3c). The ticket keeps its state `QUALIFIED_EXISTING_IMPLEMENTATION` for the ratchet quartet; this amendment adds the TYP-05 OP-B evidence only. No FRZ promotion, G2 or G6 PASS is claimed.

### 7.1 Why the current evidence is not red-first

`RW_PLAN.md:193` records FRZ-TYP-05 as `EVIDENCE_MISSING`: at the prefix the typed-ratchet nodes fail because the baseline file or the checker script does not exist (FileNotFoundError, missing script). That red is the absence of the gate, not a gate decision. The scripts, the tracked baseline and the four test files now exist on `development`, so a new node can be red at the prefix for a behavioural reason: the gate runs and lets a new string-keyed dispatch table through.

Fact at the read pin: `measure_frozen_contract_typ05.py` counts `string_key_subscripts` (a subscript whose slice is a `str` constant), `getattr_string_key` and `dispatch_hint_tokens`. It does not see a dict literal with string keys whose values are callables, looked up with a variable key (`_TABLE[kind]()`). That pattern is the string-keyed dispatch table that TYP-05 is about, and today it passes the ratchet.

### 7.2 TYP-05 target (decided: Operator decision P-1b)

Operator decision P-1b (2026-12-04): target kind = **ratchet**, i.e. no new string-keyed dispatch table on the frozen surface. The ceiling of every `typ05.totals` key is the count measured at the pin and confirmed by the Operator, and any count above its ceiling fails the gate. No numeric reduction below the measured count is part of this ticket, because a reduction needs `intergrax/contracts/**` edits, which section 3c excludes. A later numeric reduction quota is an escalation trigger (7.8) and needs a further amendment.

### 7.3 Change (scripts and tests only)

1. `scripts/maintenance/measure_frozen_contract_typ05.py`: new per-file and total metric `string_keyed_dispatch_tables`. Definition: an `ast.Dict` literal with at least two entries, every key a `str` constant (no `**` unpacking), and every value an `ast.Name`, `ast.Attribute` or `ast.Lambda`. Mappings whose values are literal constants, containers or calls are not counted. The rule is syntactic: a data map whose values are names or attributes (for example named constants or enum members) is counted too. This over-approximation is accepted; existing cases are absorbed into the ceiling, and a new one fails the gate. Existing metrics are unchanged.
2. `scripts/maintenance/check_frozen_contract_typ_ratchet.py`: a set `REQUIRED_TYP05_KEYS` (`string_key_subscripts`, `getattr_string_key`, `dispatch_hint_tokens`, `string_keyed_dispatch_tables`). A baseline whose `typ05.totals` lacks a required key fails with exit 2 and the stderr line `typ05.<key>: missing from baseline`. Comparison logic for present keys is unchanged.
3. `governance/qualification/typ_ratchet_baseline.v1.json`: gains `typ05.totals.string_keyed_dispatch_tables`, the per-file values and `baseline_metadata.typ05_reduction_target` (shape in 7.5). Counts are measured at the pin; the Operator confirms them before merge.
4. `tests/unit/architecture/test_rw_typ05_string_dispatch_reduction.py`: new node `NT-TYP-05-3` and its control (7.4). Existing nodes and helpers are unchanged.

### 7.4 Red-first nodes

| ID | Configuration | Prefix (test overlaid on the parent of the fix) | Pin |
|---|---|---|---|
| NT-TYP-05-3 `test_nt_typ05_3_new_string_keyed_dispatch_table_fails` | fixture surface from `_minimal_contract_surface`; fixture baseline written by `_write_fixture_baseline` on the clean surface; then one file gains `_KIND_TO_FACTORY = {"alpha": _make_alpha, "beta": _make_beta}` and `def build(kind: str) -> int: return _KIND_TO_FACTORY[kind]()`; `_run_canonical_gate` | **red, behavioural**: the gate runs, measures nothing new and returns 0 (`TYP_RATCHET_PASS`); the assertion `code == 1` fails | exit 1, `TYP_RATCHET_FAIL`, stderr contains `typ05.string_keyed_dispatch_tables:` |
| NT-TYP-05-3c `test_nt_typ05_3c_plain_string_keyed_data_mapping_passes` | same, but the added literal maps strings to integer constants | green (control) | green (no false positive) |
| NT-TYP-05-3m `test_nt_typ05_3m_baseline_missing_required_key_fails` | fixture baseline with `string_keyed_dispatch_tables` removed from `typ05.totals` | red (exit 0, structural) — **not counted as OP-B evidence** | exit 2 |

The fixture avoids the hint tokens (`dispatch`, `registry`, `plugin`, `handler_map`, `by_name`), `Any`, `object` and `getattr`, so at the prefix no other metric moves and the red is the missing table detection alone. The prefix checker reads current totals with `.get(key, 0)` (`check_frozen_contract_typ_ratchet.py:48-50`) and the fixture baseline is produced by the prefix measurer, so the prefix run cannot crash on a missing key; the red is an assertion failure, not an exception. The RED_AT_PREFIX claim rests only on NT-TYP-05-3.

### 7.5 Baseline JSON shape (`typ_ratchet_baseline.v1.json`)

Additive; `schema_version` stays `typ_ratchet_baseline.v1`. Counts are placeholders. `authority`, `operator_choice` and `typ05_reduction_target` follow Operator decision P-1b.

```json
{
  "schema_version": "typ_ratchet_baseline.v1",
  "recorded_at_head": "<pin sha, 40 hex>",
  "baseline_metadata": {
    "authority": "mechanical_at_pin",
    "operator_choice": "P-1b (2026-12-04)",
    "approval_ref": "governance/tickets/T-IGX-051-G.md#amendment-a1",
    "mechanical_at_fc2ccb73_pin": {"any": 164, "object": 352},
    "operator_packet_any_object_pending": {"any": 138, "object": 357},
    "typ05_reduction_target": {
      "kind": "ratchet",
      "new_tables_allowed": 0,
      "ceiling": {
        "string_keyed_dispatch_tables": "<measured at pin, Operator confirms>"
      }
    },
    "note": "<free text>"
  },
  "metrics": {
    "any": "<measured at pin, Operator confirms>",
    "object": "<measured at pin, Operator confirms>",
    "getattr": "<measured at pin, Operator confirms>",
    "setattr": "<measured at pin, Operator confirms>",
    "hasattr": "<measured at pin, Operator confirms>",
    "files_scanned": "<measured at pin, Operator confirms>"
  },
  "file_fingerprints": {"intergrax/contracts/<path>.py": "<sha256>"},
  "typ05": {
    "files": {
      "intergrax/contracts/<path>.py": {
        "string_key_subscripts": "<measured at pin, Operator confirms>",
        "getattr_string_key": "<measured at pin, Operator confirms>",
        "dispatch_hint_tokens": "<measured at pin, Operator confirms>",
        "string_keyed_dispatch_tables": "<measured at pin, Operator confirms>"
      }
    },
    "totals": {
      "string_key_subscripts": "<measured at pin, Operator confirms>",
      "getattr_string_key": "<measured at pin, Operator confirms>",
      "dispatch_hint_tokens": "<measured at pin, Operator confirms>",
      "string_keyed_dispatch_tables": "<measured at pin, Operator confirms>"
    }
  }
}
```

In the tracked file every placeholder is an integer. `ceiling.string_keyed_dispatch_tables` equals `typ05.totals.string_keyed_dispatch_tables`.

### 7.6 Write set of this amendment

Inside the existing section 3 paths: `scripts/maintenance/measure_frozen_contract_typ05.py`, `scripts/maintenance/check_frozen_contract_typ_ratchet.py`, `governance/qualification/typ_ratchet_baseline.v1.json`, `tests/unit/architecture/test_rw_typ05_string_dispatch_reduction.py`. Added to the exact write set of section 3 by the line marked "Amended by A1" in section 3c: `docs/project/maintainers/qualification/arch_freeze_program/continuation/RED_FIRST_EXECUTION_FRZ-TYP-05_prefix_<sha8>.log` and `..._pin_<sha8>.log` (this row's logs only), plus this ticket file and this plan. No other `docs/` path is added.

Excluded (serialized ledger writer, applied through a settlement note): `RW_PLAN.md`, `rw_plan.v1.json`, `SOURCES.sha256`, `RED_FIRST_GA2R_RESULT.*`, `test_build_rw_plan.py`, `T-IGX-073-E.md`, `rw_plan_bindings.v1.json`. Still out: `intergrax/`, `agents/`, `applications/`, `.github/`, every other script, every other `docs/` path.

### 7.7 Tests

The repository pytest plugin isolates cache and basetemp per invocation, so no cache or basetemp option is passed.

1. Red-first prefix: detached worktree at the parent of the fix commit with only the amended test file overlaid; `uv run --frozen pytest tests/unit/architecture/test_rw_typ05_string_dispatch_reduction.py`; expected: NT-TYP-05-3 and NT-TYP-05-3m fail, every other item passes; log to the prefix file.
2. Pin: the same command; all items pass; log to the pin file.
3. Regression: one `uv run --frozen pytest` over the four `tests/unit/architecture/test_rw_typ*` files, then `uv run --frozen python scripts/maintenance/check_frozen_contract_typ_ratchet.py` (exit 0), then `uv run python -m scripts.governance.igx_gov ticket`.
4. `ruff check` and `pyright` on the two scripts and the test file in one command each.

### 7.8 Landing order, risks, escalation triggers

- Landing order 051-F, then 051-G, then 078-C; 078-C owns the later baseline refresh (WL-K1-B-02) and must carry the new key.
- Risk: the dict-literal rule hits existing contract tables (for example enum-to-handler maps). Mitigation: those are counted into the ceiling, not removed; the count is shown to the Operator before merge.
- Risk: a `intergrax/contracts/**` edit lands after the baseline is recorded. Mitigation: design rule 4; re-measure at the pin.
- Escalation triggers: the Operator replaces the P-1b ratchet ruling with a numeric reduction quota or wants a ceiling below the measured count (contract edits, scope); a contract file needs editing to keep the gate green (scope); the rule needs product code to change (architecture).

### 7.9 Open questions

| ID | Question | Draft default | Who decides |
|---|---|---|---|
| Q-TYP05-01 | TYP-05 reduction target | closed by P-1b: ratchet, `new_tables_allowed: 0` | decided (2026-12-04) |
| Q-TYP05-02 | The `string_keyed_dispatch_tables` count and the other baseline counts measured at the pin | recorded as measured, frozen only after confirmation | Operator |

## Plan digest

Computed with `uv run python scripts/governance/plan_digest.py governance/tickets/plans/PLAN_T-IGX-051-G.md`. The value is recorded outside this file, because a plan cannot contain its own digest.
