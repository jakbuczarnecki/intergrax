# PLAN T-IGX-115-H — T-AF2-CLOSED-WORLD: B1 re-run and diagnosis

Status: **FINAL FOR APPROVAL** (batch B3). Not approved. Phase: **pre-G2** (roadmap step S1.6d). Narrowed to a **diagnosis run**.

## 1. Purpose and state

`MEP-AF2_v2.1.md` lists T-AF2-CLOSED-WORLD (W2; prerequisite BASELINE-PIN; "B1 engine re-run, ownership/shadow/composition scan"; ticket `T-IGX-050-E`). No `T-IGX-050-E` ticket or plan file exists; the node ledger row is `UNK`.

- `continuation/RC0_EVIDENCE.md`: `BLOCKED_EVIDENCE`.
- `continuation/CLOSED_WORLD_RC1_SUMMARY.json`: a `--report-only` diagnostic replay with `mandatory_undisposed_count` 7 and `extractor_unknown_nodes` 21. `--report-only` forces strict mode off, so its `strict_pass_reported` value carries no meaning. It is **not** a PASS.
- No tracked method for the ownership/shadow/composition scan was found in the sources searched (search not exhaustive). The ticket therefore runs what exists and records the rest as undefined.

## 2. FRZ rows, dependencies, phase

- FRZ rows: FRZ-BND-03, FRZ-CTR-02, FRZ-CMP-01, FRZ-CMP-06. This ticket promotes none.
- Prerequisite BASELINE-PIN (MEP-AF2); its current state is unverified (Q2). RW_PLAN section 9 was not found to name an edge for this node (unverified).
- T-B1-ENGINE is reused; T-B1-INV, T-B1-MANDATORY-DISPOSITION and T-B1-STRICT-QUALIFY need requalification (MEP-AF2). This ticket supplies input and requalifies nothing.
- Downstream: T-AF2-BND-CLOSURE (re-runs on this output at the implementation pin), T-AF2-TYP-MEASURE, MANIFESTS, VBN-DOSSIER.
- Phase: writes docs only. Any tracked tooling it turns out to need lives under `scripts/` and must merge before G2.

## 3. Frozen write set

The first file is **new**.

```text
docs/project/maintainers/qualification/arch_freeze_program/continuation/CLOSED_WORLD_RERUN_EVIDENCE.md
governance/tickets/T-IGX-115-H.md
```

Run outputs and helper scripts stay under `.tmp/session/T-IGX-115-H/` and are not committed.

## 4. Technical contract

1. Work in a clean worktree from `development`; record HEAD and an empty `git status --porcelain` before the run.
2. Run the engine strict, without `--report-only`, into a fresh output directory (an existing dispositions file there would override the tracked `docs/project/maintainers/qualification/arch_freeze_b1_mandatory_dispositions.json`). Keep the default `--audit-baseline-sha` and record the value.
3. Evidence records: SHA, literal command, exit code, and from the summary JSON `execution_sha`, `audit_baseline_sha`, `inventory_implementation_sha`, `inventory_digest`, `strict_certify`, `strict_pass`, `strict_fail_reasons`, `closed_world_gates_pass`, `closed_world_gate_failures`, `extractor_unknown_nodes`, `unresolved_mandatory_pairs`, `mandatory_disposition_count`, `mandatory_undisposed_count`, `unknown_modules`; SHA-256 of each output file.
4. The summary gives only the count of undisposed keys. A helper under `.tmp/` derives the keys; its count must equal `mandatory_undisposed_count`, otherwise the list is recorded as not obtained. Each key gets a proposed disposition with evidence. `unknown:dynamic` keys contain line numbers: mark each as moved or new. The dispositions JSON is not edited.
5. Ownership: from `arch_freeze_b1_module_inventory.jsonl`, module counts by `semantic_owner` and the `UNASSIGNED` list or its digest and count.
6. Shadow scan and composition scan: recorded as `NOT_DEFINED`. No substitute heuristic is presented as that scan.
7. Compare with the RC-1 numbers. A strict exit `0` is reported as a run result only.

## 5. Test contract

One process at a time; pytest only behind `D:\Projekty\_wt\_locks\pytest.lock` (`_acquire.py`); never `-p no:cacheprovider`. The steps run sequentially; the lock is held only for step 2. Step 2 is literal (Git Bash): the lock is removed also on failure; acquire exit `2` means nothing ran and is not a test result. No command was run while planning.

1. `uv run python scripts/governance/arch_freeze_b1_closed_world_inventory.py --strict-certify --output-dir .tmp/session/T-IGX-115-H/b1` (exit `0` or `1` with a written summary is a result; no summary means `BLOCKED`)
2. `python D:/Projekty/_wt/_locks/_acquire.py && (trap 'rm -f D:/Projekty/_wt/_locks/pytest.lock' EXIT; uv run pytest tests/qualification/evol_x/gates/test_evol_x_closed_world_gates.py tests/unit/governance/test_arch_freeze_b1_closed_world_inventory.py)` (red results are recorded, not fixed)
3. `uv run python -m scripts.governance.igx_gov ticket`

Red-first does not apply: no code or test is written.

## 6. Operator questions

| ID | Question | Recommended default (assumed here) |
|---|---|---|
| Q1 | Does this ticket replace the missing `T-IGX-050-E`? | yes; MEP-AF2 and the ledger are not edited here |
| Q2 | Which pin satisfies BASELINE-PIN? | `development` HEAD recorded at start, confirmed by the orchestrator before the run |
| Q3 | Who writes dispositions for undisposed keys? | this ticket only proposes; a separate ticket edits the JSON |
| Q4 | Who defines the ownership/shadow/composition scan? | Operator or named owner supplies a tracked method; tooling needs an amendment (new digest) merged before G2; until then S1.6d stays open |

## 7. Risks and escalation triggers

- Risks: strict run ends nonzero; line-keyed dispositions drift; the engine notes that `scripts/` and `tests/` are only supplementary in its universe.
- Escalate: engine crash or plan/code contradiction; any need to edit `scripts/` or the dispositions JSON (scope); missing access.

## 8. Review and out of scope

Independent V reviewer who did not produce the evidence; reproduces the counts at the same SHA. Out of scope: engine changes, dispositions JSON, product paths, ledgers, BND-CLOSURE, TYP-MEASURE.

Nothing in this plan claims PASS, FRZ promotion, stage closure, independent verification, G2 or M3. An implementer never approves or independently reviews their own work. Push, PR, merge and integration are human-only. Commits carry `Ref: governance/tickets/T-IGX-115-H.md` and no AI-tool attribution.
