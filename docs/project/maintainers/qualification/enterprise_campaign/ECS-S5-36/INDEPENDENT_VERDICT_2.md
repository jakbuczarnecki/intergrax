# ECS-S5-36 - independent re-verdict (V-AUD), second round

Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md`
(task ECS-S5-36; C-RUN, C-AUD, C-DSP; section 1.8). Bound to PR 1660 head
`ddaf1d8c5b139afa149d7f5554ff4f492a897c5b`. Delta reviewed: `b03adb0a1..ddaf1d8c5` only.

**Overall verdict: PASS (with limits).** Both acceptance clauses are met on the text of the specification. The
limits below are real and not softened. This report changes no register, roadmap, gate or producer file.

## Independence

A separate AI agent session started by the same orchestrator, and the same session that wrote the first verdict
(`INDEPENDENT_VERDICT.md`, FAIL, untouched). It did not produce PR 1660. Same orchestrator, same model family and
same tooling: this is a re-derivation by a separate session, not an audit by an unrelated party, and it is not blind
to its own earlier finding F1. No test was rerun: the delta touches only four markdown records, no code, no
evidence file (`evidence/`, `PATH_REQUALIFICATION.json`, `map_window_paths.py` unchanged). The first verdict's runs
(V1 82 passed exit 0, six counters 0 at `7b85af7ae`; V3 counter 1 at `609ff979b`; V4 mapping reproduces) stand.

## Checks requested

1. **Scope of the change: met.** `git diff --name-only b03adb0a1 ddaf1d8c5` lists `A5_007_DISPOSITION_RECORD.md`,
   `A5_007_EXACT_BLOCKERS.md` (new), `COUNTER_MEANING.md`, `RUN_RECORD.md`, all under `ECS-S5-36/`.
   `INDEPENDENT_VERDICT.md` is not in the diff.
2. **One section 1.8 disposition: met.** The record carries exactly one: "completed requalification (scoped)", in the
   section 1.8 list, with scope stated (counters recomputed by `all_counters()` at `7b85af7ae`, exit 0, six 0, 82
   passed; no claim about other revisions, replay or FCS). The earlier PROPOSED status and the invalid label are gone.
   Judgement against the finding text (`campaign_a/findings/FINDINGS.jsonl`, EQOA-A5-007): the finding states two
   non-zero counters at the audit baseline (`historical_evidence_invalidated_by_later_changes = 2`,
   `vendor_neutrality_replay_failures = 1`) and recommends "extend the disposition SSOT ... or re-run
   ROADMAP-REPLAY-X at the integrated baseline and re-pin". Re-run and re-pin is what ECS-S2-03 and this item did, and
   specification line 482 expressly allows counting from a recorded re-pin base. Both named counters and the other
   four are recomputed 0 at an identified revision. So the scope does settle what the finding states and recommends.
   What it does not settle is moved out honestly: the finding's invariant "counter == 0" is false again on current
   development (see F1), and the two violating paths the finding names, `applications/legal_application/mcp/server.py`
   and `applications/dispute_sim_application/mcp/server.py`, are rows of the re-pin window that I confirm are class
   UNKNOWN, OPEN, with no evidence (the third, `sub_profiles.py`, is not a window row). The zero was reached by moving
   the base, not by qualifying those paths. That is allowed by the finding's own recommendation and by line 482, but
   line 482 also says the window "is requalified by ECS-S5-36 and the change-impact classes"; this item records the
   remainder as blockers for ECS-S5-30/31/S6-01 instead. I accept that split because the ECS-S5-36 acceptance
   (counter recomputed, A5-007 dispositioned) does not require replay of the window, but it is a judgement call and
   is stated as a limit, not as proof.
3. **Exact blockers: partly satisfactory.** `A5_007_EXACT_BLOCKERS.md` states "not a disposition and not a pass" and
   claims no PASS. Owner items checked in the specification: ECS-S5-30 (classify 18 surfaces, ROADMAP-REPLAY-X
   included, 0 UNKNOWN), ECS-S5-31 (targeted replays, requalification bindings) and ECS-S6-01 (joint run on one
   revision, independent confirmation) exist and cover B1 and B2 (B3 in part). Weak owners: B3 names "the
   ARCH-FREEZE FCS owner" and B4 "a separate verifier" with no item id, so they are not exact in the section 1.8
   sense; B6 (non-vacuous `unresolved_replay_blockers`) names ECS-S5-30 "or the gate owner", but ECS-S5-30 classifies
   surfaces and does not cover that subject; B5 names a roadmap owner without an item.
4. **Disclosure of my findings and drift: mostly correct.** F2 (valid only at `7b85af7ae`), F3 (not a replay, 951 of
   962 open) and F4 (0 register rows) are disclosed in the disposition record and `COUNTER_MEANING.md`. F5 is
   disclosed, but "five bound commits are off its ancestry" is imprecise: it is three commits (five evidence entries).
   F6: the drift section is right at current development: `origin/development` = `16533be31f118bfc6b41fa1d23b0c96661dceefb`;
   `git diff --name-only 4cc2afcb9 origin/development -- intergrax agents applications` lists exactly
   `sqlite_provider_invocation_store.py` (commit `b7cc95a8b`); `git rev-list --count 7b85af7ae..origin/development`
   = 6, matching "6 after `7b85af7ae`". Two stale statements remain: `COUNTER_MEANING.md` line 31 and `RUN_RECORD.md`
   line 113 still say the independent verdict is PENDING.

## Per-clause result

| Acceptance clause | Result | Basis |
|---|---|---|
| Counter recomputed by the gate on an identified revision with exit 0 | PASS | first verdict V1, V2 and V3; unchanged evidence |
| Independent verdict | PASS (this and the first verdict, F1 resolved) | checks 1 to 4 |
| A5-007 dispositioned | PASS | one 1.8 disposition, scoped; remainder carried as blockers that are not claimed as pass |

## Findings

| ID | Severity | Finding |
|---|---|---|
| F1 | MEDIUM | The finding's invariant (counter 0) does not hold on current development; the disposition does not make the EQOA-A5-007 register row closable (EDER-F-0163 stays open, as the record says). Nobody may cite "counters 0" without the revision `7b85af7ae`. |
| F2 | MEDIUM | The two window paths named by the finding are still UNKNOWN and OPEN; the zero depends on the re-pin. |
| F3 | LOW | Blockers B3, B4, B5 have no item owner; B6's owner item does not cover its subject. |
| F4 | LOW | "Five bound commits" should read three commits (five evidence entries). |
| F5 | LOW | Two stale "PENDING" lines in `COUNTER_MEANING.md` and `RUN_RECORD.md`. |

## Not proven

Anything at a revision after `7b85af7ae` except the one production path above (not run by me at `16533be31`; derived
from `git diff`); replay or qualification of the 962 window paths; register closure of EDER-F-0163; that blockers
B1 to B6 will be settled; the behaviour of the product. Q6 applies: a later product correction invalidates or
requires reclassification of this evidence.
