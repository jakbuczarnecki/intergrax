# M3 ruling: PIN-OK, effective once OD-AF-77 is on development, for T3 (AFS-W7-05-P278, re-ruled P280; AFS-W6-11, AFS-W6-12)

Specification: docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md

M3 = T3 = `ef79ae447d20f71099aea0a045c25c93f777cbe8` (tree `ef370af6264c060ca44ace55221360f3df0a9ad0`), G2 = `75879377930b61c29c420ae3ab7aad2db47abc4e`. Judged at `development` `27efc893fdd6fdd5b544d5027ad3cbe4cf8b2f29`.

Authority: delegate under OD-AF-51 (specification section 1.8a rule 3), commissioned by the campaign orchestrator. Not ratified by the Operator.
Delegate: `igx-implementer` sub-agent, worktree `agent-a32373924f1d8d788`. Producer of the pinned work: implementers of the integrated candidate and of #2341. Auditor: independent B6 (AFS-W7-05-P272, AI auditor). I implemented none of the pinned product work or the #2341 repair, and I am neither auditor nor certifier. Disclosed: I wrote the abandoned M3 pin record for `9d91c8120c` (PR 2312).

## Ruling

PIN-OK **once OD-AF-77 is on `development`** (conditions below). The Operator's personal merge of PR 2345 is **no longer required**. Until OD-AF-77 is on `development`, no ladder row below is written.

This replaces condition 1 and reason 3 of my P278 ruling, which required the Operator's own merge because the only basis then was a second-hand report of "odpowiedz za mnie" with the option chosen by the orchestrator.

## Re-ruling facts (P280), verified by me

| Check | Result |
| --- | --- |
| Question, orchestrator session log line 64798, 2026-12-26T11:24:48Z | asks exactly whether the AI auditor is independent for the B6 audit on `ef79ae447d`, as in OD-AF-55 |
| Answer, log line 64803, 2026-12-26T11:45:54Z | "Tak, uznaję", `origin.kind = human` |
| OD-AF-77 record and register row at `904e0f2df3` | quote that question and answer; limited to independence at T3; no effect conditioned on a merge; the earlier exchange is marked superseded and not a basis; the product-tree point is noted as my reading, not ratified |
| Changed paths `development...904e0f2df3` | 4, all under `docs/project/maintainers/qualification/`: decision register, both SHA ladders (dated note), the record file |
| `executable_identity_violations(T3, 904e0f2df34d2f93d62b710f18d96e4040674f26)` | `()`, exit 0 |
| Merge policy | the register and `operator_decisions/` are elevated-class entries (register with check `decisions`), not `operator_reserved` |
| PR 2345 when read | open; `boundary-gates` and `ci-smoke` had no conclusion yet; I saw no review verdict for this head |

## What I verified

Logs: scratchpad `t3/` of the session, files `01` to `09` (copies in `.tmp/proof/pins/t3/logs/`).

| Check | Command or source | Result |
| --- | --- | --- |
| Ancestry G2 -> T3 -> `development` | `git merge-base --is-ancestor` | exit 0 both |
| Held paths G2..T3 | `git diff --name-only G2 T3 -- intergrax agents applications scripts .github pyproject.toml uv.lock` | 0 lines |
| Held-path freeze at `27efc893fd` | `verify_held_path_freeze --repo-root . --head 27efc893fd...` | exit 0, FREEZE_HOLD, 0 held paths changed since G2, 0 without a valid exception |
| Identity T3 -> `27efc893fd` | `executable_identity_violations(T3, head)` | `()`, exit 0 |
| Same, CLI | `verify_ebh7_p03_immutable_evidence.py --mode identity` | PASS, 15 paths, exit 0 |
| Manifest drift | `check_arch_freeze_manifest_drift.py check --root .` | exit 0 |
| Ladder | `arch_freeze_ladder_check.py --require G2,R,FCS,M3` | exit 0, `violations: []` (the M3 row still holds the earlier-round value) |
| Known-red register | `known_red_register.v1.json` at head | 57 rows: 38 FIXED, 13 PROVEN-ENV, 6 OUT; no open FIX, UNKNOWN, PENDING-ENV or EXPECTED-RED-UNTIL |
| KR-52 to KR-56 | run 51933730788 | success; head `305ee0cd37` differs from T3 only in the proof workflow file |
| `ci full` | run 51918289595 at `b7606d2721` | success; `b7606d2721..T3` outside `docs/` is one file, `tests/qualification/ebh_7/_constants.py` |
| `governance-fast` | run 51926827203 at T3 | success |
| EBH-7 L3 replay | run 51930252239, replay head `cdadac49d8`, TEST_EXECUTION_SHA = T3 | success; recorded in the EBH-7 `MANIFEST.json` |
| Independent B6 | `EBH_7_B6_T3_VERDICT_RECORD.md` | PASS as the auditor's verdict; independence ruling pending |
| `s5_27` closure tests (red at the abandoned candidate) | targeted file at head | 77 passed, exit 0 |
| EDER (AFS-W2-03) | register check; `eder_freeze_counters.py --check` | register OK; counters exit 1: one UNDISPOSED row (TRIAGE_PENDING) and `partial` 1 of 1073, unassessed 0 |
| OD-AF-56 effect (DF-176 b) | register rows OD-AF-64, OD-AF-67 | answered: in effect, ratified by the Operator |

## Reasons

1. **Product tree equals G2.** 13 files under `tests/` and `testing_support/` differ between G2 and T3. The specification gives no definition of "product tree". I read it as the held product paths, which are identical: (a) I-2 requires all known test and gate changes to be integrated before M3, so tests are expected to move after G2; (b) the earlier M3 pin records prove "product tree equals G2" by a diff over the held paths only; (c) the Operator ratified FCS = M3 = `026479a8` (OD-AF-46) with the statement "held paths at M3 equal G2" while 24 files under `tests/` and `testing_support/` differed from its G2 (measured: held diff 0). This reading is mine. The FCS delegate recorded the point as open. OD-AF-77 does not decide it: the record only notes it as a delegate reading, not ratified by the Operator. If the Operator rejects that reading, this ruling is void.
2. **Independence of the AI auditor.** It is Operator-reserved (decision E-4, listed under OD-AF-M002) and bound to a SHA; OD-AF-55 decides nothing for T3. The Operator has now answered it for T3, explicitly and first-hand.
3. **Why the answer is enough without a personal merge.** The decision is the Operator's chat answer, not the act that publishes the record. OD-AF-45, OD-AF-47 and OD-AF-55 are recorded as RATIFIED on an Operator chat answer, and the merge policy provides for an agent writing such a record and the independent review checking that it cites the reply. A personal merge would add no information about what was decided.
4. The option text the Operator answered said that the record would be prepared for their own merge because the delegate required it. That requirement was mine and I withdraw it; the answer itself decides independence only. The orchestrator should tell the Operator that the personal merge is no longer required.
5. All other AFS-W6-11 conditions that I checked hold at the head above.

## Conditions

1. OD-AF-77 is on `development`, published by the guarded route (independent review PASS of the published head, required checks green, publication by the guard) or by the Operator's own action. If the guard reserves it to the Operator, it stays with the Operator; nothing is bypassed.
2. The published record keeps the decision as read at `904e0f2df3`: the verbatim question and answer and the scope. A change to any of them voids this ruling until a delegate has re-read it.
3. `executable_identity_violations(T3, head)` is empty after the publication of OD-AF-77 and at the head that carries the rows; held-path freeze and manifest drift pass there.
4. Void if a held path, or a path outside the EBH-7 identity allowlist, changes after T3, or if the Operator rejects the reading of reason 1.
5. The change that writes the rows also adds `arch_freeze_program/AFS_W6_11_M3_PIN_T3_RECORD.md` from this ruling, and the decision register row for AFS-W6-12.
6. PR 2312 (abandoned candidate `9d91c8120c`) is not integrated.

## Limits (not blockers for this ruling)

- No pytest run of mine beyond the one `s5_27` file. The local qualification lanes were not re-run at T3; "no unclassified red" rests on the register and the CI runs listed.
- Eight older PROVEN-ENV rows (KR-01, 02, 05, 21, 22, 25, 29, 30) were proven at earlier SHAs. The register's `m3_rule_proposed` asks for a proof at the M3 SHA; that rule is labelled proposed. Where one of those rows is counted as an expected red at M3, a proof at T3 or a recorded equivalence is still owed.
- EDER-D-0569 closes on the B6 re-execution at the pin recorded by AFS-W6-11 and is verified at AFS-W7-10. It stays undisposed until then.
- The B6 verdict was transcribed by the orchestrator; I did not repeat the audit.

## Stays with the Operator

B6 acceptance by any criterion other than the independence OD-AF-77 states; ENTRY; CLOSED; any RESIDUAL; any qualification status; any change of requirement or of a known-red row to OUT. This ruling declares no ENTRY, CLOSED, RESIDUAL or global PASS. OD-AF-76 accepted points are for G2 only and are not extended.

## Signed ladder row texts

To be written only after OD-AF-77 is on `development` and conditions 2 and 3 hold. They replace the four rows of `ARCH_FREEZE_SHA_LADDER.md`; the earlier M3 row text moves behind "superseded history".

| M3 | ef79ae447d20f71099aea0a045c25c93f777cbe8 | **LOCKED** (AFS-W6-11 / AFS-W6-12, AFS-W7-05-P278: M3 = `ef79ae447d20f71099aea0a045c25c93f777cbe8` = FCS (tree `ef370af6264c060ca44ace55221360f3df0a9ad0`) for G2 `75879377930b61c29c420ae3ab7aad2db47abc4e`, pinned by the delegate under OD-AF-51 (section 1.8a rule 3), not ratified by the Operator; AI-auditor independence for B6 at this SHA recognized by the Operator (OD-AF-77, chat 2026-12-26T11:45:54Z); EBH-7 L3 run 51930252239 PASS, independent B6 PASS; held product paths equal G2 (delegate reading of "product tree", not ratified by the Operator); void if a held path or a path outside the EBH-7 identity allowlist changes after M3; does not cover ENTRY, CLOSED, any PASS or any qualification status; record [`AFS_W6_11_M3_PIN_T3_RECORD.md`](./arch_freeze_program/AFS_W6_11_M3_PIN_T3_RECORD.md); superseded history, previous value `026479a835588a281517cf302e390e6770b725bc` (earlier G2 round, OD-AF-46)) |
| IMPLEMENTATION_SHA | ef79ae447d20f71099aea0a045c25c93f777cbe8 | **LOCKED** (AFS-W7-05-P278: equals M3; pinned by the delegate under OD-AF-51, not ratified by the Operator; basis includes OD-AF-77; see row M3; superseded history, previous value `026479a835588a281517cf302e390e6770b725bc`) |
| FREEZE_CERTIFICATION_SHA | ef79ae447d20f71099aea0a045c25c93f777cbe8 | **LOCKED** (AFS-W7-05-P278: equals M3 and FCS; pinned by the delegate under OD-AF-51, not ratified by the Operator; basis includes OD-AF-77; see row M3; superseded history, previous value `026479a835588a281517cf302e390e6770b725bc`) |
| TEST_EXECUTION_SHA | ef79ae447d20f71099aea0a045c25c93f777cbe8 | **LOCKED** (AFS-W7-05-P278: equals M3; EBH-7 L3 run 51930252239 executed this SHA at replay head `cdadac49d8fe0e65351d2b0b55370f6900c45a3c`; pinned by the delegate under OD-AF-51, not ratified by the Operator; basis includes OD-AF-77; see row M3; superseded history, previous value `026479a835588a281517cf302e390e6770b725bc`) |
